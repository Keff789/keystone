import asyncio
import base64
import io
import shutil
import subprocess
import threading
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import ExifTags, Image, ImageColor, features

from keystone_perception import BoundingBox, PerceptionService, media_ops
from keystone_perception.server import ServerSettings, create_app
from keystone_perception.vlm import VisionClient, VisionConfig


def jpeg(image=None, **save_options):
    output = io.BytesIO()
    if image is None:
        image = Image.new("RGB", (320, 160))
    image.save(output, "JPEG", **save_options)
    return output.getvalue()


IMAGE = base64.b64encode(jpeg()).decode()
VIDEO = {"video_base64": "YQ==", "timestamp_sec": 0}
PERSON = BoundingBox("person", 0.25, 0.25, 0.75, 0.75, 0.9)
HINT = {"x": 0, "y": 0, "w": 0.25, "h": 0.25}
STILL = {"image_base64": IMAGE, "hint_box": HINT}


@pytest.fixture
async def client():
    detector = AsyncMock()
    detector.detect.side_effect = lambda frames: [[PERSON] for _ in frames]
    vision = VisionClient(VisionConfig())
    service = PerceptionService(vision, detectors={"yolox": Mock(return_value=detector)})
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as http:
        yield http, detector, vision


async def test_diff(client):
    http, detector, _ = client
    body = {"current_image_base64": IMAGE}
    first = await (await http.post("/v1/detect-diff", json=body)).json()
    assert first["active_subjects"][0]["kind"] == "person"
    assert first["static_subjects"] == [] and first["duration_ms"] >= 0
    body["baseline_image_base64"] = IMAGE
    result = await (await http.post("/v1/detect-diff", json=body)).json()
    assert result["static_subjects"] == first["active_subjects"]
    detector.detect.assert_awaited_with([jpeg(), jpeg()])


@pytest.mark.parametrize(
    "path,body",
    [
        ("detect-diff", {}),
        ("detect-diff", {"current_image_base64": "YQ=="}),
        ("detect-diff", {"current_image_base64": IMAGE, "iou_threshold": 0.96}),
        (
            "detect-diff",
            {"current_image_base64": IMAGE, "baseline_media_url": "http://media.internal.example/"},
        ),
        ("detect-diff", {"current_media_url": "http://media.internal@example.com/"}),
        ("extract-frame", {**VIDEO, "media_url": "file:///clip"}),
        ("extract-frame", {**VIDEO, "timestamp_sec": 601}),
        ("extract-frame", {**VIDEO, "max_width": 160.1}),
        ("extract-frame", {**VIDEO, "crop_padding": 0.51}),
        ("extract-frame", {**VIDEO, "subject_kind": []}),
        ("extract-frame", {**VIDEO, "return_subject_crop": 1}),
        ("extract-frame", {**VIDEO, "hint_box": {**HINT, "h": 0}}),
        ("extract-frame", {**VIDEO, "max_crops": 0}),
        ("extract-frame", {**VIDEO, "max_crops": 5}),
        ("extract-frame", {**VIDEO, "max_crops": 2.5}),
        ("extract-frame", {**VIDEO, "max_crops": True}),
        ("extract-frame", {**VIDEO, "max_crops": 2, "exclude_regions": {}}),
        ("extract-frame", {**VIDEO, "max_crops": 2, "exclude_regions": [{**HINT, "w": 0}]}),
        ("extract-frame", {**VIDEO, "max_crops": 2, "exclude_regions": [HINT] * 9}),
        ("crop-frame", {"video_base64": VIDEO["video_base64"], "hint_box": HINT}),
        ("crop-frame", {"image_base64": IMAGE}),
        ("crop-frame", {**STILL, "image_base64": "data:image/jpeg;base64," + IMAGE}),
        ("crop-frame", {**STILL, "image_base64": base64.b64encode(jpeg()[:-32]).decode()}),
        ("crop-frame", {**STILL, "hint_box": {**HINT, "w": 0}}),
        ("crop-frame", {**STILL, "hint_box": {**HINT, "x": -0.1}}),
        ("crop-frame", {**STILL, "hint_box": {**HINT, "y": 0.75011}}),
        ("crop-frame", {**STILL, "hint_box": {**HINT, "h": True}}),
    ],
)
async def test_invalid_media(client, path, body):
    assert (await client[0].post("/v1/" + path, json=body)).status == 400


@pytest.mark.parametrize("limit", [media_ops.IMAGE_LIMIT, media_ops.VIDEO_LIMIT])
def test_limit(limit):
    with pytest.raises(ValueError):
        media_ops.decode_media(base64.b64encode(bytes(limit + 1)).decode(), limit)


async def test_internal_url():
    session = Mock()
    response = AsyncMock()
    session.get.return_value = response
    response.__aenter__.return_value.status = 302
    url = "http://media.internal/video"
    with pytest.raises(media_ops.web.HTTPBadGateway):
        await media_ops.read_media(session, {"media_url": url}, "", 32)
    session.get.assert_called_once_with(url, allow_redirects=False)


@pytest.mark.parametrize(
    "kind,expected", [("person", (240, 120)), ("package", (100, 50)), (None, (100, 50))]
)
async def test_crop(client, monkeypatch, kind, expected):
    async def write_frame(command):
        Path(command[-1].replace("%d", "0")).write_bytes(jpeg())
        return 0, b""

    run = AsyncMock(side_effect=write_frame)
    monkeypatch.setattr(media_ops, "run_process", run)
    body = {**VIDEO, "hint_box": HINT, "return_subject_crop": True, "crop_padding": 0.25}
    if kind:
        body["subject_kind"] = kind
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    args = run.await_args.args[0]
    assert args[args.index("-protocol_whitelist") + 1] == "file"
    assert ("thumbnail_region" in result) == bool(kind)
    assert result.get("thumbnail_region") == (
        {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5} if kind == "person" else None
    )
    assert result["image_base64"] == IMAGE
    assert result["timestamp_sec"] == 0
    assert (result["subject_crop_width"], result["subject_crop_height"]) == expected
    with Image.open(io.BytesIO(base64.b64decode(result["subject_crop_base64"]))) as crop:
        assert crop.size == expected and crop.format == "JPEG"


@pytest.mark.parametrize("format", ["JPEG", "PNG", "WEBP"])
async def test_still_crop_uses_supplied_pixels_with_clipped_context(client, monkeypatch, format):
    if format == "WEBP" and not features.check("webp"):
        pytest.skip("requires Pillow WebP support")
    http, detector, vision = client
    run = AsyncMock()
    monkeypatch.setattr(media_ops, "run_process", run)
    vision._post_json = AsyncMock()
    source = Image.new("RGB", (320, 160), "blue")
    source.paste("red", (240, 40, 320, 50))
    output = io.BytesIO()
    source.save(output, format)
    body = {
        "image_base64": base64.b64encode(output.getvalue()).decode(),
        "hint_box": {"x": 0.75, "y": 0.25, "w": 0.25, "h": 0.0625},
    }
    response = await http.post("/v1/crop-frame", json=body)
    assert response.status == 200
    result = await response.json()
    assert set(result) == {"image_base64", "mime_type", "width", "height"}
    assert result["mime_type"] == "image/jpeg"
    # x gets 0.15 context on the left and clips at the right edge. y gets 0.08 on both sides.
    assert (result["width"], result["height"]) == (128, 36)
    with Image.open(io.BytesIO(base64.b64decode(result["image_base64"]))) as crop:
        assert crop.size == (128, 36) and crop.format == "JPEG"
        assert crop.getpixel((120, 18))[0] > 200  # red source subject at (312, 45)
        assert crop.getpixel((20, 18))[2] > 200  # blue context at (212, 45)
    detector.detect.assert_not_awaited()
    vision._post_json.assert_not_awaited()
    run.assert_not_awaited()


async def test_still_crop_accepts_shared_box_rounding_tolerance(client):
    body = {**STILL, "hint_box": {**HINT, "x": 0.75005, "y": 0.7501}}
    response = await client[0].post("/v1/crop-frame", json=body)
    assert response.status == 200
    result = await response.json()
    assert (result["width"], result["height"]) == (128, 64)


async def test_still_crop_scales_grayscale_png_samples(client):
    pixels = np.repeat(np.array([0, 32768, 65535], dtype=np.uint16), 32)
    output = io.BytesIO()
    Image.fromarray(np.tile(pixels, (32, 1))).save(output, "PNG")
    body = {
        "image_base64": base64.b64encode(output.getvalue()).decode(),
        "hint_box": {"x": 0, "y": 0, "w": 1, "h": 1},
    }
    response = await client[0].post("/v1/crop-frame", json=body)
    assert response.status == 200
    result = await response.json()
    with Image.open(io.BytesIO(base64.b64decode(result["image_base64"]))) as crop:
        samples = [crop.getpixel((x, 16))[0] for x in (16, 48, 80)]
    assert samples == pytest.approx([0, 128, 255], abs=2)


@pytest.mark.parametrize("size", [(4097, 1), (4096, 2161)])
async def test_still_crop_rejects_oversized_raster_before_decode(client, monkeypatch, size):
    output = io.BytesIO()
    Image.new("RGB", size).save(output, "PNG")
    load = Mock(side_effect=AssertionError("oversized raster must not be decoded"))
    monkeypatch.setattr("PIL.PngImagePlugin.PngImageFile.load", load)
    body = {**STILL, "image_base64": base64.b64encode(output.getvalue()).decode()}
    assert (await client[0].post("/v1/crop-frame", json=body)).status == 400
    load.assert_not_called()


@pytest.mark.skipif(not features.check("webp"), reason="requires Pillow WebP support")
@pytest.mark.parametrize("mode,lossless", [("RGB", False), ("RGB", True), ("RGBA", False)])
async def test_still_crop_checks_webp_canvas_before_open(client, monkeypatch, mode, lossless):
    output = io.BytesIO()
    Image.new(mode, (4097, 8)).save(output, "WEBP", lossless=lossless)
    open_image = Mock(side_effect=AssertionError("oversized WebP canvas must not be opened"))
    monkeypatch.setattr(Image, "open", open_image)
    body = {**STILL, "image_base64": base64.b64encode(output.getvalue()).decode()}
    assert (await client[0].post("/v1/crop-frame", json=body)).status == 400
    open_image.assert_not_called()


async def test_still_crop_rejects_large_payloads_and_animation(client):
    output = io.BytesIO()
    Image.new("RGB", (16, 16)).save(
        output, "PNG", save_all=True, append_images=[Image.new("RGB", (16, 16), "white")]
    )
    for encoded in (
        base64.b64encode(output.getvalue()).decode(),
        base64.b64encode(bytes(media_ops.IMAGE_LIMIT + 1)).decode(),
        "A" * (6 * 1024 * 1024),
    ):
        body = {**STILL, "image_base64": encoded}
        assert (await client[0].post("/v1/crop-frame", json=body)).status == 400


async def test_still_crop_bounds_jpeg_size(client):
    pixels = np.random.default_rng(42).integers(0, 256, (1350, 1800, 3), dtype=np.uint8)
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, "JPEG", quality=95)
    body = {
        "image_base64": base64.b64encode(output.getvalue()).decode(),
        "hint_box": {"x": 0, "y": 0, "w": 1, "h": 1},
    }
    response = await client[0].post("/v1/crop-frame", json=body)
    assert response.status == 200
    result = await response.json()
    crop = base64.b64decode(result["image_base64"])
    assert len(crop) <= 256 * 1024
    with Image.open(io.BytesIO(crop)) as image:
        assert image.size == (result["width"], result["height"])
        assert image.width < 1800 and image.width / image.height == pytest.approx(4 / 3)


@pytest.mark.parametrize("queue_timeout", [False, True])
async def test_still_crop_bounds_concurrent_work(client, monkeypatch, queue_timeout):
    loop = asyncio.get_running_loop()
    started = asyncio.Queue()
    done = threading.Event()
    render = media_ops.still_crop_result

    def wait_then_crop(encoded, box):
        loop.call_soon_threadsafe(started.put_nowait, None)
        assert done.wait(5)
        return render(encoded, box)

    http, _, _ = client
    monkeypatch.setattr(media_ops, "still_crop_result", wait_then_crop)
    if queue_timeout:
        monkeypatch.setattr(media_ops, "CROP_QUEUE_TIMEOUT", 0.05)
    count = 3 if queue_timeout else 7
    active = [asyncio.ensure_future(http.post("/v1/crop-frame", json=STILL)) for _ in range(count)]
    try:
        for _ in range(2):
            await asyncio.wait_for(started.get(), timeout=5)
        completed, _ = await asyncio.wait(active, timeout=1, return_when=asyncio.FIRST_COMPLETED)
        (rejected,) = completed
        assert rejected.result().status == 503
        assert started.empty()
    finally:
        done.set()
        replies = await asyncio.gather(*active)
    assert sorted(reply.status for reply in replies) == [200] * (count - 1) + [503]
    assert (await http.post("/v1/crop-frame", json=STILL)).status == 200


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_real_clip(client, tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=320x160:duration=1",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    video_b64 = base64.b64encode(path.read_bytes()).decode()
    body = {"timestamp_sec": 0.1, "video_base64": video_b64, "max_width": 160}
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    assert (result["width"], result["height"]) == (160, 80)
    assert "subject_crop_base64" not in result and "thumbnail_region" not in result

    crop_body = {
        **body,
        "return_subject_crop": True,
        "hint_box": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5},
        "crop_padding": 0,
    }
    cropped = await (await client[0].post("/v1/extract-frame", json=crop_body)).json()
    assert (cropped["width"], cropped["height"]) == (160, 80)
    with Image.open(io.BytesIO(base64.b64decode(cropped["image_base64"]))) as wide:
        assert wide.size == (160, 80)
    # Crop is sliced at native 320x160 before downscaling the wide poster to 160x80.
    assert (cropped["subject_crop_width"], cropped["subject_crop_height"]) == (160, 80)
    with Image.open(io.BytesIO(base64.b64decode(cropped["subject_crop_base64"]))) as crop:
        assert crop.size == (160, 80) and crop.format == "JPEG"


def test_frame_result_caps_wide_poster_and_large_crop():
    output = io.BytesIO()
    Image.new("RGB", (2400, 1200)).save(output, "JPEG")
    large = output.getvalue()

    cropped = media_ops.frame_result(
        large, {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, 0, max_width=1280
    )
    assert (cropped["width"], cropped["height"]) == (1280, 640)
    assert (cropped["subject_crop_width"], cropped["subject_crop_height"]) == (1920, 960)

    wide_only = media_ops.frame_result(large, None, 0, max_width=1280)
    assert (wide_only["width"], wide_only["height"]) == (1280, 640)
    assert "subject_crop_base64" not in wide_only


async def test_native_extract_skipped_without_crop_source(client, monkeypatch):
    extract = AsyncMock(return_value=(jpeg(), 0))
    monkeypatch.setattr(media_ops, "extract_timed_jpeg_at", extract)
    body = {**VIDEO, "max_width": 640, "return_subject_crop": True}
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    assert extract.await_args.args[3] == 640
    assert "subject_crop_base64" not in result


@pytest.mark.parametrize(
    "override",
    [
        {"prompt": ""},
        {"prompt": " "},
        {"prompt": "a" * 32001},
        {"prompt": 42},
        {"images": [{}] * 13},
        {"images": {}},
        {"images": [{"image_base64": "!"}]},
        {"images": [{"image_base64": IMAGE, "label": 2}]},
        {"schema": []},
        {"schema": None},
        {"max_tokens": 63},
        {"max_tokens": 8193},
        {"max_tokens": 64.5},
        {"max_image_edge": 127},
        {"max_image_edge": 1921},
        {"max_image_edge": 352.5},
        {"max_image_edge": 352.0},
        {"max_image_edge": True},
        {"max_image_edge": "352"},
        {"max_image_edge": None},
        {"temperature": True},
        {"temperature": 2.01},
        {"system_prompt": None},
        {"schema_name": 1},
    ],
)
async def test_invalid_json(client, override):
    assert (await client[0].post("/v1/vlm/json", json={"prompt": "test", **override})).status == 400


@pytest.mark.parametrize(
    "provider", ["ollama", "openai", "openai-compatible", "anthropic", "gemini", "workers-ai"]
)
async def test_json_providers(client, provider):
    http, _, vision = client
    vision.config.provider = provider
    vision.config.model = "gemma-test"
    vision.config.base_url = "https://example.com/v1"
    vision._api_key = "test"
    answer = '<think>thinking</think>\n```json\n{"ok":true}\n```'
    data = {
        "ollama": {"message": {"content": answer}, "prompt_eval_count": 5, "eval_count": 3},
        "anthropic": {
            "content": [{"type": "text", "text": answer}],
            "usage": {"input_tokens": 5, "output_tokens": 3},
        },
        "gemini": {
            "candidates": [{"content": {"parts": [{"text": answer}]}}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
        },
        "workers-ai": {
            "result": {"response": answer, "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
        },
    }.get(
        provider,
        {
            "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        },
    )
    post = AsyncMock(return_value=data)
    vision._post_json = vision._post_openai = post
    body = {
        "prompt": "check",
        "schema": {"type": "object"},
        "images": [{"image_base64": IMAGE, "label": "Before"}],
        "temperature": 0.3,
        "max_tokens": 333,
    }
    result = await (await http.post("/v1/vlm/json", json=body)).json()
    assert result.pop("duration_ms") >= 0
    assert result == {
        "data": {"ok": True},
        "model": vision.config.model,
        "provider": provider,
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    payload = post.await_args.args[1 if provider.startswith("openai") else 2]
    assert "Image 1: Before" in str(payload)
    settings = payload.get("options", payload.get("generationConfig", payload))
    assert settings["temperature"] == 0.3 and 333 in settings.values()
    if provider.startswith("openai"):
        assert payload["response_format"]["json_schema"]["name"] == "daymark_response"
    if provider == "ollama":
        assert payload["format"] == body["schema"]

    del body["schema"]
    assert (await http.post("/v1/vlm/json", json=body)).status == 200
    payload = post.await_args.args[1 if provider.startswith("openai") else 2]
    if provider == "ollama":
        assert payload["format"] == "json"
    elif provider == "gemini":
        assert payload["generationConfig"]["responseMimeType"] == "application/json"
        assert "responseJsonSchema" not in payload["generationConfig"]
    else:
        assert "response_format" not in payload


@pytest.mark.parametrize("max_edge", [None, 128, 352, 1920])
async def test_vlm_json_caps_model_images(client, max_edge):
    http, _, vision = client
    vision._post_json = AsyncMock(return_value={"message": {"content": '{"ok":true}'}})
    wide = Image.new("RGB", (2048, 1024), "red")
    wide.paste("blue", (1792, 0, 2048, 1024))
    edge = max_edge or 352
    inputs = [
        wide,
        Image.new("RGB", (1024, 2048), "green"),
        Image.new("RGB", (edge, edge // 2)),
        Image.new("RGB", (96, 48)),
    ]
    encoded = [base64.b64encode(jpeg(frame)).decode("ascii") for frame in inputs]
    body = {
        "prompt": "Check the visit",
        "images": [
            {"image_base64": frame, "label": label}
            for frame, label in zip(encoded, ("Wide", "Detail", "", "After"), strict=True)
        ],
    }
    if max_edge is not None:
        body["max_image_edge"] = max_edge

    response = await http.post("/v1/vlm/json", json=body)
    assert response.status == 200
    assert (await response.json())["data"] == {"ok": True}
    user_message = vision._post_json.await_args.args[2]["messages"][-1]
    assert user_message["content"] == "Image 1: Wide\nImage 2: Detail\nImage 4: After\nCheck the visit"
    sent = user_message["images"]
    if max_edge is None:
        assert sent == encoded
        return

    assert sent[2:] == encoded[2:]
    with Image.open(io.BytesIO(base64.b64decode(sent[0]))) as capped_wide:
        assert capped_wide.format == "JPEG" and capped_wide.size == (max_edge, max_edge // 2)
        assert capped_wide.getpixel((max_edge // 4, max_edge // 4))[0] > 200
        assert capped_wide.getpixel((15 * max_edge // 16, max_edge // 4))[2] > 200
    with Image.open(io.BytesIO(base64.b64decode(sent[1]))) as capped_detail:
        assert capped_detail.format == "JPEG" and capped_detail.size == (max_edge // 2, max_edge)


@pytest.mark.parametrize(
    "orientation,size,quadrants",
    [
        (6, (160, 320), ("blue", "red", "yellow", "lime")),
        (2, (320, 160), ("lime", "red", "yellow", "blue")),
    ],
    ids=["rotated", "mirrored"],
)
async def test_vlm_json_preserves_display_orientation_when_resizing(client, orientation, size, quadrants):
    http, _, vision = client
    post = vision._post_json = AsyncMock(return_value={"message": {"content": "{}"}})
    image = Image.new("RGB", (640, 320), "red")
    image.paste("lime", (320, 0, 640, 160))
    image.paste("blue", (0, 160, 320, 320))
    image.paste("yellow", (320, 160, 640, 320))
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    original = base64.b64encode(jpeg(image, exif=exif)).decode("ascii")
    body = {"prompt": "Check the visit", "images": [{"image_base64": original}]}

    for options in ({}, {"max_image_edge": 640}, {"max_image_edge": 320}):
        response = await http.post("/v1/vlm/json", json={**body, **options})
        assert response.status == 200

    uncapped, fits_cap, resized = [call.args[2]["messages"][-1]["images"][0] for call in post.await_args_list]
    assert uncapped == fits_cap == original
    with Image.open(io.BytesIO(base64.b64decode(resized))) as output:
        assert output.format == "JPEG" and output.size == size
        assert output.getexif().get(ExifTags.Base.Orientation, 1) == 1
        width, height = size
        positions = [(x * width // 4, y * height // 4) for y in (1, 3) for x in (1, 3)]
        for position, color in zip(positions, quadrants, strict=True):
            assert output.getpixel(position) == pytest.approx(ImageColor.getrgb(color), abs=5)


@pytest.mark.parametrize("failure", [RuntimeError("private"), {"message": {"content": "bad"}}])
async def test_upstream(client, failure):
    http, _, vision = client
    vision._post_json = AsyncMock(side_effect=[failure])
    response = await http.post("/v1/vlm/json", json={"prompt": "check"})
    assert response.status == 502 and "private" not in await response.text()


async def test_unconfigured_models(client):
    http, _, vision = client
    vision.config.provider = "workers-ai"
    assert (await http.post("/v1/vlm/json", json={"prompt": "count"})).status == 503
    service = PerceptionService(vision)
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as empty:
        response = await empty.post("/v1/detect-diff", json={"current_image_base64": IMAGE})
        assert response.status == 503


async def test_grounding_miss_keeps_null_region(client, monkeypatch):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    extract = AsyncMock(return_value=(jpeg(), 0))
    monkeypatch.setattr(media_ops, "extract_timed_jpeg_at", extract)
    monkeypatch.setattr(media_ops, "media_duration", AsyncMock(return_value=3))
    body = {**VIDEO, "subject_kind": "animal", "return_subject_crop": True}
    result = await (await http.post("/v1/extract-frame", json=body)).json()
    assert extract.await_count == 2
    assert result["thumbnail_region"] is None and "subject_crop_base64" not in result
    body["hint_box"] = HINT
    result = await (await http.post("/v1/extract-frame", json=body)).json()
    assert result["thumbnail_region"] is None and result["subject_crop_width"] == 92


@pytest.mark.parametrize("status", [401, 403])
async def test_json_recovers_after_auth_error(client, status):
    http, _, vision = client
    attempts = 0

    async def upstream(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return web.Response(status=status)
        return web.json_response({"message": {"content": '["<think>literal</think>"]'}})

    app = web.Application()
    app.router.add_post("/api/chat", upstream)
    async with TestServer(app) as server:
        vision.config.base_url = str(server.make_url("/"))
        assert (await http.post("/v1/vlm/json", json={"prompt": "test"})).status == 502
        assert vision.auth_error
        response = await http.post("/v1/vlm/json", json={"prompt": "test"})
        assert (await response.json())["data"] == ["<think>literal</think>"]
        assert not vision.auth_error


async def test_truncated_jpeg_rejected_before_inference(client):
    http, detector, vision = client
    vision._post_json = AsyncMock()
    truncated = base64.b64encode(jpeg()[:-32]).decode()
    for path, body in [
        ("/v1/detect-diff", {"current_image_base64": truncated}),
        ("/v1/vlm/json", {"prompt": "test", "images": [{"image_base64": truncated}]}),
        ("/v1/vlm/json", {"prompt": "test", "max_image_edge": 128, "images": [{"image_base64": truncated}]}),
    ]:
        assert (await http.post(path, json=body)).status == 400
    detector.detect.assert_not_awaited()
    vision._post_json.assert_not_awaited()


async def test_bounded_frame_extraction(client, monkeypatch):
    active = peak = 0

    async def extract(*args):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return jpeg(), 0

    monkeypatch.setattr(media_ops, "extract_timed_jpeg_at", extract)
    replies = await asyncio.gather(*(client[0].post("/v1/extract-frame", json=VIDEO) for _ in range(6)))
    assert all(reply.status == 200 for reply in replies)
    assert peak == 2


def _make_moving_clip(path, duration=4):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x202020:size=640x360:duration={duration}:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"color=c=white:size=60x60:duration={duration}:rate=10",
            "-filter_complex",
            "overlay=x='40+t*110':y=150",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_motion_clip(client, tmp_path):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    path = tmp_path / "moving.mp4"
    _make_moving_clip(path, duration=4)
    body = {
        "timestamp_sec": 2.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_width": 320,
        "return_subject_crop": True,
        "max_crops": 3,
    }
    res = await http.post("/v1/extract-frame", json=body)
    assert res.status == 200
    data = await res.json()
    assert "timestamp_sec" not in data
    assert data["crop_source"] == "motion"
    assert 1 <= len(data["subject_crops"]) <= 3
    assert data["thumbnail_region"] is not None
    assert data["subject_crop_base64"]
    timestamps = [item["timestamp_sec"] for item in data["subject_crops"]]
    assert timestamps == sorted(timestamps)
    for item in data["subject_crops"]:
        assert item["source"] == "motion"
        assert item["width"] >= 260 and item["height"] >= 260
        with Image.open(io.BytesIO(base64.b64decode(item["image_base64"]))) as crop:
            assert crop.size == (item["width"], item["height"]) and crop.format == "JPEG"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_stationary_falls_back_to_detector(client, tmp_path):
    http, detector, _ = client
    path = tmp_path / "still.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x202020:size=640x360:duration=2:rate=5",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    body = {
        "timestamp_sec": 1.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_crops": 3,
    }
    data = await (await http.post("/v1/extract-frame", json=body)).json()
    assert data["crop_source"] == "detector"
    assert len(data["subject_crops"]) == 1
    assert data["subject_crops"][0]["source"] == "detector"
    assert data["thumbnail_region"] == {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}

    # With no detector hits and no hint, returns empty crops cleanly.
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    empty = await (await http.post("/v1/extract-frame", json=body)).json()
    assert empty["crop_source"] == "none"
    assert empty["subject_crops"] == []
    assert empty["thumbnail_region"] is None
    assert "subject_crop_base64" not in empty


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_succeeds_when_detector_unavailable(tmp_path):
    vision = VisionClient(VisionConfig())
    service = PerceptionService(vision)  # No detectors configured
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as http:
        path = tmp_path / "moving.mp4"
        _make_moving_clip(path, duration=3)
        body = {
            "timestamp_sec": 1.0,
            "video_base64": base64.b64encode(path.read_bytes()).decode(),
            "max_crops": 2,
        }
        res = await http.post("/v1/extract-frame", json=body)
        assert res.status == 200
        data = await res.json()
        assert data["crop_source"] == "motion"
        assert len(data["subject_crops"]) >= 1


def _encode(path, *args):
    subprocess.run(["ffmpeg", "-loglevel", "error", *args, "-c:v", "mpeg4", str(path)], check=True)


def _bright_pixels(item):
    """Pixels of the white test subject in a crop (none in a blank crop)."""
    with Image.open(io.BytesIO(base64.b64decode(item["image_base64"]))) as crop:
        return int((np.asarray(crop.convert("L")) > 200).sum())


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires FFmpeg tools")
async def test_single_extract_returns_presentation_time_of_wide_jpeg(client, tmp_path):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [
        [PERSON] if _bright_pixels({"image_base64": base64.b64encode(frame)}) else []
        for frame in frames
    ]
    path = tmp_path / "offset.mp4"
    _encode(
        path,
        "-f", "lavfi", "-i", "color=c=black:size=320x160:duration=3:rate=5",
        "-vf", "drawbox=x=80:y=40:w=80:h=80:c=white:t=fill:enable='eq(n,6)+eq(n,13)'",
        "-output_ts_offset", "4",
    )
    body = {"video_base64": base64.b64encode(path.read_bytes()).decode()}
    for request_time, kind, expected, visible in (
        (0.1, "none", 0.2, False),  # seek lands on the next source frame
        (1.7, "person", 1.2, True),  # grounding selects the earlier probe
        (3, "none", 2.6, True),  # the EOF seek lands after 2.5 on the frame grid
    ):
        response = await http.post(
            "/v1/extract-frame", json={**body, "timestamp_sec": request_time, "subject_kind": kind}
        )
        assert response.status == 200
        result = await response.json()
        assert result["timestamp_sec"] == pytest.approx(expected)
        assert bool(_bright_pixels(result)) == visible


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_is_cut_from_the_frame_the_motion_came_from(client, tmp_path):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    path = tmp_path / "transient.mp4"
    # A white square visible in a single source frame (1.6 s) of a 5 fps clip.
    _encode(
        path,
        "-f", "lavfi", "-i", "color=c=0x202020:size=640x360:duration=4:rate=5",
        "-f", "lavfi", "-i", "color=c=white:size=80x80:duration=4:rate=5",
        "-filter_complex", "overlay=x=280:y=140:enable='eq(n,8)'",
    )
    body = {
        "timestamp_sec": 0.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_width": 640,
        "max_crops": 1,
    }
    data = await (await http.post("/v1/extract-frame", json=body)).json()
    assert data["crop_source"] == "motion"
    (item,) = data["subject_crops"]
    assert 1.2 <= item["timestamp_sec"] <= 2.0
    assert _bright_pixels(item) >= 400
    # The wide image is the same frame: the square is there, at the reported box.
    box = data["thumbnail_region"]
    with Image.open(io.BytesIO(base64.b64decode(data["image_base64"]))) as wide:
        gray = np.asarray(wide.convert("L"))
    h, w = gray.shape
    cx, cy = int((box["x"] + box["w"] / 2) * w), int((box["y"] + box["h"] / 2) * h)
    assert gray[cy, cx] > 200


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_scans_the_tail_of_long_clips(client, tmp_path):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    path = tmp_path / "long.mp4"
    _encode(
        path,
        "-f", "lavfi", "-i", "color=c=0x202020:size=320x180:duration=60:rate=2",
        "-f", "lavfi", "-i", "color=c=white:size=30x30:duration=60:rate=2",
        "-filter_complex", "overlay=x='20+(t-52)*30':y=70:enable='gte(t,52)'",
    )
    body = {
        "timestamp_sec": 10.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_crops": 2,
    }
    data = await (await http.post("/v1/extract-frame", json=body)).json()
    assert data["crop_source"] == "motion"
    assert data["subject_crops"]
    for item in data["subject_crops"]:
        assert item["timestamp_sec"] >= 51
        assert _bright_pixels(item) >= 400
