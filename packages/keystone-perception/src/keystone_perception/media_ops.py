"""Daymark clip endpoints sharing Keystone's server lifecycle and inference slots."""

import asyncio
import base64
import io
import math
import tempfile
import time
from contextlib import nullcontext
from functools import partial
from operator import itemgetter
from pathlib import Path

import aiohttp
from aiohttp import web
from PIL import Image, ImageOps

from .clip_crops import (
    MIN_MULTI_CROP_EDGE,
    extract_sampled_frames,
    match_detector_box,
    scan_motion_candidates,
)
from .crops import encode_jpeg
from .geometry import iou_xyxy
from .pipeline import UnsupportedAdapterError

VIDEO_LIMIT = 10 * 1024 * 1024
IMAGE_LIMIT = 4 * 1024 * 1024
NATIVE_CROP_MAX_WIDTH = 4096
CROP_MAX_EDGE = 1920
MULTI_CROP_MAX_EDGE = 1024
STILL_MAX_EDGE = 4096
STILL_MAX_PIXELS = 4096 * 2160
STILL_CROP_LIMIT = 256 * 1024
CROP_QUEUE_TIMEOUT = 2


def map_subject_kind(label):
    label = label.strip().lower()
    if label in {"person", "human", "pedestrian"}:
        return "person"
    if label in {"vehicle", "car", "truck", "bus", "bike", "bicycle", "motorcycle", "suv", "van"}:
        return "vehicle"
    if label in {
        "animal",
        "dog",
        "cat",
        "bird",
        "horse",
        "sheep",
        "cow",
        "bear",
        "deer",
        "elephant",
        "zebra",
        "giraffe",
    }:
        return "animal"
    return None


_corners = itemgetter("x1", "y1", "x2", "y2")


def subject_boxes(detections):
    for box in detections:
        kind = map_subject_kind(box.label)
        if kind:
            # Keystone BoundingBox coordinates are already relative to the source frame.
            bounds = {
                key: min(1.0, max(0.0, float(getattr(box, key))))
                for key in ("confidence", "x1", "y1", "x2", "y2")
            }
            yield {"kind": kind, "label": box.subclass or box.label, **bounds}


def classify_diff(baseline, current, iou_threshold=0.55):
    previous = [(box["kind"], _corners(box)) for box in subject_boxes(baseline)]
    active, static = [], []
    for box in subject_boxes(current):
        corners = _corners(box)
        stationary = any(
            kind == box["kind"] and iou_xyxy(old, corners) >= iou_threshold
            for kind, old in previous
        )
        (static if stationary else active).append(box)
    return {
        key: sorted(boxes, key=lambda box: box["confidence"], reverse=True)[:32]
        for key, boxes in (("active_subjects", active), ("static_subjects", static))
    }


DETECTABLE_KINDS = {"person", "vehicle", "animal"}
SUBJECT_KINDS = DETECTABLE_KINDS | {"package", "none"}


async def run_process(command, timeout=10):
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode, stdout


def seek_args(timestamp_sec):
    # -ss before -i only jumps to a nearby keyframe. A second -ss after -i
    # decodes forward to timestamp_sec. Clips of a second or less decode from the start.
    if timestamp_sec <= 1:
        return [], ["-ss", f"{timestamp_sec:.6f}"]
    fast = timestamp_sec - 1
    return ["-ss", f"{fast:.6f}"], ["-ss", "1"]


def frame_command(ffmpeg, path, max_width, pre, post, *, trim_start=None):
    filters = f"scale='min({max_width},iw)':-2"
    output = ["-f", "image2pipe", "pipe:1"]
    if trim_start is not None:
        # Keep clip-relative PTS through seeking and write the selected frame's PTS
        # in its filename, in microseconds. trim preserves PTS while output -ss does not.
        pre = ["-copyts", "-start_at_zero", *pre]
        filters = f"trim=start={trim_start:.6f},{filters}"
        output = [
            "-enc_time_base", "1:1000000", "-f", "image2",
            "-frame_pts", "1", str(path.with_name("frame-%d.jpg")),
        ]
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *pre,
        "-f",
        "mov",
        "-protocol_whitelist",
        "file",
        "-i",
        str(path),
        *post,
        "-frames:v",
        "1",
        "-vf",
        filters,
        "-q:v",
        "3",
        "-vcodec",
        "mjpeg",
        *output,
    ]


async def extract_jpeg_at(ffmpeg, path, timestamp_sec, max_width):
    pre, post = seek_args(timestamp_sec)
    for command in (
        frame_command(ffmpeg, path, max_width, pre, post),
        frame_command(ffmpeg, path, max_width, ["-sseof", "-0.5"], []),
    ):
        code, jpeg = await run_process(command)
        if jpeg and code == 0:
            return jpeg
    return None


async def _run_timed_frame(ffmpeg, path, max_width, seek, start):
    code, _ = await run_process(frame_command(ffmpeg, path, max_width, seek, [], trim_start=start))
    frame = next(path.parent.glob("frame-*.jpg"), None)
    if frame is None:
        return None
    jpeg = await asyncio.to_thread(frame.read_bytes)
    frame.unlink()
    if code != 0 or not jpeg:
        return None
    return jpeg, int(frame.stem.removeprefix("frame-")) / 1_000_000


async def extract_timed_jpeg_at(ffmpeg, path, timestamp_sec, max_width):
    pre, _ = seek_args(timestamp_sec)
    selected = await _run_timed_frame(ffmpeg, path, max_width, pre, timestamp_sec)
    if selected is not None:
        return selected

    duration = await media_duration(path)
    if duration is None or not math.isfinite(duration):
        return await _run_timed_frame(ffmpeg, path, max_width, ["-sseof", "-0.5"], 0)
    # Older FFmpeg versions can miss the frame with -sseof on MP4s whose PTS start above zero.
    fallback = max(0.0, duration - 0.5)
    pre, _ = seek_args(fallback)
    return await _run_timed_frame(ffmpeg, path, max_width, pre, fallback)


async def media_duration(path):
    try:
        code, out = await run_process(
            [
                "ffprobe",
                "-v",
                "error",
                "-f",
                "mov",
                "-protocol_whitelist",
                "file",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ]
        )
    except FileNotFoundError:
        return None
    if code != 0:
        return None
    try:
        duration = float(out)
    except ValueError:
        return None
    return duration if duration > 0 else None


def probe_time(timestamp, delta, duration):
    target = max(0.0, timestamp + delta)
    if duration is not None:
        target = min(target, max(0.0, duration - 0.05))
    if abs(target - timestamp) < 0.05:
        return None
    return target


def read_subject_kind(body):
    if "subject_kind" not in body:
        return None
    kind = body["subject_kind"]
    if not isinstance(kind, str) or kind not in SUBJECT_KINDS:
        raise ValueError("Invalid subject kind")
    return kind


def read_box(value, error):
    if not isinstance(value, dict):
        raise ValueError(error)
    box = {key: number(value.get(key), 0, 1) for key in ("x", "y", "w", "h")}
    if (
        box["x"] >= 1
        or box["y"] >= 1
        or box["w"] <= 0
        or box["h"] <= 0
        or box["x"] + box["w"] > 1.0001
        or box["y"] + box["h"] > 1.0001
    ):
        raise ValueError(error)
    return box


def read_hint_box(body):
    if "hint_box" not in body or body["hint_box"] is None:
        return None
    return read_box(body["hint_box"], "Invalid hint")


def read_exclude_regions(body):
    regions = body.get("exclude_regions")
    if regions is None:
        return []
    if not isinstance(regions, list) or len(regions) > 8:
        raise ValueError("Invalid exclude_regions")
    return [read_box(region, "Invalid exclude_regions") for region in regions]


def read_max_crops(body):
    if "max_crops" not in body or body["max_crops"] is None:
        return None
    value = number(body["max_crops"], 1, 4)
    if int(value) != value:
        raise ValueError("Expected integer max_crops")
    return int(value)


def best_subject(detections, kind, hint=None):
    matches = [
        box for box in subject_boxes(detections) if kind is None or box["kind"] == kind
    ]
    if not matches:
        return None
    if not hint or len(matches) == 1:
        return max(matches, key=lambda box: box["confidence"])

    def distance(box):
        dx = (box["x1"] + box["x2"]) / 2 - (hint["x"] + hint["w"] / 2)
        dy = (box["y1"] + box["y2"]) / 2 - (hint["y"] + hint["h"] / 2)
        return dx * dx + dy * dy

    return min(matches, key=lambda box: (distance(box), -box["confidence"]))


def region_from_box(box):
    if box is None:
        return None
    x1, y1, x2, y2 = (round(box[key], 6) for key in ("x1", "y1", "x2", "y2"))
    width, height = round(x2 - x1, 6), round(y2 - y1, 6)
    if width <= 0 or height <= 0:
        return None
    return {"x": x1, "y": y1, "w": width, "h": height}


async def detect(service, frames):
    try:
        return await service._adapter("detector", "yolox").detect(frames)
    except (UnsupportedAdapterError, RuntimeError, ImportError, OSError) as exc:
        raise web.HTTPServiceUnavailable() from exc


async def detect_optional(service, frames):
    if not frames:
        return []
    try:
        return await detect(service, frames)
    except web.HTTPServiceUnavailable:
        return [[] for _ in frames]


async def grounded_region(service, jpeg, kind, hint):
    found = await detect(service, [jpeg])
    chosen = best_subject(found[-1] if found else [], kind, hint)
    return region_from_box(chosen)


def validate_media_url(url):
    if not isinstance(url, str) or not url.startswith("http://media.internal/"):
        raise ValueError("Expected a media.internal URL")


def decode_media(encoded, limit):
    if not isinstance(encoded, str) or not encoded or len(encoded) > 4 * ((limit + 2) // 3):
        raise ValueError("Invalid inline media")
    data = base64.b64decode(encoded, validate=True)
    if len(data) > limit:
        raise ValueError("Media too large")
    return data


async def read_media(session, body, prefix, limit, *, optional=False):
    url_key = prefix + "media_url"
    data_key = prefix + ("image_base64" if prefix else "video_base64")
    if url_key in body:
        validate_media_url(body[url_key])
    if data_key in body:
        return decode_media(body[data_key], limit)
    if url_key not in body:
        if optional:
            return None
        raise ValueError("Missing media source")

    try:
        async with session.get(body[url_key], allow_redirects=False) as response:
            if response.status != 200:
                raise web.HTTPBadGateway()
            if (response.content_length or 0) > limit:
                raise ValueError("Media too large")
            data = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                if len(data) + len(chunk) > limit:
                    raise ValueError("Media too large")
                data.extend(chunk)
            return bytes(data)
    except (TimeoutError, aiohttp.ClientError) as exc:
        raise web.HTTPBadGateway() from exc


def number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError("Invalid numeric parameter")
    return value


async def select_frame(service, ffmpeg, video, timestamp, width, kind, hint):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.mp4"
        await asyncio.to_thread(path.write_bytes, video)
        selected = await extract_timed_jpeg_at(ffmpeg, path, timestamp, width)
        if selected is None:
            raise ValueError("Cannot extract a frame from this clip")
        jpeg, frame_time = selected
        region = None
        if kind in DETECTABLE_KINDS:
            region = await grounded_region(service, jpeg, kind, hint)
            if region is None:
                duration = await media_duration(path)
                for delta in (-0.5, 0.5):
                    probe = probe_time(timestamp, delta, duration)
                    if probe is None:
                        continue
                    candidate = await extract_timed_jpeg_at(ffmpeg, path, probe, width)
                    if candidate is None:
                        continue
                    probe_jpeg, probe_time_sec = candidate
                    if probe_jpeg == jpeg:
                        continue
                    region = await grounded_region(service, probe_jpeg, kind, hint)
                    if region is not None:
                        jpeg, frame_time = probe_jpeg, probe_time_sec
                        break
        return jpeg, region, frame_time


async def select_multi_crops(service, ffmpeg, video, timestamp, kind, hint, max_crops, exclude):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.mp4"
        await asyncio.to_thread(path.write_bytes, video)
        duration = await media_duration(path)
        candidates, fps = await scan_motion_candidates(
            run_process, ffmpeg, path, duration, max_crops=max_crops, exclude=exclude
        )
        jpegs = await extract_sampled_frames(
            run_process,
            ffmpeg,
            path,
            fps,
            [cand.frame_index for cand in candidates],
            NATIVE_CROP_MAX_WIDTH,
        )
        if jpegs:
            all_dets = await detect_optional(service, [jpegs[cand.frame_index] for cand in candidates])
            detect_kind = kind if kind in DETECTABLE_KINDS else None
            items = []
            for cand, dets in zip(candidates, all_dets, strict=True):
                matched = match_detector_box(list(subject_boxes(dets)), cand.box, detect_kind)
                box = matched or cand.box
                source = "detector" if matched is not None else "motion"
                items.append((jpegs[cand.frame_index], box, cand.timestamp_sec, source, cand.strength))
            return None, items

        fallback_jpeg = await extract_jpeg_at(ffmpeg, path, timestamp, NATIVE_CROP_MAX_WIDTH)
        if not fallback_jpeg:
            raise ValueError("Cannot extract a frame from this clip")
        items = []
        if kind is None or kind in DETECTABLE_KINDS:
            found = await detect_optional(service, [fallback_jpeg])
            chosen = best_subject(found[-1] if found else [], kind, hint)
            region = region_from_box(chosen)
            if region is not None:
                items.append((fallback_jpeg, region, round(timestamp, 2), "detector", 1.0))
        if not items and hint is not None:
            items.append((fallback_jpeg, hint, round(timestamp, 2), "hint", 1.0))
        return fallback_jpeg, items


async def extract_frame(service, body, *, ffmpeg, extraction_slots):
    timestamp = number(body.get("timestamp_sec"), 0, 600)
    width = number(body.get("max_width", 1280), 160, 1920)
    if int(width) != width:
        raise ValueError("Expected integer width")
    kind = read_subject_kind(body)
    hint = read_hint_box(body)
    crop = body.get("return_subject_crop", False)
    if not isinstance(crop, bool):
        raise ValueError("Invalid crop flag")
    padding = number(body.get("crop_padding", 0.15), 0, 0.5)
    max_crops = read_max_crops(body)
    exclude = read_exclude_regions(body)
    video = await read_media(service.session, body, "", VIDEO_LIMIT)
    if max_crops is not None:
        async with extraction_slots:
            fallback_jpeg, items = await select_multi_crops(
                service, ffmpeg, video, timestamp, kind, hint, max_crops, exclude
            )
        return await asyncio.to_thread(
            multi_crop_result, fallback_jpeg, items, padding, int(width)
        )
    can_crop = crop and (kind in DETECTABLE_KINDS or hint is not None)
    extract_width = NATIVE_CROP_MAX_WIDTH if can_crop else int(width)
    async with extraction_slots:
        jpeg, region, frame_time = await select_frame(service, ffmpeg, video, timestamp, extract_width, kind, hint)
    result = await asyncio.to_thread(
        frame_result, jpeg, (region or hint) if crop else None, padding, int(width)
    )
    if kind is not None:
        result["thumbnail_region"] = region
    result["timestamp_sec"] = frame_time
    return result


def _crop_bounds(start, size, pixels, padding, min_edge=0, *, min_padding=0):
    margin = max(min_padding, padding * size)
    left = max(0, math.floor((start - margin) * pixels))
    right = min(pixels, math.ceil((start + size + margin) * pixels))
    if min_edge > 0 and right - left < min_edge:
        target = min(pixels, min_edge)
        center = (left + right) / 2
        left = max(0, min(pixels - target, round(center - target / 2)))
        right = left + target
    if right <= left:
        right = min(pixels, left + 1)
        left = max(0, right - 1)
    return left, right


def _jpeg_result(jpeg, width, height):
    return {
        "image_base64": base64.b64encode(jpeg).decode("ascii"),
        "mime_type": "image/jpeg",
        "width": width,
        "height": height,
    }


def _encode_wide(jpeg, image, max_width):
    wide_bytes = jpeg
    wide_width, wide_height = image.width, image.height
    if image.width > max_width:
        wide_width = max_width
        wide_height = (
            max(2, round(image.height * max_width / image.width / 2) * 2)
            if image.height >= 2
            else 1
        )
        wide = image.resize((wide_width, wide_height), Image.Resampling.LANCZOS)
        wide_out = io.BytesIO()
        wide.save(wide_out, format="JPEG", quality=90)
        wide_bytes = wide_out.getvalue()
    return _jpeg_result(wide_bytes, wide_width, wide_height)


def _crop_image(image, box, padding, *, min_edge=0, min_padding=0):
    left, right = _crop_bounds(box["x"], box["w"], image.width, padding, min_edge, min_padding=min_padding)
    top, bottom = _crop_bounds(box["y"], box["h"], image.height, padding, min_edge, min_padding=min_padding)
    return image.crop((left, top, right, bottom))


def _encode_crop(image, box, padding, *, min_edge=0, max_edge=CROP_MAX_EDGE):
    crop = _crop_image(image, box, padding, min_edge=min_edge)
    crop.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    crop.save(output, format="JPEG", quality=90)
    return (
        base64.b64encode(output.getvalue()).decode("ascii"),
        crop.width,
        crop.height,
    )


def multi_crop_result(fallback_jpeg, items, padding, max_width):
    if not items:
        with Image.open(io.BytesIO(fallback_jpeg)) as image:
            result = _encode_wide(fallback_jpeg, image, max_width)
        result["thumbnail_region"] = None
        result["subject_crops"] = []
        result["crop_source"] = "none"
        return result

    # The hero is the strongest evidence, whether or not a detector recognized it.
    hero_index = max(range(len(items)), key=lambda i: items[i][4])
    hero_box = items[hero_index][1]
    result = None
    crops = []
    for index, (jpeg, box, timestamp_sec, source, _) in enumerate(items):
        eff_padding = max(padding, 0.35) if source == "motion" else padding
        with Image.open(io.BytesIO(jpeg)) as image:
            if index == hero_index:
                result = _encode_wide(jpeg, image, max_width)
            encoded, crop_w, crop_h = _encode_crop(
                image,
                box,
                eff_padding,
                min_edge=MIN_MULTI_CROP_EDGE,
                max_edge=MULTI_CROP_MAX_EDGE,
            )
        crops.append(
            {
                "image_base64": encoded,
                "mime_type": "image/jpeg",
                "width": crop_w,
                "height": crop_h,
                "timestamp_sec": timestamp_sec,
                "box": box,
                "source": source,
            }
        )

    hero_crop = crops[hero_index]
    result.update(
        thumbnail_region=hero_box,
        subject_crops=crops,
        crop_source=hero_crop["source"],
        subject_crop_base64=hero_crop["image_base64"],
        subject_crop_mime_type="image/jpeg",
        subject_crop_width=hero_crop["width"],
        subject_crop_height=hero_crop["height"],
    )
    return result


def frame_result(jpeg, box, padding, max_width):
    with Image.open(io.BytesIO(jpeg)) as image:
        result = _encode_wide(jpeg, image, max_width)
        if box:
            encoded, crop_w, crop_h = _encode_crop(image, box, padding)
            result.update(
                subject_crop_base64=encoded,
                subject_crop_mime_type="image/jpeg",
                subject_crop_width=crop_w,
                subject_crop_height=crop_h,
            )
    return result


def _check_still_size(width, height):
    if max(width, height) > STILL_MAX_EDGE or width * height > STILL_MAX_PIXELS:
        raise ValueError("Still image exceeds raster limits")


def _check_webp_canvas(frame):
    if frame[:4] != b"RIFF" or frame[8:12] != b"WEBP":
        return

    # Pillow's WebP decoder can allocate its canvas during Image.open. Check
    # the first RIFF chunk before handing the compressed image to the decoder.
    chunk = frame[12:16]
    if chunk == b"VP8X" and len(frame) >= 30:
        width = 1 + int.from_bytes(frame[24:27], "little")
        height = 1 + int.from_bytes(frame[27:30], "little")
    elif chunk == b"VP8L" and len(frame) >= 25 and frame[20] == 0x2F:
        dimensions = int.from_bytes(frame[21:25], "little")
        width = 1 + (dimensions & 0x3FFF)
        height = 1 + ((dimensions >> 14) & 0x3FFF)
    elif chunk == b"VP8 " and len(frame) >= 30 and frame[23:26] == b"\x9d\x01\x2a":
        width = int.from_bytes(frame[26:28], "little") & 0x3FFF
        height = int.from_bytes(frame[28:30], "little") & 0x3FFF
    else:
        raise ValueError("Invalid WebP canvas header")
    _check_still_size(width, height)


def still_crop_result(encoded, box):
    frame = decode_media(encoded, IMAGE_LIMIT)
    _check_webp_canvas(frame)
    try:
        with Image.open(io.BytesIO(frame), formats=("JPEG", "PNG", "WEBP")) as image:
            _check_still_size(*image.size)
            if getattr(image, "is_animated", False):
                raise ValueError("Expected a single still image")
            crop = _crop_image(image, box, 0.6, min_padding=0.08)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc

    if crop.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N"):
        # A direct RGB conversion clips 16-bit samples instead of scaling them.
        crop = crop.convert("I").point(lambda sample: sample * (1 / 257) + 0.5).convert("L")

    for max_edge in (CROP_MAX_EDGE, 1280, 960, 640, 480):
        jpeg, width, height = encode_jpeg(crop, max_edge)
        if len(jpeg) <= STILL_CROP_LIMIT:
            return _jpeg_result(jpeg, width, height)
    raise ValueError("Cannot encode crop within size limit")


async def crop_frame(_service, body, *, crop_slots, crop_capacity):
    box = read_box(body.get("hint_box"), "Invalid hint")
    if crop_capacity.locked():
        raise web.HTTPServiceUnavailable()
    await crop_capacity.acquire()
    try:
        async with asyncio.timeout(CROP_QUEUE_TIMEOUT):
            await crop_slots.acquire()
    except TimeoutError as exc:
        crop_capacity.release()
        raise web.HTTPServiceUnavailable() from exc
    except asyncio.CancelledError:
        crop_capacity.release()
        raise

    def release_slot(work):
        crop_slots.release()
        crop_capacity.release()
        work.exception()

    work = asyncio.get_running_loop().run_in_executor(
        None, still_crop_result, body.get("image_base64"), box
    )
    # Cancelling the request cannot stop Pillow in the worker thread.
    work.add_done_callback(release_slot)
    return await asyncio.shield(work)


def prepare_inline_image(frame, *, jpeg_only=False, max_edge=None):
    """Validate an inline image and return a smaller JPEG if its edge exceeds the cap."""
    try:
        with Image.open(io.BytesIO(frame)) as image:
            if jpeg_only and image.format != "JPEG":
                raise ValueError("Expected JPEG")
            image.verify()
        # Pillow requires reopening after verify(), which does not decode JPEG pixels.
        with Image.open(io.BytesIO(frame)) as image:
            image.load()
            if max_edge is not None and max(image.size) > max_edge:
                ImageOps.exif_transpose(image, in_place=True)
                encoded, _, _ = encode_jpeg(image, max_edge)
                return encoded
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc
    return frame


async def detect_diff(service, body):
    threshold = number(body.get("iou_threshold", 0.55), 0.1, 0.95)
    current = await read_media(service.session, body, "current_", IMAGE_LIMIT)
    baseline = await read_media(service.session, body, "baseline_", IMAGE_LIMIT, optional=True)
    frames = [current] if baseline is None else [baseline, current]
    for frame in frames:
        await asyncio.to_thread(prepare_inline_image, frame)
    boxes = await detect(service, frames)
    return classify_diff(boxes[0] if baseline is not None else [], boxes[-1], threshold)


async def vlm_json(service, body, *, vision_slot):
    prompt = body.get("prompt")
    system = body.get("system_prompt", "")
    name = body.get("schema_name", "daymark_response")
    schema = body.get("schema")
    tokens = number(body.get("max_tokens", 1200), 64, 8192)
    temperature = number(body.get("temperature", 0.1), 0, 2)
    images = body.get("images", [])
    max_edge = number(body["max_image_edge"], 128, 1920) if "max_image_edge" in body else None
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or len(prompt) > 32000
        or not isinstance(system, str)
        or not isinstance(name, str)
        or not name.strip()
        or ("schema" in body and not isinstance(schema, dict))
        or type(tokens) is not int
        or (max_edge is not None and type(max_edge) is not int)
        or not isinstance(images, list)
        or len(images) > 12
    ):
        raise ValueError("Invalid JSON generation request")
    frames, labels = [], []
    for index, item in enumerate(images, 1):
        if not isinstance(item, dict) or item.get("mime_type", "image/jpeg") != "image/jpeg":
            raise ValueError("Expected JPEG")
        label = item.get("label", "")
        if not isinstance(label, str):
            raise ValueError("Invalid label")
        if label.strip():
            labels.append(f"Image {index}: {label.strip()}")
        frame = decode_media(item.get("image_base64"), IMAGE_LIMIT)
        prepared = await asyncio.to_thread(prepare_inline_image, frame, jpeg_only=True, max_edge=max_edge)
        frames.append(prepared)

    client = service.vision_client
    if not getattr(client, "json_ready", False):
        raise web.HTTPServiceUnavailable()
    try:
        async with vision_slot():
            return await client.generate_json(
                "\n".join([*labels, prompt]),
                frames,
                system_prompt=system,
                schema=schema,
                schema_name=name,
                max_tokens=tokens,
                temperature=temperature,
            )
    except Exception as exc:
        raise web.HTTPBadGateway() from exc


def origin_allowed(request, *configured):
    """Return whether a browser Origin header is allowed for state-changing requests.

    A missing header passes (non-browser clients). Otherwise the header must exactly equal one of the
    ``configured`` origins; if none are configured it must equal the request's own scheme and host.
    Forwarded headers are never consulted.
    """
    origin = request.headers.get("Origin")
    allowed = {entry for entry in configured if entry}
    return origin is None or origin in (allowed or {f"{request.scheme}://{request.host}"})


def register_routes(
    app, service, *, authorize=None, external_origin=None, external_origins=(), ffmpeg="ffmpeg",
    vision_slot=None,
):
    """Share handlers without raising the body limit for unrelated dashboard routes.

    ``external_origin=None`` skips the Origin check entirely (the standalone perception server) and
    ignores ``external_origins``; any string, including ``""``, turns the check on.
    """

    def endpoint(handler, limit, *, report_duration=True):
        async def handle(request):
            authenticated = authorize and authorize(request)
            if request.content_type != "application/json":
                raise web.HTTPUnsupportedMediaType()
            if external_origin is not None and not authenticated:
                if not origin_allowed(request, external_origin, *external_origins):
                    raise web.HTTPForbidden()
            if service is None:
                return web.json_response({"error": "Perception unavailable"}, status=503)
            started = time.monotonic()
            try:
                body = await request.clone(client_max_size=limit * 1024 * 1024).json()
                if not isinstance(body, dict):
                    raise ValueError("Expected JSON object")
                result = await handler(service, body)
            except (FileNotFoundError, web.HTTPServiceUnavailable):
                return web.json_response({"error": "Service unavailable"}, status=503)
            except (ValueError, RecursionError, web.HTTPRequestEntityTooLarge, TimeoutError):
                return web.json_response({"error": "Invalid media or request"}, status=400)
            except web.HTTPBadGateway:
                return web.json_response({"error": "Upstream request failed"}, status=502)
            if report_duration:
                result["duration_ms"] = (time.monotonic() - started) * 1000
            return web.json_response(result)

        return handle

    extract = partial(extract_frame, ffmpeg=ffmpeg, extraction_slots=asyncio.Semaphore(2))
    app.router.add_post("/v1/extract-frame", endpoint(extract, 15))
    crop = partial(crop_frame, crop_slots=asyncio.Semaphore(2), crop_capacity=asyncio.Semaphore(6))
    app.router.add_post("/v1/crop-frame", endpoint(crop, 6, report_duration=False))
    app.router.add_post("/v1/detect-diff", endpoint(detect_diff, 12))
    app.router.add_post("/v1/vlm/json", endpoint(partial(vlm_json, vision_slot=vision_slot or nullcontext), 66))
