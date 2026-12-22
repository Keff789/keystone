"""Protect 7.3.74 Face Image Enhancement (supportFaceEnhancement / enhanceImage)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import socket
import ssl
from io import BytesIO
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pytest
import yaml
from aiohttp import web
from keystone_perception.vlm import CameraNotAllowedError
from PIL import Image, ImageDraw

from keystone import enhancer as enh
from keystone.config import Config, EnhanceConfig, load_config
from keystone.control import CommandError, ControlService, DeviceStateStore
from keystone.enhancer import (
    GFPGAN_SIZE,
    EnhanceModelSpec,
    FaceEnhancer,
    ensure_enhance_model,
    gfpgan_postprocess,
    gfpgan_preprocess,
)
from keystone.worker import WorkerService

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _face_jpeg(w: int = 60, h: int = 84, *, mode: str = "RGB", fmt: str = "JPEG") -> bytes:
    img = Image.new("RGB", (w, h), (40, 70, 160))
    d = ImageDraw.Draw(img)
    d.ellipse((w * 0.1, h * 0.05, w * 0.9, h * 0.95), fill=(224, 172, 140))
    d.ellipse((w * 0.3, h * 0.35, w * 0.42, h * 0.43), fill=(20, 20, 20))
    d.ellipse((w * 0.58, h * 0.35, w * 0.7, h * 0.43), fill=(20, 20, 20))
    d.ellipse((w * 0.35, h * 0.7, w * 0.65, h * 0.78), fill=(190, 40, 50))
    if mode != "RGB":
        img = img.convert(mode)
    buf = BytesIO()
    img.save(buf, format=fmt, **({"quality": 80} if fmt == "JPEG" else {}))
    return buf.getvalue()


def _decode(data: bytes) -> Image.Image:
    assert data[:3] == b"\xff\xd8\xff", "expected a JPEG"
    img = Image.open(BytesIO(data))
    img.load()
    assert img.format == "JPEG"
    return img


class _FakeIO:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _FakeSession:
    """Mimics the GFPGAN v1.4 ONNX graph: one ``input`` -> one ``1288`` output."""

    def __init__(self, transform=None) -> None:
        self.calls: list[np.ndarray] = []
        self.transform = transform or (lambda x: x)

    def get_inputs(self):
        return [_FakeIO("input", [1, 3, GFPGAN_SIZE, GFPGAN_SIZE])]

    def get_outputs(self):
        return [_FakeIO("1288", [1, 3, GFPGAN_SIZE, GFPGAN_SIZE])]

    def run(self, output_names, feeds):
        assert output_names is None
        assert list(feeds) == ["input"]
        x = feeds["input"]
        self.calls.append(x)
        return [self.transform(x).astype(np.float32)]


@pytest.fixture
def fake_gfpgan(monkeypatch, tmp_path):
    session = _FakeSession()
    loads: list[tuple[Path, int]] = []

    def fake_ensure(spec, model_dir, *, auto_download):
        return model_dir / spec.filename

    def fake_ort(path, threads):
        loads.append((path, threads))
        return session

    monkeypatch.setattr(enh, "ensure_enhance_model", fake_ensure)
    monkeypatch.setattr(enh, "_ort_session", fake_ort)
    return session, loads


# --------------------------------------------------------------------------------------
# Config / env
# --------------------------------------------------------------------------------------


def test_enhance_config_defaults(tmp_path):
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    assert cfg.enhance.enabled is False
    assert cfg.enhance.backend == "gfpgan"
    assert cfg.enhance.threads == 2
    assert cfg.enhance.max_output_side == 512
    assert cfg.enhance.jpeg_quality == 92
    assert cfg.enhance.idle_unload_seconds == 300
    assert cfg.enhance.auto_download is True
    assert cfg.enhance.model_dir == str(tmp_path.resolve() / "models" / "gfpgan")


def test_enhance_yaml_and_env_overrides(tmp_path, monkeypatch):
    yml = tmp_path / "c.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 127.0.0.1\n"
        "enhance:\n  enabled: true\n  backend: pillow\n  jpeg_quality: 85\n",
        encoding="utf-8",
    )
    cfg = load_config(yml)
    assert cfg.enhance.enabled is True
    assert cfg.enhance.backend == "pillow"
    assert cfg.enhance.jpeg_quality == 85

    for key, val in {
        "ENHANCE_ENABLED": "yes",
        "ENHANCE_BACKEND": "GFPGAN",
        "ENHANCE_MODEL_DIR": str(tmp_path / "m"),
        "ENHANCE_AUTO_DOWNLOAD": "false",
        "ENHANCE_PRELOAD": "1",
        "ENHANCE_THREADS": "3",
        "ENHANCE_MAX_OUTPUT_SIDE": "384",
        "ENHANCE_JPEG_QUALITY": "90",
        "ENHANCE_IDLE_UNLOAD_SECONDS": "0",
    }.items():
        monkeypatch.setenv(f"KEYSTONE_{key}", val)
    cfg = load_config(yml)
    assert cfg.enhance.enabled is True
    assert cfg.enhance.backend == "gfpgan"  # normalized
    assert cfg.enhance.model_dir == str(tmp_path / "m")
    assert cfg.enhance.auto_download is False
    assert cfg.enhance.preload is True
    assert cfg.enhance.threads == 3
    assert cfg.enhance.max_output_side == 384
    assert cfg.enhance.jpeg_quality == 90
    assert cfg.enhance.idle_unload_seconds == 0


def test_camera_allowlist_config_and_env_are_independent(tmp_path, monkeypatch):
    path = tmp_path / "allowlists.yaml"
    path.write_text(
        "enhance:\n  allowed_cameras: [' CAM-A ', '', 'cam:a', 123]\n"
        "stt:\n  allowed_cameras: ' CAM-B, cam:b, , CAM-C '\n"
        "vision:\n  allowed_cameras: ['CAM-D']\n",
        encoding="utf-8",
    )
    cfg = load_config(path, use_env=False)
    assert cfg.enhance.allowed_cameras == ["CAM-A", "123"]
    assert cfg.stt.allowed_cameras == ["CAM-B", "CAM-C"]
    assert cfg.vision.allowed_cameras == ["CAM-D"]
    for settings, camera in ((cfg.enhance, "Cam:A"), (cfg.stt, "Cam:B"), (cfg.vision, "Cam:D")):
        assert settings.allows_camera(camera)
        assert not any(settings.allows_camera(cam) for cam in (None, "", "  ", "-:-", "new-camera"))
    assert cfg.enhance.allows_camera("123")
    assert not cfg.enhance.allows_camera("cam:b")
    assert not cfg.stt.allows_camera("cam:a")
    assert not cfg.vision.allows_camera("cam:a")

    monkeypatch.setenv("KEYSTONE_ENHANCE_ALLOWED_CAMERAS", " CAM-E , cam:e , ")
    monkeypatch.setenv("KEYSTONE_STT_ALLOWED_CAMERAS", " CAM-F , cam:f , ")
    cfg = load_config(path)
    assert cfg.enhance.allowed_cameras == ["CAM-E"]
    assert cfg.stt.allowed_cameras == ["CAM-F"]
    assert cfg.vision.allowed_cameras == ["CAM-D"]


@pytest.mark.parametrize("service", ["enhance", "stt"])
@pytest.mark.parametrize("value", [[], None])
def test_empty_camera_allowlists_accept_any_camera(tmp_path, service, value):
    path = tmp_path / "allowlists.yaml"
    path.write_text(yaml.safe_dump({service: {"allowed_cameras": value}}), encoding="utf-8")
    settings = getattr(load_config(path, use_env=False), service)
    assert settings.allowed_cameras == []
    assert all(settings.allows_camera(cam) for cam in (None, "", "  ", "-:-", "new-camera"))


@pytest.mark.parametrize("service", ["enhance", "stt"])
@pytest.mark.parametrize("value", [[True], [1.25], [None], [{"id": "cam"}], False, 1.25, 123, {"id": "cam"}])
def test_invalid_camera_allowlist_names_field(tmp_path, service, value):
    path = tmp_path / "allowlists.yaml"
    path.write_text(yaml.safe_dump({service: {"allowed_cameras": value}}), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{service}\.allowed_cameras"):
        load_config(path, use_env=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("backend", "codeformer"),
        ("threads", 0),
        ("max_output_side", 32),
        ("jpeg_quality", 101),
        ("idle_unload_seconds", -1),
    ],
)
def test_enhance_config_validation(tmp_path, field, value):
    cfg = Config(state_dir=tmp_path)
    setattr(cfg.enhance, field, value)
    with pytest.raises(ValueError, match="enhance"):
        cfg.resolve_defaults()


# --------------------------------------------------------------------------------------
# ControlService: feature flag, queue info, dispatch
# --------------------------------------------------------------------------------------


def _control(tmp_path, *, enabled: bool, counts: dict[str, int] | None = None, handler=None):
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.enhance.enabled = enabled
    cfg.resolve_defaults()
    store = DeviceStateStore(cfg.state_dir)

    async def default_handler(envelope):
        return {"status": "queued", "operation": envelope["command"]}

    return ControlService(
        cfg,
        store,
        client_ssl_context=ssl.create_default_context(),
        expected_fingerprint="00",
        job_handler=handler or default_handler,
        queue_status=lambda: dict(counts or {}),
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_get_info_support_face_enhancement(tmp_path, enabled):
    info = _control(tmp_path, enabled=enabled).get_info()
    assert info["featureFlags"]["supportFaceEnhancement"] == {"enabled": enabled, "version": "v1"}


async def test_task_queue_info_reports_face_enhance(tmp_path):
    svc = _control(tmp_path, enabled=True, counts={"queued": 3, "active": 2, "enhance": 2})
    out = await svc._dispatch_command("getTaskQueueInfo", {})
    assert out["UI_AUTO_FACE_ENHANCE"] == 2
    assert out["UI_AUTO_RAM"] == 3
    assert out["UI_TASK_NUM"] == 5
    assert out["UI_MANUAL_FACE_ENHANCE"] == 0

    idle = _control(tmp_path, enabled=True, counts={"queued": 0, "active": 1})
    out = await idle._dispatch_command("getTaskQueueInfo", {})
    assert out["UI_AUTO_FACE_ENHANCE"] == 0
    assert out["UI_AUTO_RAM"] == out["UI_TASK_NUM"] == 1


async def test_dispatch_enhance_image_forwards_to_worker(tmp_path):
    seen: list[dict[str, Any]] = []

    async def handler(envelope):
        seen.append(envelope)
        return {"status": "queued", "operation": "enhanceImage"}

    svc = _control(tmp_path, enabled=True, handler=handler)
    body = {"imageId": "img1", "type": "face", "smartDetectObject": "obj1", "reqUrl": "/x"}
    out = await svc._dispatch_command("enhanceImage", body)
    assert out == {"status": "queued", "operation": "enhanceImage"}
    assert seen == [{"command": "enhanceImage", "payload": body}]

    disabled = _control(tmp_path, enabled=False, handler=handler)
    with pytest.raises(CommandError) as err:
        await disabled._dispatch_command("enhanceImage", body)
    assert err.value.code == 95
    assert len(seen) == 1


# --------------------------------------------------------------------------------------
# Image pipeline: preprocessing, postprocessing, Pillow backend
# --------------------------------------------------------------------------------------


def test_gfpgan_preprocess_rgb_range_shape_and_padding():
    img = Image.new("RGB", (40, 100), (255, 0, 0))  # pure red, tall
    tensor, pad = gfpgan_preprocess(img)
    assert tensor.shape == (1, 3, GFPGAN_SIZE, GFPGAN_SIZE)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    assert -1.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
    # RGB channel order (not BGR): red maps to +1 in channel 0 and -1 in channels 1/2.
    assert np.allclose(tensor[0, 0], 1.0, atol=1e-3)
    assert np.allclose(tensor[0, 1:], -1.0, atol=1e-3)
    assert (pad.width, pad.height, pad.side, pad.left, pad.top) == (40, 100, 100, 30, 0)


def test_gfpgan_postprocess_restores_aspect_and_colors():
    w, h = 60, 84
    img = Image.new("RGB", (w, h), (30, 120, 220))
    ImageDraw.Draw(img).rectangle((0, 0, w // 2, h), fill=(220, 40, 40))
    tensor, pad = gfpgan_preprocess(img)
    out = gfpgan_postprocess(tensor, pad, max_side=512)  # identity "model"
    assert max(out.size) == 512
    assert out.size[0] / out.size[1] == pytest.approx(w / h, abs=0.01)
    arr = np.asarray(out, dtype=np.int16)
    left = arr[:, : out.size[0] // 4].reshape(-1, 3).mean(0)
    right = arr[:, -out.size[0] // 4 :].reshape(-1, 3).mean(0)
    assert np.allclose(left, (220, 40, 40), atol=6)
    assert np.allclose(right, (30, 120, 220), atol=6)

    small = gfpgan_postprocess(tensor, pad, max_side=256)
    assert max(small.size) == 256

    with pytest.raises(ValueError):
        gfpgan_postprocess(np.zeros((3, 512, 512), np.float32), pad, 512)


def test_pillow_backend_produces_upscaled_jpeg(tmp_path):
    e = FaceEnhancer(EnhanceConfig(enabled=True, backend="pillow"))
    out = _decode(e.enhance_sync(_face_jpeg(60, 84)))
    assert out.mode == "RGB"
    assert out.size == (120, 168)  # 2x Lanczos, aspect preserved
    assert e.status()["lastBackend"] == "pillow"
    assert e.enhanced == 1 and e.fallbacks == 0 and e.loaded is False

    # Large crops are capped at max_output_side, never upscaled.
    big = _decode(e.enhance_sync(_face_jpeg(700, 900)))
    assert big.size == (398, 512)

    # Non-RGB sources (grayscale IR frames, PNG with alpha) are normalized to RGB JPEG.
    gray = _decode(e.enhance_sync(_face_jpeg(50, 50, mode="L")))
    assert gray.mode == "RGB"
    rgba = _decode(e.enhance_sync(_face_jpeg(50, 70, mode="RGBA", fmt="PNG")))
    assert rgba.mode == "RGB" and rgba.size == (100, 140)


@pytest.mark.parametrize("camera_id", [None, "cam-indoor"])
async def test_enhance_camera_allowlist_precedes_decode(camera_id):
    enhancer = FaceEnhancer(EnhanceConfig(backend="pillow", allowed_cameras=["CAM-OUTDOOR"]))
    try:
        with pytest.raises(CameraNotAllowedError, match="face enhancement"):
            enhancer.enhance_sync(b"not a JPEG", camera_id=camera_id)
        with pytest.raises(CameraNotAllowedError, match="face enhancement"):
            await enhancer.enhance(b"not a JPEG", camera_id=camera_id)
        assert enhancer.failed == enhancer.enhanced == enhancer.loads == 0
        assert enhancer.last_error is None
        assert _decode(await enhancer.enhance(_face_jpeg(), camera_id="cam:outdoor")).format == "JPEG"
    finally:
        await enhancer.close()


def test_pillow_backend_preserves_skin_tone():
    e = FaceEnhancer(EnhanceConfig(enabled=True, backend="pillow"))
    out = np.asarray(_decode(e.enhance_sync(_face_jpeg(120, 168))), dtype=np.float32)
    h, w = out.shape[:2]
    cheek = out[int(h * 0.55) : int(h * 0.65), int(w * 0.2) : int(w * 0.3)].reshape(-1, 3).mean(0)
    assert np.allclose(cheek, (224, 172, 140), atol=20)


@pytest.mark.parametrize("bad", [b"", b"not an image", _face_jpeg(4, 4)])
def test_rejects_invalid_or_tiny_input(bad):
    e = FaceEnhancer(EnhanceConfig(enabled=True, backend="pillow"))
    with pytest.raises(Exception):  # noqa: B017 - PIL raises various decode errors
        e.enhance_sync(bad)
    assert e.failed == 1 and e.enhanced == 0


# --------------------------------------------------------------------------------------
# GFPGAN backend with a mocked ONNX session
# --------------------------------------------------------------------------------------


def test_gfpgan_backend_tensor_contract_and_output(fake_gfpgan, tmp_path):
    session, loads = fake_gfpgan
    cfg = EnhanceConfig(enabled=True, backend="gfpgan", model_dir=str(tmp_path), threads=3)
    e = FaceEnhancer(cfg)
    assert e.loaded is False  # lazy

    out = _decode(e.enhance_sync(_face_jpeg(60, 84)))
    assert loads == [(tmp_path / "GFPGANv1.4.onnx", 3)]
    assert e.loaded is True
    (x,) = session.calls
    assert x.shape == (1, 3, 512, 512) and x.dtype == np.float32
    assert -1.0 <= float(x.min()) < 0.0 < float(x.max()) <= 1.0
    # Background (40, 70, 160) in RGB order: blue channel brightest.
    corner = x[0, :, 2, 256]
    assert corner[2] > corner[1] > corner[0]

    assert out.size[0] / out.size[1] == pytest.approx(60 / 84, abs=0.01)
    assert max(out.size) == 512
    px = np.asarray(out, dtype=np.int16)[256, 4]
    assert np.allclose(px, (40, 70, 160), atol=12)  # colors not swapped
    st = e.status()
    assert st["lastBackend"] == "gfpgan" and st["model"].startswith("gfpgan-v1.4:cd7311b8d9e1")

    e.enhance_sync(_face_jpeg(30, 30))
    assert len(loads) == 1  # session reused


def test_gfpgan_failure_falls_back_to_pillow(monkeypatch, tmp_path):
    def broken(spec, model_dir, *, auto_download):
        raise RuntimeError("SHA-256 mismatch")

    monkeypatch.setattr(enh, "ensure_enhance_model", broken)
    e = FaceEnhancer(EnhanceConfig(enabled=True, backend="gfpgan", model_dir=str(tmp_path)))
    out = _decode(e.enhance_sync(_face_jpeg(60, 84)))
    assert out.size == (120, 168)
    st = e.status()
    assert st["lastBackend"] == "pillow" and st["fallbacks"] == 1
    assert "SHA-256 mismatch" in st["lastError"]


def test_idle_unload(fake_gfpgan, tmp_path):
    _, loads = fake_gfpgan
    cfg = EnhanceConfig(enabled=True, model_dir=str(tmp_path), idle_unload_seconds=60)
    e = FaceEnhancer(cfg)
    e.enhance_sync(_face_jpeg())
    assert e.loaded
    assert e.unload_if_idle(now=e._last_used + 10) is False
    assert e.unload_if_idle(now=e._last_used + 61) is True
    assert not e.loaded and e.unloads == 1
    e.enhance_sync(_face_jpeg())
    assert e.loaded and len(loads) == 2

    never = FaceEnhancer(EnhanceConfig(enabled=True, model_dir=str(tmp_path), idle_unload_seconds=0))
    never.enhance_sync(_face_jpeg())
    assert never.unload_if_idle(now=never._last_used + 10_000) is False


async def test_idle_unload_timer_fires(fake_gfpgan, tmp_path):
    e = FaceEnhancer(EnhanceConfig(enabled=True, model_dir=str(tmp_path)))
    e.idle_unload_seconds = 0.05
    await e.enhance(_face_jpeg())
    assert e.loaded
    for _ in range(50):
        await asyncio.sleep(0.02)
        if not e.loaded:
            break
    assert not e.loaded and e.unloads == 1
    await e.close()


# --------------------------------------------------------------------------------------
# Model download integrity
# --------------------------------------------------------------------------------------


def _spec_for(payload: bytes) -> EnhanceModelSpec:
    return EnhanceModelSpec(
        name="test",
        hf_repo="org/repo",
        revision="0" * 40,
        filename="model.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )


def test_download_sha256_mismatch_deletes_part_and_raises(monkeypatch, tmp_path):
    spec = _spec_for(b"genuine weights")
    urls: list[str] = []

    def tampered(url, dest):
        urls.append(url)
        dest.write_bytes(b"tampered weights")

    monkeypatch.setattr(enh, "_download", tampered)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_enhance_model(spec, tmp_path, auto_download=True)
    assert urls == [f"https://huggingface.co/org/repo/resolve/{'0' * 40}/model.onnx"]
    assert not (tmp_path / "model.onnx").exists()
    assert not (tmp_path / "model.onnx.part").exists()


def test_download_verified_and_cached(monkeypatch, tmp_path):
    spec = _spec_for(b"genuine weights")
    calls: list[str] = []

    def good(url, dest):
        calls.append(url)
        dest.write_bytes(b"genuine weights")

    monkeypatch.setattr(enh, "_download", good)
    path = ensure_enhance_model(spec, tmp_path, auto_download=True)
    assert path.read_bytes() == b"genuine weights"
    assert ensure_enhance_model(spec, tmp_path, auto_download=False) == path
    assert len(calls) == 1

    # A corrupted cached file is discarded and re-fetched.
    path.write_bytes(b"bitrot")
    ensure_enhance_model(spec, tmp_path, auto_download=True)
    assert len(calls) == 2 and path.read_bytes() == b"genuine weights"


def test_missing_model_without_auto_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="auto_download"):
        ensure_enhance_model(_spec_for(b"x"), tmp_path, auto_download=False)


def test_pinned_gfpgan_spec_is_immutable():
    spec = enh.GFPGAN_V14
    assert len(spec.revision) == 40 and all(c in "0123456789abcdef" for c in spec.revision)
    assert len(spec.sha256) == 64
    assert spec.url == (
        "https://huggingface.co/neurobytemind/GFPGANv1.4.onnx/resolve/"
        "e3fd467e3a83420614abb9bf0b1c2c3addd359bc/GFPGANv1.4.onnx"
    )


# --------------------------------------------------------------------------------------
# Worker admission
# --------------------------------------------------------------------------------------


def _worker(tmp_path, *, enhancer: FaceEnhancer | None) -> WorkerService:
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.controller.host = "127.0.0.1"
    cfg.enhance.enabled = enhancer is not None
    cfg.resolve_defaults()
    return WorkerService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        vision=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        vocab=None,  # type: ignore[arg-type]
        notifier=None,  # type: ignore[arg-type]
        client_ssl_context=ssl.create_default_context(),
        media_fingerprint="0" * 64,
        enhancer=enhancer,
    )


def _enhance_body(**over: Any) -> dict[str, Any]:
    body = {
        "reqUrl": "/internal/aiprocessors/image/img42?type=face&camera=cam1&smartDetectObject=obj7",
        "resUrl": "/internal/aiprocessors/image/enhanced",
        "imageId": "img42",
        "type": "face",
        "camera": "cam1",
        "smartDetectObject": "obj7",
    }
    body.update(over)
    return body


async def test_worker_admits_face_and_counts_queue(tmp_path):
    w = _worker(tmp_path, enhancer=FaceEnhancer(EnhanceConfig(enabled=True, backend="pillow")))
    out = await w.submit({"command": "enhanceImage", "payload": _enhance_body()})
    assert out == {"status": "queued", "operation": "enhanceImage"}
    st = w.status()
    assert st["queued"] == 1 and st["enhance"] == 1
    job = w._queue.get_nowait()
    assert job.priority < 3  # ahead of retroactive indexImages
    assert job.res_url == f"{w.media_origin}/internal/aiprocessors/image/enhanced"
    assert job.deadline - job.admitted_at == pytest.approx(90.0)


@pytest.mark.parametrize(
    "over,code",
    [
        ({"type": "person"}, 22),
        ({"type": "licensePlate"}, 22),
        ({"smartDetectObject": "", "reqUrl": "/internal/aiprocessors/image/i?type=face"}, 22),
        ({"reqUrl": ""}, 22),
        ({"resUrl": "https://evil.example/internal/aiprocessors/image/enhanced"}, 22),
    ],
)
async def test_worker_rejects_invalid_enhance(tmp_path, over, code):
    w = _worker(tmp_path, enhancer=FaceEnhancer(EnhanceConfig(enabled=True, backend="pillow")))
    w.config.enhance.allowed_cameras = ["other-camera"]
    with pytest.raises(CommandError) as err:
        await w.submit({"command": "enhanceImage", "payload": _enhance_body(**over)})
    assert err.value.code == code
    assert w.status()["queued"] == 0 and w.status()["enhance"] == 0
    assert w.status()["enhanceSkipped"] == {"camera": 0}


async def test_worker_rejects_when_enhancer_disabled(tmp_path):
    w = _worker(tmp_path, enhancer=None)
    w.config.enhance.allowed_cameras = ["other-camera"]
    with pytest.raises(CommandError) as err:
        await w.submit({"command": "enhanceImage", "payload": _enhance_body()})
    assert err.value.code == 95
    assert w.status()["enhanceSkipped"] == {"camera": 0}


@pytest.mark.parametrize(
    "camera,camera_id,query,expected",
    [
        (" ", "cam:outdoor", "type=face", "cam:outdoor"),
        (" ", " ", "camera=%20&cameraId=cam:outdoor", "cam:outdoor"),
        ("", "", "camera=cam:outdoor&cameraId=cam-outdoor", "cam:outdoor"),
        ("cam:outdoor", "", "camera=other", None),
        (" ", "cam:outdoor", "camera=other", None),
        ("", "", "camera=cam:outdoor&cameraId=other", None),
        ("other", "cam:outdoor", "camera=cam:outdoor", None),
        ("", "other", "camera=cam:outdoor", None),
        (" ", "", "camera=%20", None),
    ],
)
async def test_worker_enhance_camera_precedence(tmp_path, camera, camera_id, query, expected):
    w = _worker(tmp_path, enhancer=FaceEnhancer(EnhanceConfig(backend="pillow")))
    w.config.enhance.allowed_cameras = ["CAM-OUTDOOR"]
    body = _enhance_body(
        camera=camera,
        cameraId=camera_id,
        reqUrl=f"/internal/aiprocessors/image/img42?{query}",
    )
    if expected is None:
        with pytest.raises(CommandError) as err:
            await w.submit({"command": "enhanceImage", "payload": body})
        assert err.value.code == 95
        assert w.status()["enhanceSkipped"] == {"camera": 1}
        assert w.status()["queued"] == 0
    else:
        await w.submit({"command": "enhanceImage", "payload": body})
        assert w._queue.get_nowait().payload["camera"] == expected
        assert w.status()["enhanceSkipped"] == {"camera": 0}


async def test_worker_rechecks_queued_enhance_before_fetching(tmp_path, caplog, monkeypatch):
    w = _worker(tmp_path, enhancer=FaceEnhancer(EnhanceConfig(backend="pillow")))
    await w.submit({"command": "enhanceImage", "payload": _enhance_body()})
    w.config.enhance.allowed_cameras = ["another-camera"]

    async def unexpected_fetch(_url):
        raise AssertionError("excluded enhancement fetched media")

    monkeypatch.setattr(w, "_fetch_bytes", unexpected_fetch)
    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        await w.start()
        try:
            await asyncio.wait_for(w._queue.join(), timeout=5)
        finally:
            await w.stop()
    status = w.status()
    assert status["enhanceSkipped"] == {"camera": 1}
    assert status["enhanceCompleted"] == status["enhanceFailed"] == status["completed"] == status["failed"] == 0
    assert "Skipping enhanceImage object=obj7 cam=cam1 reason=camera" in caplog.messages


# --------------------------------------------------------------------------------------
# End-to-end synthetic Protect loopback
# --------------------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("restrict_cameras", [False, True])
async def test_e2e_enhance_image_loopback(tmp_path: Path, restrict_cameras, caplog):
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    from keystone.app import KeystoneRuntime
    from keystone.tls import (
        build_server_ssl_context,
        cert_fingerprint_sha256,
        ensure_device_certificate,
    )
    from keystone.ucp4 import decode_message, make_request, make_response

    source_jpeg = _face_jpeg(64, 88)
    ctrl_cert, ctrl_key = ensure_device_certificate(tmp_path / "ctrl", "021122334455", "127.0.0.1")
    ctrl_ssl = build_server_ssl_context(ctrl_cert, ctrl_key)
    ctrl_fp = cert_fingerprint_sha256(
        x509.load_pem_x509_certificate(ctrl_cert.read_bytes()).public_bytes(
            serialization.Encoding.DER
        )
    )
    control_port, media_port, mgmt_port = _free_port(), _free_port(), _free_port()

    fetches: list[dict[str, Any]] = []
    stored: list[dict[str, Any]] = []
    stored_event = asyncio.Event()
    responses: dict[str, Any] = {}
    holder: dict[str, web.WebSocketResponse] = {}
    ready = asyncio.Event()

    async def ws_control(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if request.headers.get("x-token") != "tok" and request.headers.get("x-adopted") != "true":
            await ws.close(code=1008)
            return ws
        holder["ws"] = ws
        async for frame in ws:
            if frame.type != aiohttp.WSMsgType.BINARY:
                continue
            msg = decode_message(frame.data)
            if msg.header.get("action") == "timeSync":
                t0 = msg.body["t0"]
                await ws.send_bytes(make_response(msg.header["id"], {"t0": t0, "t1": t0, "t2": t0}))
                ready.set()
            elif msg.header.get("type") == "response":
                responses[msg.header["id"]] = msg
        return ws

    async def get_image(request: web.Request) -> web.Response:
        fetches.append(
            {
                "id": request.match_info["image_id"],
                "query": dict(request.query),
                "x-ident": request.headers.get("x-ident"),
            }
        )
        return web.Response(body=source_jpeg, content_type="image/jpeg")

    async def post_enhanced(request: web.Request) -> web.Response:
        # Mirrors Protect service.js multipartParser({keys: [camera, type, smartDetectObject, file]}).
        # Protect matches text parts strictly on Content-Type == "text/plain"; parts carrying
        # "; charset=utf-8" (aiohttp's default for str fields) are dropped, yielding an empty 400.
        reader = await request.multipart()
        parts: dict[str, Any] = {}
        while (part := await reader.next()) is not None:
            content_type = part.headers.get("Content-Type")
            data = await part.read()
            if part.name in ("camera", "type", "smartDetectObject") and (
                content_type != "text/plain" or part.filename is not None
            ):
                continue
            parts[part.name] = {
                "data": data,
                "filename": part.filename,
                "content_type": content_type,
            }
        if parts.get("type", {}).get("data") != b"face":
            return web.Response(status=400)
        if not parts.get("smartDetectObject", {}).get("data") or "file" not in parts:
            return web.Response(status=400)
        stored.append(parts)
        stored_event.set()
        return web.json_response({"success": True})

    ctrl_app = web.Application()
    ctrl_app.router.add_get("/", ws_control)
    media_app = web.Application()
    media_app.router.add_post("/internal/aiprocessors/image/enhanced", post_enhanced)
    media_app.router.add_get("/internal/aiprocessors/image/{image_id}", get_image)
    runners = []
    for app, port in ((ctrl_app, control_port), (media_app, media_port)):
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port, ssl_context=ctrl_ssl).start()
        runners.append(runner)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = control_port
    cfg.controller.media_port = media_port
    cfg.controller.control_fingerprint = ctrl_fp
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.mgmt_port = mgmt_port
    cfg.device.discovery_enabled = False
    cfg.web.enabled = False
    cfg.embeddings.enabled = False
    cfg.enhance.enabled = True
    cfg.enhance.backend = "pillow"
    if restrict_cameras:
        cfg.enhance.allowed_cameras = ["CAM-1"]

    class _NoVision:
        async def close(self) -> None:
            return None

    class _NoEmbed:
        async def close(self) -> None:
            return None

    runtime = KeystoneRuntime(cfg, embedder=_NoEmbed(), vision=_NoVision())  # type: ignore[arg-type]
    await runtime.start()
    try:
        insecure = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        insecure.check_hostname = False
        insecure.verify_mode = ssl.CERT_NONE
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=insecure)) as sess:
            async with sess.get(f"https://127.0.0.1:{mgmt_port}/api/info") as r:
                flags = (await r.json())["featureFlags"]
                assert flags["supportFaceEnhancement"] == {"enabled": True, "version": "v1"}
            async with sess.post(
                f"https://127.0.0.1:{mgmt_port}/api/adopt",
                json={
                    "username": "ubnt",
                    "password": "ubnt",
                    "protocol": "wss",
                    "mode": 0,
                    "token": "tok",
                    "hosts": [f"127.0.0.1:{control_port}"],
                },
            ) as r:
                assert r.status == 200
        await asyncio.wait_for(ready.wait(), timeout=10)
        ws = holder["ws"]

        async def command(action: str, body: dict[str, Any]):
            req_id, frame = make_request(action, body)
            await ws.send_bytes(frame)
            for _ in range(200):
                if req_id in responses:
                    return responses[req_id]
                await asyncio.sleep(0.02)
            raise AssertionError(f"no response to {action}")

        # Non-face enhancement is rejected cleanly without crashing or calling back.
        bad = await command("enhanceImage", _enhance_body(type="vehicle"))
        assert bad.header["errorCode"] == 22
        assert "type" in bad.header["error"]

        if restrict_cameras:
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="keystone.worker"):
                rejected = await command("enhanceImage", _enhance_body(camera="cam2"))
            assert rejected.header["errorCode"] == 95
            assert not fetches and not stored
            assert "Skipping enhanceImage object=obj7 cam=cam2 reason=camera" in caplog.messages
            assert all(record.levelno < logging.WARNING for record in caplog.records)

        resp = await command("enhanceImage", _enhance_body())
        assert resp.header["errorCode"] == 0
        assert resp.body == {"status": "queued", "operation": "enhanceImage"}

        await asyncio.wait_for(stored_event.wait(), timeout=15)
        assert fetches == [
            {
                "id": "img42",
                "query": {"type": "face", "camera": "cam1", "smartDetectObject": "obj7"},
                "x-ident": runtime.store.mac,
            }
        ]
        (parts,) = stored
        assert set(parts) == {"camera", "type", "smartDetectObject", "file"}
        assert parts["camera"]["data"] == b"cam1"
        assert parts["type"]["data"] == b"face"
        assert parts["smartDetectObject"]["data"] == b"obj7"
        assert parts["file"]["filename"] == "enhanced.jpg"
        assert parts["file"]["content_type"] == "image/jpeg"
        out = _decode(parts["file"]["data"])
        assert out.mode == "RGB" and out.size == (128, 176)

        # The callback can succeed while the worker is still saving activity history.
        assert runtime.worker is not None
        await asyncio.wait_for(runtime.worker._queue.join(), timeout=5)
        status = runtime.get_status()
        assert status["worker"]["enhanceCompleted"] == 1
        assert status["worker"]["enhanceSkipped"] == {"camera": int(restrict_cameras)}
        assert status["worker"]["enhance"] == 0
        assert status["enhance"]["enhanced"] == 1
        assert status["enhance"]["backend"] == "pillow"

        queue = await command("getTaskQueueInfo", {})
        assert queue.body["UI_AUTO_FACE_ENHANCE"] == 0
        assert queue.body["UI_TASK_NUM"] == 0
    finally:
        await runtime.stop()
        for runner in runners:
            await runner.cleanup()


@pytest.mark.skipif(
    not __import__("os").environ.get("KEYSTONE_TEST_GFPGAN_DIR"),
    reason="set KEYSTONE_TEST_GFPGAN_DIR to a dir holding the verified GFPGANv1.4.onnx",
)
def test_real_gfpgan_model_smoke():
    """Opt-in: run the real pinned GFPGAN v1.4 ONNX (SHA-256 verified, no download)."""
    import os

    model_dir = os.environ["KEYSTONE_TEST_GFPGAN_DIR"]
    e = FaceEnhancer(EnhanceConfig(enabled=True, model_dir=model_dir, auto_download=False))
    src = _face_jpeg(58, 84)
    out = _decode(e.enhance_sync(src))
    assert e.status()["lastBackend"] == "gfpgan", e.last_error
    assert out.size[0] / out.size[1] == pytest.approx(58 / 84, abs=0.01)
    arr = np.asarray(out, dtype=np.float32)
    bg = arr[out.size[1] // 2, :4].mean(0)
    assert bg[2] > bg[1] > bg[0]  # blue background stays blue (no RGB/BGR swap)
    gray = arr.mean(2)
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    assert lap.var() > 5.0  # restored detail, not a flat or garbled image
