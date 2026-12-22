"""Face Image Enhancement for UniFi Protect's ``enhanceImage`` command.

Face crops use one of two backends:

* ``gfpgan`` - GFPGAN v1.4 (TencentARC, Apache-2.0) exported to ONNX, run on onnxruntime's CPU
  execution provider. The weights are downloaded on first use from a Hugging Face repository
  pinned to an immutable commit and verified by SHA-256 before they are ever loaded.
* ``pillow`` - a zero-download, near-zero-RAM fallback (Lanczos upscale, tone-preserving
  autocontrast, adaptive unsharp mask) for 2 GiB hosts.

Plate and object crops use luminance enhancement or, with ``plate_sr=True``, an optional
Real-ESRGAN general x4v3 ONNX model (Xintao Wang, BSD-3-Clause).

GFPGAN contract (verified against the pinned ONNX graph): input ``input`` float32
``[1, 3, 512, 512]`` RGB scaled to ``[-1, 1]``; output float32 ``[1, 3, 512, 512]`` in the same
space. Arbitrary (small, non-square) face crops are symmetric-padded to a square, resized to
512, restored, and cropped back to the original aspect ratio.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import tempfile
import threading
import time
import traceback
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from keystone_perception.vlm import CameraNotAllowedError
from PIL import Image, ImageFilter, ImageOps

from .brand import USER_AGENT
from .config import AccelerationConfig, EnhanceConfig
from .ort_runtime import OPENVINO_EP, create_onnx_session, session_provider_label

LOG = logging.getLogger(__name__)

ENHANCE_BACKENDS = ("gfpgan", "pillow")
GFPGAN_SIZE = 512
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_INPUT_PIXELS = 24_000_000
MIN_INPUT_SIDE = 8
_RELOAD_COOLDOWN_SECONDS = 300.0


@dataclass(frozen=True)
class EnhanceModelSpec:
    """A single ONNX file in a Hugging Face repo, pinned to a commit and a SHA-256 digest."""

    name: str
    hf_repo: str
    revision: str
    filename: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo}/resolve/{self.revision}/{self.filename}"

    @property
    def model_id(self) -> str:
        return f"{self.name}:{self.sha256[:12]}"


# GFPGAN v1.4 (TencentARC/GFPGAN, Apache-2.0; v1.4 uses the "Clean" StyleGAN2 generator, so none
# of the NVIDIA-licensed CUDA ops). ONNX export hosted under an Apache-2.0 card; the same bytes
# (identical LFS SHA-256) are mirrored by other public repos.
GFPGAN_V14 = EnhanceModelSpec(
    name="gfpgan-v1.4",
    hf_repo="neurobytemind/GFPGANv1.4.onnx",
    revision="e3fd467e3a83420614abb9bf0b1c2c3addd359bc",
    filename="GFPGANv1.4.onnx",
    sha256="cd7311b8d9e13cdb1e208b12363182da58c7bf45e26d1aa67bbeac4751aae92e",
    size=340_256_686,
)


# SkillSafe FP32 export of Xintao Wang's BSD-3-Clause SRVGGNetCompact weights.
PLATE_SR_X4 = EnhanceModelSpec(
    name="realesr-general-x4v3",
    hf_repo="skillsafe-ai/realesr-general-x4v3",
    revision="042a40bc4c918349ad3e2e607a68ae509a4c27b5",
    filename="model.onnx",
    sha256="a946f7a9397021b9b6b7e71df3d2821b04cc09ff244423b7ca79cb191ce4a00e",
    size=4_866_428,
)


def normalize_backend(value: str) -> str:
    key = str(value or "").strip().lower()
    if key not in ENHANCE_BACKENDS:
        raise ValueError(
            f"Unsupported enhance.backend {value!r}; choose one of {', '.join(ENHANCE_BACKENDS)}"
        )
    return key


# --------------------------------------------------------------------------------------
# Model download + integrity
# --------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=900) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def ensure_enhance_model(
    spec: EnhanceModelSpec, model_dir: Path, *, auto_download: bool
) -> Path:
    """Return a SHA-256-verified local path for ``spec``, downloading it if allowed.

    The download lands in a unique ``.part`` file; a digest mismatch deletes the partial file and raises,
    so an unverified model is never loaded.
    """
    target = model_dir / spec.filename
    if target.is_file():
        digest = _sha256_file(target)
        if digest == spec.sha256:
            return target
        LOG.warning("Enhance model %s has unexpected SHA-256 %s; re-fetching", target, digest)
        # Keep the old path until a verified replacement is ready.
    if not auto_download:
        raise FileNotFoundError(f"Missing enhance model {target} (enhance.auto_download is false)")

    model_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=model_dir, suffix=".part", delete=False) as tmp:
        part = Path(tmp.name)
    LOG.info("Downloading %s (%.0f MB) -> %s", spec.url, spec.size / 1e6, target)
    try:
        _download(spec.url, part)
        digest = _sha256_file(part)
        if digest != spec.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {spec.filename}: got {digest}, expected {spec.sha256}"
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------------------
# Image helpers (pure functions; unit-tested without onnxruntime)
# --------------------------------------------------------------------------------------


def decode_image(data: bytes) -> Image.Image:
    """Decode untrusted image bytes into an upright RGB image with size/pixel guards."""
    if not data:
        raise ValueError("Empty image payload")
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError(f"Image payload too large ({len(data)} bytes)")
    with Image.open(BytesIO(data)) as probe:
        w, h = probe.size
        if w * h > MAX_INPUT_PIXELS:
            raise ValueError(f"Image too large ({w}x{h})")
        probe.load()
        img = ImageOps.exif_transpose(probe)
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (0, 0, 0))
            flat.paste(rgba, mask=rgba.getchannel("A"))
            img = flat
        else:
            img = img.convert("RGB")
    if min(img.size) < MIN_INPUT_SIDE:
        raise ValueError(f"Image too small to enhance ({img.size[0]}x{img.size[1]})")
    return img


def fit_within(size: tuple[int, int], max_side: int) -> tuple[int, int]:
    """Downscale ``size`` (never upscale) so its long side is at most ``max_side``."""
    w, h = size
    long_side = max(w, h)
    if long_side <= max_side:
        return w, h
    scale = max_side / long_side
    return max(1, round(w * scale)), max(1, round(h * scale))


def encode_jpeg(img: Image.Image, quality: int) -> bytes:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality), optimize=True)
    return buf.getvalue()


@dataclass(frozen=True)
class PadInfo:
    """Where the original crop sits inside the padded square fed to the model."""

    width: int
    height: int
    side: int
    left: int
    top: int


def gfpgan_preprocess(img: Image.Image, size: int = GFPGAN_SIZE) -> tuple[np.ndarray, PadInfo]:
    """Pad an RGB crop to a centered square, resize to ``size``, return NCHW RGB in [-1, 1]."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    side = max(w, h)
    left = (side - w) // 2
    top = (side - h) // 2
    if side != w or side != h:
        rgb = np.pad(
            rgb,
            ((top, side - h - top), (left, side - w - left), (0, 0)),
            mode="symmetric",
        )
    square = Image.fromarray(rgb, "RGB")
    if side != size:
        square = square.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(square, dtype=np.float32) / 255.0
    tensor = ((arr - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32), PadInfo(w, h, side, left, top)


def gfpgan_postprocess(output: np.ndarray, pad: PadInfo, max_side: int) -> Image.Image:
    """Map a ``[1, 3, S, S]`` [-1, 1] RGB output back to the original crop's aspect ratio."""
    if output.ndim != 4 or output.shape[0] != 1 or output.shape[1] != 3:
        raise ValueError(f"Unexpected GFPGAN output shape {tuple(output.shape)}")
    chw = np.nan_to_num(output[0], nan=0.0, posinf=1.0, neginf=-1.0)
    hwc = np.clip((chw.transpose(1, 2, 0) + 1.0) * 127.5, 0.0, 255.0)
    out = Image.fromarray(np.rint(hwc).astype(np.uint8), "RGB")
    size = out.size[0]
    scale = size / pad.side
    box = (
        round(pad.left * scale),
        round(pad.top * scale),
        round((pad.left + pad.width) * scale),
        round((pad.top + pad.height) * scale),
    )
    restored = out.crop(box)
    target = fit_within(restored.size, max_side)
    if target != restored.size:
        restored = restored.resize(target, Image.Resampling.LANCZOS)
    return restored


def laplacian_variance(img: Image.Image) -> float:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    )
    return float(lap.var())


def gentle_contrast(img: Image.Image, *, max_gain: float = 1.35) -> Image.Image:
    """Hue-preserving luminance stretch (1st..99th percentile), gain capped at ``max_gain``.

    Unlike ``ImageOps.autocontrast`` this never blows flat skin tones out to white: the same
    linear map is applied to all three channels and only low-contrast (e.g. IR/night) crops get
    a meaningful boost.
    """
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lo, hi = np.percentile(luma, [1.0, 99.0])
    spread = float(hi - lo)
    if spread < 1.0:
        return img.convert("RGB")
    # Full gain only for flat crops (spread <= 60); tapers to none at spread >= 180.
    gain = 1.0 + (max_gain - 1.0) * float(np.clip((180.0 - spread) / 120.0, 0.0, 1.0))
    mid = float(lo + hi) / 2.0
    lift = max(0.0, 110.0 - mid) * 0.4  # brighten only genuinely dark crops
    if gain <= 1.001 and lift <= 0.5:
        return img.convert("RGB")
    out = np.clip((rgb - mid) * gain + mid + lift, 0.0, 255.0)
    return Image.fromarray(np.rint(out).astype(np.uint8), "RGB")


def pillow_enhance(img: Image.Image, max_side: int) -> Image.Image:
    """Zero-download enhancement: <=2x Lanczos, gentle contrast, adaptive unsharp mask."""
    w, h = img.size
    long_side = max(w, h)
    scale = min(2.0, max_side / long_side)
    target = (max(1, round(w * scale)), max(1, round(h * scale)))
    out = img.convert("RGB")
    if target != out.size:
        out = out.resize(target, Image.Resampling.LANCZOS)
    out = gentle_contrast(out)
    # Blurrier sources get a stronger mask; already-crisp crops are only touched lightly.
    sharpness = laplacian_variance(out)
    percent = 90 if sharpness < 60 else 60 if sharpness < 250 else 35
    radius = 1.2 + 0.4 * max(0.0, scale - 1.0)
    return out.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=3))


# --------------------------------------------------------------------------------------
# FaceEnhancer
# --------------------------------------------------------------------------------------


def enhance_plate_crop(img_or_bytes: Image.Image | bytes, *, max_side: int = 1024) -> Image.Image:
    """Offline plate enhancement. Increase local lettering contrast in luminance only."""
    img = decode_image(img_or_bytes) if isinstance(img_or_bytes, bytes) else img_or_bytes
    target = fit_within((3 * img.width, 3 * img.height), max_side)
    y, cb, cr = img.convert("RGB").resize(target, Image.Resampling.LANCZOS).convert("YCbCr").split()
    # A wide mask increases local contrast under uneven lighting. A narrow one sharpens strokes.
    y = y.filter(ImageFilter.UnsharpMask(radius=7, percent=55, threshold=3))
    y = y.filter(ImageFilter.UnsharpMask(radius=1.3, percent=100, threshold=2))
    return Image.merge("YCbCr", (y, cb, cr)).convert("RGB")


def _default_ort_session(path: Path, threads: int) -> Any:
    session, _ = create_onnx_session(path, threads=threads, label="enhance:gfpgan")
    return session


_ort_session = _default_ort_session


class FaceEnhancer:
    """Lazy-loading face restorer with optional idle unload and a Pillow safety net.

    ``enhance_sync`` is thread-safe and runs off the event loop (via ``enhance``). If the GFPGAN
    model cannot be loaded or fails at inference, the request is still served by the Pillow
    backend so Protect always gets an image; the failure is surfaced in ``status()``.
    """

    def __init__(
        self,
        config: EnhanceConfig,
        *,
        spec: EnhanceModelSpec = GFPGAN_V14,
        plate_sr: bool = False,
        acceleration: AccelerationConfig | None = None,
    ) -> None:
        self.config = config
        self.acceleration = acceleration
        self.backend = normalize_backend(config.backend)
        self.spec = spec
        self.plate_sr = plate_sr
        self._sr_session: Any | None = None
        self._sr_failed_at: float | None = None
        self.model_dir = Path(config.model_dir).expanduser() if config.model_dir else Path(".")
        self.max_side = int(config.max_output_side)
        self.quality = int(config.jpeg_quality)
        self.idle_unload_seconds = max(0.0, float(config.idle_unload_seconds or 0))

        self._lock = threading.Lock()  # guards session load/unload + serializes inference
        self._session: Any | None = None
        self._input_name = "input"
        self._load_failed_at: float | None = None
        self._last_used = 0.0
        self._unload_handle: asyncio.TimerHandle | None = None

        self.enhanced = 0
        self.failed = 0
        self.fallbacks = 0
        self.loads = 0
        self.unloads = 0
        self.last_error: str | None = None
        self.last_elapsed_ms = 0
        self.last_backend: str | None = None

    # -- lifecycle -----------------------------------------------------------------------

    @property
    def model_id(self) -> str:
        return self.spec.model_id if self.backend == "gfpgan" else "pillow"

    @property
    def loaded(self) -> bool:
        return self._session is not None or self._sr_session is not None

    @property
    def active_provider(self) -> str:
        session = self._session
        if session is not None:
            return session_provider_label(session)
        return "pillow" if self.backend == "pillow" else "unloaded"

    @property
    def sr_provider(self) -> str:
        session = self._sr_session
        return session_provider_label(session) if session is not None else "unloaded"

    def _load_locked(self) -> Any:
        if self._session is not None:
            return self._session
        path = ensure_enhance_model(
            self.spec, self.model_dir, auto_download=bool(self.config.auto_download)
        )
        started = time.monotonic()
        if _ort_session is _default_ort_session:
            session, provider = create_onnx_session(
                path,
                threads=self.config.threads,
                acceleration=self.acceleration,
                allow_openvino=True,
                allow_cuda=True,
                allow_migraphx=True,
                allow_coreml=(
                    self.spec == GFPGAN_V14
                    and self.acceleration is not None
                    and self.acceleration.coreml_compute_units == "ALL"
                ),
                label="enhance:gfpgan",
            )
        else:
            session = _ort_session(path, self.config.threads)
            provider = session_provider_label(session)
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or len(outputs) < 1:
            raise RuntimeError("GFPGAN ONNX graph must have exactly one input")
        shape = list(inputs[0].shape)
        if len(shape) != 4 or shape[1] != 3 or shape[2:] != [GFPGAN_SIZE, GFPGAN_SIZE]:
            raise RuntimeError(f"Unexpected GFPGAN input shape {shape}")
        self._input_name = inputs[0].name
        self._session = session
        self._load_failed_at = None
        self.loads += 1
        LOG.info(
            "Loaded face enhancer %s (provider=%s, %d threads) in %.1fs",
            self.spec.model_id,
            provider,
            self.config.threads,
            time.monotonic() - started,
        )
        return session

    def prepare_sync(self) -> None:
        """Eagerly download/verify/load the model (no-op for the Pillow backend)."""
        if self.backend != "gfpgan":
            return
        with self._lock:
            self._load_locked()

    async def prepare(self) -> None:
        await asyncio.to_thread(self.prepare_sync)

    def unload(self) -> bool:
        with self._lock:
            return self._unload_locked()

    def _unload_locked(self) -> bool:
        count = int(self._session is not None) + int(self._sr_session is not None)
        self._session = self._sr_session = None
        self.unloads += count
        return bool(count)

    def unload_if_idle(self, now: float | None = None) -> bool:
        with self._lock:
            idle = (time.monotonic() if now is None else now) - self._last_used
            if self.idle_unload_seconds <= 0 or idle + 1e-3 < self.idle_unload_seconds:
                return False
            return self._unload_locked()

    async def close(self) -> None:
        if self._unload_handle is not None:
            self._unload_handle.cancel()
            self._unload_handle = None
        self.unload()

    # -- inference -----------------------------------------------------------------------

    def _run_gfpgan(self, img: Image.Image) -> Image.Image:
        tensor, pad = gfpgan_preprocess(img)
        session = self._load_locked()
        output = session.run(None, {self._input_name: tensor})[0]
        return gfpgan_postprocess(np.asarray(output, dtype=np.float32), pad, self.max_side)

    def _load_plate_sr_locked(self, *, allow_openvino: bool) -> None:
        path = ensure_enhance_model(
            PLATE_SR_X4, self.model_dir / PLATE_SR_X4.name,
            auto_download=bool(self.config.auto_download),
        )
        self._sr_session, _ = create_onnx_session(
            path, threads=self.config.threads, acceleration=self.acceleration,
            allow_openvino=allow_openvino, label="enhance:realesr-general-x4v3",
        )
        self.loads += 1

    def _run_plate_sr(self, img: Image.Image) -> Image.Image:
        if self._sr_session is None:
            self._load_plate_sr_locked(allow_openvino=True)
        tensor = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        feeds = {"input": np.ascontiguousarray(tensor)}
        fallback_error: str | None = None
        try:
            output = self._sr_session.run(None, feeds)[0]
        except Exception as exc:
            # Some OpenVINO devices compile dynamic shapes only on their first run.
            if not self.sr_provider.startswith(OPENVINO_EP):
                raise
            LOG.warning(
                "OpenVINO plate SR inference failed; retrying on CPU\n%s",
                traceback.format_exc().rstrip(),
            )
            fallback_error = f"Inference failed: {exc}"
        if fallback_error is not None:
            requested = self._sr_session.requested_provider
            # Exit the except block before clearing the session so its traceback frame
            # doesn't keep the failed OpenVINO session alive while CPU loads.
            self._sr_session = None
            self._load_plate_sr_locked(allow_openvino=False)
            self._sr_session.record_cpu_fallback(requested, fallback_error)
            output = self._sr_session.run(None, feeds)[0]
        if output.shape != (1, 3, img.height * 4, img.width * 4) or not np.isfinite(output).all():
            raise ValueError("Invalid plate super-resolution output")
        rgb = (output[0].transpose(1, 2, 0).clip(0, 1) * 255).round().astype(np.uint8)
        restored = Image.fromarray(rgb)
        return restored.resize(fit_within(restored.size, self.max_side), Image.Resampling.LANCZOS)

    def enhance_sync(
        self, data: bytes, kind: str = "face", *, camera_id: str | None = None,
    ) -> bytes:
        """Return a JPEG for a face (default), plate, or object crop."""
        if not self.config.allows_camera(camera_id):
            raise CameraNotAllowedError(f"Camera {camera_id!r} is not allowed for face enhancement")
        if kind not in ("face", "plate", "object"):
            raise ValueError(f"Unknown enhancement kind {kind!r}")
        with self._lock:
            return self._enhance_locked(data, kind)

    def _enhance_locked(self, data: bytes, kind: str) -> bytes:
        started = time.monotonic()
        try:
            img = decode_image(data)
        except Exception:
            self.failed += 1
            raise
        backend = "pillow"
        result: Image.Image | None = None
        if kind != "face":
            # Bound the CNN activation memory and bypass SR for already large images.
            if self.plate_sr and max(img.size) <= 512:
                if self._sr_failed_at is None or started - self._sr_failed_at >= _RELOAD_COOLDOWN_SECONDS:
                    try:
                        result = self._run_plate_sr(img)
                        backend = PLATE_SR_X4.name
                        self._sr_failed_at = None
                    except Exception as exc:
                        self._sr_session = None
                        self._sr_failed_at = time.monotonic()
                        self.last_error = f"{type(exc).__name__}: {exc}"
                        LOG.warning("Plate SR failed (%s); using Pillow", self.last_error)
                if result is None:
                    self.fallbacks += 1
            if result is None:
                result = enhance_plate_crop(img, max_side=self.max_side)
        elif self.backend == "gfpgan":
            cooling = (
                self._load_failed_at is not None
                and self._session is None
                and time.monotonic() - self._load_failed_at < _RELOAD_COOLDOWN_SECONDS
            )
            if not cooling:
                try:
                    result = self._run_gfpgan(img)
                    backend = "gfpgan"
                except Exception as exc:
                    if self._session is None:
                        self._load_failed_at = time.monotonic()
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    LOG.error("GFPGAN enhancement failed (%s); using Pillow fallback", self.last_error)
            if result is None:
                self.fallbacks += 1
        if result is None:
            result = pillow_enhance(img, self.max_side)
        jpeg = encode_jpeg(result, self.quality)
        self._last_used = time.monotonic()
        self.enhanced += 1
        self.last_backend = backend
        self.last_elapsed_ms = int((self._last_used - started) * 1000)
        return jpeg

    async def enhance(
        self, data: bytes, kind: str = "face", *, camera_id: str | None = None,
    ) -> bytes:
        jpeg = await asyncio.to_thread(self.enhance_sync, data, kind, camera_id=camera_id)
        self._arm_idle_unload()
        return jpeg

    def _arm_idle_unload(self) -> None:
        if self.idle_unload_seconds <= 0 or not self.loaded:
            return
        if self._unload_handle is not None:
            self._unload_handle.cancel()
        loop = asyncio.get_running_loop()
        self._unload_handle = loop.call_later(self.idle_unload_seconds, self._on_idle_timer)

    def _on_idle_timer(self) -> None:
        self._unload_handle = None
        # Never block the event loop on the inference lock: hop to a thread.
        asyncio.get_running_loop().run_in_executor(None, self.unload_if_idle)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "backend": self.backend,
            "provider": self.active_provider,
            "model": self.model_id,
            "modelLoaded": self._session is not None,
            "plateSrLoaded": self._sr_session is not None,
            "plateSrProvider": self.sr_provider,
            "threads": self.config.threads,
            "maxOutputSide": self.max_side,
            "idleUnloadSeconds": self.idle_unload_seconds,
            "enhanced": self.enhanced,
            "failed": self.failed,
            "fallbacks": self.fallbacks,
            "loads": self.loads,
            "unloads": self.unloads,
            "lastBackend": self.last_backend,
            "lastElapsedMs": self.last_elapsed_ms,
            "lastError": self.last_error,
        }


# Both public names share the same model cache and lifecycle on each instance.
ImageEnhancer = FaceEnhancer
