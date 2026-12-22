"""768-dim CLIP ViT-L/14 ONNX embedder (with auto-download) + optional Ollama text embedder."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import urllib.request
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

import aiohttp
import numpy as np
from keystone_perception.adapters import l2_normalize as _l2_normalize
from keystone_perception.model_assets import CLIP_HF_REPO as DEFAULT_CLIP_HF_REPO
from keystone_perception.model_assets import CLIP_HF_REVISION, CLIP_INT8_SHA256
from keystone_perception.onnx_models import _clip_text_feed, _clip_text_inputs
from PIL import Image

from .brand import USER_AGENT
from .config import AccelerationConfig, EmbeddingsConfig
from .coreai_clip import (
    CLIP_DIM,
    CLIP_IMAGE_SIZE,
    CLIP_MAX_BATCH,
    COREAI_PROVIDER,
    CoreAIVisionSession,
)
from .npu_runtime import NpuGraph
from .ort_runtime import (
    CPU_EP,
    MIGRAPHX_EP,
    GuardedSession,
    create_onnx_session,
    extract_openvino_device,
    outputs_are_finite,
    session_provider_label,
)

LOG = logging.getLogger(__name__)

CLIP_MODEL_NAME = "clip-ViT-L-14"
OPENAI_CLIP_MODEL = "openai-vit-l-14"
LAION_CLIP_MODEL = "laion-vit-l-14"
LAION_CLIP_HF_REPO = "immich-app/ViT-L-14__laion2b-s32b-b82k"
CLIP_FILE_SHA256: dict[str, str] = {
    "tokenizer.json": CLIP_INT8_SHA256["tokenizer.json"],
    "onnx/text_model.onnx": "a86051a90491b97e2ea1d0351ef664926735bca7536034384f901915ee91fd69",
    "onnx/vision_model.onnx": "ff49f8aa57c7abfd26e382eb083e4dbf988505223a9bd3767dbfd4e729206709",
    "onnx/text_model_fp16.onnx": "643d385d6adbc4b9067f3f94384cc63a8409accb1bfd414496d17df84b161032",
    "onnx/vision_model_fp16.onnx": "6e6b9e280b73bdc432b6c3b1c05f33596bbe5570f6825f1174eaa207fc1d22dc",
    "onnx/text_model_int8.onnx": CLIP_INT8_SHA256["onnx/text_model_int8.onnx"],
    "onnx/vision_model_int8.onnx": CLIP_INT8_SHA256["onnx/vision_model_int8.onnx"],
    "onnx/text_model_uint8.onnx": "077a7465c2ba220652730ecbe6dba495d83f636020dff15dc2ebbc11bf07c5ba",
    "onnx/vision_model_uint8.onnx": "1bffe274bab282da1c079be283a63a065abaaa94dcf44516029c46dbd98ecf8a",
    "onnx/text_model_q4.onnx": "d8e9252842c59ee28957f6ae30c3c69a5f7376710dc8e71fd9530e4a8deadb0e",
    "onnx/vision_model_q4.onnx": "44b58d41e61a6307ca4984ab5029ea28f3a1669a1d2b189d478dfbe8d86bc192",
    "onnx/text_model_q4f16.onnx": "664ff30b5aec9a7733cc4ff5cdd78747723657e78a56a8c6175da767731a386c",
    "onnx/vision_model_q4f16.onnx": "46c54f1fdabca466ed8f02967347d5070c8a05211f93f2e390140befc26c441f",
}
LAION_CLIP_HF_REVISION = "e5110eda8c77f29d31f35237287eb7fe0b4508a0"
LAION_CLIP_FILE_SHA256 = {
    "textual/tokenizer.json": "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35",
    "textual/model.onnx": "6e2f5898775541b21035d50926d98adefbf289d1416c2076bced0eae0d08c386",
    "visual/model.onnx": "8c9582839bf76c0dbfc1b3a06aabb75cc88a00b50a6ce2d964c5f98d9e4b6ad4",
}
CLIP_MODEL_SOURCES: dict[str, tuple[str, str, dict[str, str]]] = {
    OPENAI_CLIP_MODEL: (DEFAULT_CLIP_HF_REPO, CLIP_HF_REVISION, CLIP_FILE_SHA256),
    LAION_CLIP_MODEL: (LAION_CLIP_HF_REPO, LAION_CLIP_HF_REVISION, LAION_CLIP_FILE_SHA256),
}
_CLIP_CONTEXT = 77
_CLIP_BOS_ID = 49406
_CLIP_EOS_ID = 49407
_CLIP_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
_CLIP_STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)

# embeddings.quantization -> ONNX filename suffix in the Xenova/clip-vit-large-patch14 repo.
# Benchmarked on onnxruntime CPUExecutionProvider (see https://keystone.armstr.ng/docs/hardware/sizing/#low-memory-tuning):
#   fp32  - reference weights (vision 1160 MB + text 472 MB on disk)
#   fp16  - numerically ~identical, but the CPU EP upcasts it: MORE RAM and slower than fp32;
#           only worth it on a GPU execution provider
#   int8  - ~4x smaller, ~74% less RSS, same CPU latency, ranks stay compatible with fp32 vectors
#   uint8 - same size as int8 but noticeably less faithful; prefer int8
#   q4 / q4f16 - smallest vision weights, ~4x slower vision inference on CPU
CLIP_QUANTIZATIONS: dict[str, str] = {
    "fp32": "",
    "fp16": "_fp16",
    "int8": "_int8",
    "uint8": "_uint8",
    "q4": "_q4",
    "q4f16": "_q4f16",
}
_QUANTIZATION_ALIASES = {"float32": "fp32", "float16": "fp16", "": "fp32"}


def normalize_clip_model(value: str, *, backend: str = "clip") -> str:
    """Normalize the profile name, including ViT-L/14 and underscore spellings."""
    key = str(value).strip().lower().replace("_", "-").replace("/", "-")
    key = {"openai": OPENAI_CLIP_MODEL, "laion": LAION_CLIP_MODEL}.get(key, key)
    if key not in CLIP_MODEL_SOURCES:
        raise ValueError(
            f"Unsupported embeddings.model {value!r}; choose one of {', '.join(CLIP_MODEL_SOURCES)}"
        )
    normalized_backend = str(backend or "clip").strip().lower()
    if key != OPENAI_CLIP_MODEL and normalized_backend != "clip":
        raise ValueError(
            f"embeddings.model {key!r} requires embeddings.backend: clip "
            "(KEYSTONE_EMBEDDINGS_BACKEND=clip)"
        )
    return key


def normalize_quantization(value: str, *, model: str = OPENAI_CLIP_MODEL) -> str:
    """Return the canonical embeddings.quantization name or raise ValueError."""
    key = str(value or "").strip().lower()
    key = _QUANTIZATION_ALIASES.get(key, key)
    if key not in CLIP_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported embeddings.quantization {value!r}; "
            f"choose one of {', '.join(CLIP_QUANTIZATIONS)}"
        )
    if model == LAION_CLIP_MODEL and key != "fp32":
        raise ValueError(
            f"embeddings.model {model!r} requires embeddings.quantization: fp32 "
            "(KEYSTONE_EMBEDDINGS_QUANTIZATION=fp32)"
        )
    return key


def clip_model_files(
    quantization: str, *, model: str = OPENAI_CLIP_MODEL
) -> tuple[str, str, str]:
    """Relative repo paths (tokenizer, text model, vision model) for a CLIP profile."""
    model = normalize_clip_model(model)
    quantization = normalize_quantization(quantization, model=model)
    if model == LAION_CLIP_MODEL:
        return "textual/tokenizer.json", "textual/model.onnx", "visual/model.onnx"
    suffix = CLIP_QUANTIZATIONS[quantization]
    return (
        "tokenizer.json",
        f"onnx/text_model{suffix}.onnx",
        f"onnx/vision_model{suffix}.onnx",
    )


class Embedder(Protocol):
    model_name: str
    dimensions: int

    async def prepare(self) -> None: ...
    async def embed_text(self, text: str) -> list[float]: ...
    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]: ...
    async def close(self) -> None: ...


class BatchImageEmbedder(Protocol):
    """Optional extension: whole-image embeddings for many images in one forward pass.

    Returns one entry per input, in order; None marks an image that could not be decoded.
    Callers must fall back to Embedder.embed_image_crops when an embedder lacks this method.
    """

    async def embed_images_batch(self, images: list[bytes]) -> list[list[float] | None]: ...


class BatchTextEmbedder(Protocol):
    """Optional extension: batched text embeddings in a single forward pass."""

    async def embed_texts_batch(
        self, texts: Sequence[str], *, batch_size: int = 128
    ) -> list[list[float]]: ...


def l2_normalize(values: Any, expected_dim: int = CLIP_DIM) -> list[float]:
    return _l2_normalize(values, expected_dim)


def _clip_normalization(model: str) -> tuple[Any, Any]:
    """Channel mean and standard deviation of 0..1 pixels for a CLIP profile."""
    return (0.5, 0.5) if model == LAION_CLIP_MODEL else (_CLIP_MEAN, _CLIP_STD)


def preprocess_clip_image(img: Image.Image, *, model: str = OPENAI_CLIP_MODEL) -> np.ndarray:
    """CLIP ViT-L/14 preprocessing: shortest side 224 bicubic, center crop, normalize CHW."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = CLIP_IMAGE_SIZE / min(w, h)
    rgb = rgb.resize(
        (max(CLIP_IMAGE_SIZE, round(w * scale)), max(CLIP_IMAGE_SIZE, round(h * scale))),
        Image.Resampling.BICUBIC,
    )
    rw, rh = rgb.size
    left = (rw - CLIP_IMAGE_SIZE) // 2
    top = (rh - CLIP_IMAGE_SIZE) // 2
    rgb = rgb.crop((left, top, left + CLIP_IMAGE_SIZE, top + CLIP_IMAGE_SIZE))
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    mean, std = _clip_normalization(model)
    pixels = (pixels - mean) / std
    return pixels.transpose(2, 0, 1)


def _clip_output_name(sess: Any, preferred: str) -> str:
    names = [out.name for out in sess.get_outputs()]
    return preferred if preferred in names else names[0]


def _download_file(
    url: str, dest: Path, expected_sha256: str | None = None, on_bytes: Callable[[int], None] | None = None
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    LOG.info("Downloading %s -> %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                hasher.update(chunk)
                out.write(chunk)
                if on_bytes is not None:
                    on_bytes(len(chunk))
        digest = hasher.hexdigest()
        if expected_sha256 and digest != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}"
            )
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class ClipOnnxEmbedder:
    """Local CLIP ViT-L/14 ONNX embedder (768-dim joint image+text space).

    The vision encoder and tokenizer load in prepare(). With embeddings.lazy_text_model the
    text encoder is only loaded on the first embed_text() call (Find Anything NL_PARSE or the
    first reverification job) and can be unloaded again after
    embeddings.text_model_idle_unload_seconds of inactivity. All model files, including the text
    encoder, are still downloaded during prepare() so the first text query never waits on the
    network and offline hosts fail fast at startup instead of at query time.
    """

    model_name = CLIP_MODEL_NAME
    dimensions = CLIP_DIM

    def __init__(
        self,
        config: EmbeddingsConfig,
        *,
        cache_dir: Path | None = None,
        acceleration: AccelerationConfig | None = None,
        allow_spinning: bool = True,
    ) -> None:
        self.config = config
        self.cache_dir = cache_dir
        self.acceleration = acceleration
        self.allow_spinning = allow_spinning
        self.model_dir = Path(config.model_dir)
        self.clip_model = normalize_clip_model(config.model)
        default_repo = CLIP_MODEL_SOURCES[self.clip_model][0]
        self.hf_repo = str(config.hf_repo or "").strip() or default_repo
        self.quantization = normalize_quantization(config.quantization, model=self.clip_model)
        self.cache_id = f"clip:{self.hf_repo}:{self.clip_model}:{self.quantization}"
        self.lazy_text_model = bool(getattr(config, "lazy_text_model", False))
        self.text_idle_unload_seconds = max(
            0.0, float(getattr(config, "text_model_idle_unload_seconds", 0) or 0)
        )
        tok_rel, text_rel, vision_rel = clip_model_files(self.quantization, model=self.clip_model)
        self._files = (tok_rel, text_rel, vision_rel)
        self._tokenizer_path = self.model_dir / tok_rel
        self._text_path = self.model_dir / text_rel
        self._vision_path = self.model_dir / vision_rel
        self._text_sess: Any = None
        self._vision_sess: Any = None
        self._tokenizer: Any = None
        self._lock = asyncio.Lock()  # guards prepare()/vision load
        self._text_lock = asyncio.Lock()  # guards lazy text load/unload
        self._ready = False
        self._text_last_used = 0.0
        self._unload_handle: asyncio.TimerHandle | None = None
        self._unload_task: asyncio.Task[None] | None = None
        self.text_model_loads = 0
        self.text_model_unloads = 0

    @property
    def _openvino_device(self) -> str | None:
        return extract_openvino_device(self.active_provider)

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def text_model_loaded(self) -> bool:
        return self._text_sess is not None

    @property
    def active_provider(self) -> str:
        return session_provider_label(self._vision_sess) if self._vision_sess is not None else "unloaded"

    @property
    def text_active_provider(self) -> str:
        return session_provider_label(self._text_sess) if self._text_sess is not None else "unloaded"

    @property
    def _vision_model_name(self) -> str:
        if self.active_provider == COREAI_PROVIDER:
            return Path(self.config.coreai_vision_model).name
        return self._vision_path.name

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.active_provider,
            "textProvider": self.text_active_provider,
            "openvinoDevice": self._openvino_device,
            "modelProfile": self.clip_model,
            "quantization": self.quantization,
            "visionModel": self._vision_model_name,
            "textModel": self._text_path.name,
            "textModelLoaded": self.text_model_loaded,
            "lazyTextModel": self.lazy_text_model,
            "textModelIdleUnloadSeconds": self.text_idle_unload_seconds,
            "textModelLoads": self.text_model_loads,
            "textModelUnloads": self.text_model_unloads,
        }

    async def prepare(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            await asyncio.to_thread(self._ensure_and_load_sync)
            self._ready = True

    def _ensure_files_sync(self) -> None:
        default_repo, pinned_revision, pinned_hashes = CLIP_MODEL_SOURCES[self.clip_model]
        is_pinned = self.hf_repo == default_repo
        revision, hashes = (pinned_revision, pinned_hashes) if is_pinned else ("main", {})
        for rel in self._files:
            target = self.model_dir / rel
            if not target.is_file():
                if not self.config.auto_download:
                    raise FileNotFoundError(
                        f"Missing CLIP model file for {self.clip_model} "
                        f"with quantization={self.quantization}: {target}"
                    )
                expected_sha256 = hashes[rel] if is_pinned else None
                if not is_pinned:
                    LOG.warning(
                        "Custom embeddings.hf_repo=%s: skipping pinned SHA-256 check for %s",
                        self.hf_repo,
                        rel,
                    )
                url = f"https://huggingface.co/{self.hf_repo}/resolve/{revision}/{rel}"
                _download_file(url, target, expected_sha256=expected_sha256)

    def _load_clip_session(self, path: Path, *, encoder: str) -> tuple[GuardedSession, str]:
        npu_graph = None
        if encoder == "vision":
            mean, std = _clip_normalization(self.clip_model)
            npu_graph = NpuGraph("embedding", CLIP_IMAGE_SIZE, mean=mean * 255, std=std * 255)
        sess, provider = create_onnx_session(
            path,
            threads=self.config.threads,
            allow_spinning=self.allow_spinning,
            acceleration=self.acceleration,
            graph_cache_dir=self.cache_dir,
            allow_cuda=True,
            # OpenAI text inputs vary in length, which triggers repeated MIGraphX compilation.
            allow_migraphx=encoder == "vision",
            openvino_require_finite=True,
            label=f"clip:{encoder}",
            npu_graph=npu_graph,
        )
        if provider == CPU_EP:
            return sess, provider
        try:
            if encoder == "vision":
                sample = np.zeros((1, 3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE), dtype=np.float32)
                feed = {sess.get_inputs()[0].name: sample}
            else:
                feed = _clip_text_feed(
                    _clip_text_inputs(sess),
                    [(_CLIP_BOS_ID, _CLIP_EOS_ID)],
                    pad_id=_CLIP_EOS_ID,
                    min_length=_CLIP_CONTEXT,
                )
            # The startup probe has its own fallback path and reason.
            if outputs_are_finite(sess.run(None, feed, check_openvino_outputs=False)):
                return sess, session_provider_label(sess)
            reason = "CLIP sanity check produced non-finite output."
            LOG.warning("CLIP %s on %s produced non-finite output", encoder, provider)
        except Exception as exc:
            error = str(exc)
            reason = f"CLIP sanity check failed: {error}"
            LOG.warning("CLIP %s sanity check failed on %s: %s", encoder, provider, error)
        requested_provider = sess.requested_provider or provider
        # Release the failed accelerated session before allocating the CPU replacement so
        # both copies of the model aren't resident at once on memory-constrained hosts.
        del sess
        cpu, active = create_onnx_session(
            path,
            threads=self.config.threads,
            allow_spinning=self.allow_spinning,
            acceleration=self.acceleration,
            graph_cache_dir=self.cache_dir,
            allow_openvino=False,
            label=f"clip:{encoder}",
        )
        cpu.record_cpu_fallback(requested_provider, reason)
        return cpu, active

    def _load_vision_session(self) -> GuardedSession:
        use_coreai = bool(self.config.coreai_vision_model)
        if use_coreai and self.clip_model != OPENAI_CLIP_MODEL:
            LOG.warning("Core AI CLIP does not support %s; using ONNX vision", self.clip_model)
            use_coreai = False
        if not use_coreai or (
            self.acceleration is not None and (
                not self.acceleration.enabled
                or self.acceleration.provider != "auto"
                or "clip:vision" in self.acceleration.cpu_models
            )
        ):
            return self._load_clip_session(self._vision_path, encoder="vision")[0]
        if self.quantization != "fp32" or self.hf_repo != DEFAULT_CLIP_HF_REPO:
            LOG.warning("Core AI CLIP requires the default CLIP repo and fp32 profile; using ONNX")
            return self._load_clip_session(self._vision_path, encoder="vision")[0]

        def load_cpu() -> GuardedSession:
            return create_onnx_session(
                self._vision_path, threads=self.config.threads, allow_spinning=self.allow_spinning,
                allow_openvino=False, label="clip:vision",
            )[0]

        try:
            session = CoreAIVisionSession(Path(self.config.coreai_vision_model), self.config.coreai_python)
        except Exception as exc:
            LOG.warning("Could not start Core AI CLIP vision: %s; using CPU", exc)
            cpu = load_cpu()
            cpu.record_cpu_fallback(COREAI_PROVIDER, f"Core AI initialization failed: {exc}")
            return cpu

        return GuardedSession(
            session, label="clip:vision", provider=COREAI_PROVIDER, cpu_fallback=lambda: load_cpu().wrapped
        )

    def _ensure_and_load_sync(self) -> None:
        self._ensure_files_sync()

        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(_CLIP_CONTEXT)
        vision = self._load_vision_session()
        try:
            if not self.lazy_text_model:
                self._text_sess = self._load_text_session_sync()
        except BaseException:
            if isinstance(vision.wrapped, CoreAIVisionSession):
                vision.close()
            raise
        self._vision_sess = vision
        LOG.info(
            "Loaded CLIP ViT-L/14 (profile=%s, ONNX cache=%s, quantization=%s, vision=%s, text=%s, "
            "provider=%s, threads=%d)",
            self.clip_model,
            self.model_dir,
            self.quantization,
            self._vision_model_name,
            "loaded" if self._text_sess is not None else "lazy (loads on first text query)",
            self.active_provider,
            self.config.threads,
        )

    def _load_text_session_sync(self) -> Any:
        if not self._text_path.is_file():
            # Files are fetched in prepare(); re-check in case the cache was pruned since.
            self._ensure_files_sync()
        started = time.monotonic()
        sess, provider = self._load_clip_session(self._text_path, encoder="text")
        self.text_model_loads += 1
        LOG.info(
            "Loaded CLIP text encoder %s in %.2fs (provider=%s, load #%d)",
            self._text_path.name,
            time.monotonic() - started,
            provider,
            self.text_model_loads,
        )
        return sess

    async def _acquire_text_session(self) -> Any:
        await self.prepare()
        async with self._text_lock:
            if self._text_sess is None:
                self._text_sess = await asyncio.to_thread(self._load_text_session_sync)
            self._text_last_used = time.monotonic()
            self._arm_idle_unload()
            return self._text_sess

    def _arm_idle_unload(self) -> None:
        if not self.lazy_text_model or self.text_idle_unload_seconds <= 0:
            return
        if self._unload_handle is not None:
            self._unload_handle.cancel()
        loop = asyncio.get_running_loop()
        self._unload_handle = loop.call_later(self.text_idle_unload_seconds, self._spawn_unload)

    def _spawn_unload(self) -> None:
        self._unload_handle = None
        self._unload_task = asyncio.get_running_loop().create_task(self._maybe_unload_text())

    async def _maybe_unload_text(self) -> None:
        async with self._text_lock:
            if self._text_sess is None:
                return
            idle = time.monotonic() - self._text_last_used
            if idle + 1e-3 < self.text_idle_unload_seconds:
                self._arm_idle_unload()
                return
            # In-flight encodes hold their own session reference, so dropping ours is safe.
            self._text_sess = None
            self.text_model_unloads += 1
            LOG.info("Unloaded idle CLIP text encoder after %.0fs without text queries", idle)

    def _encode_text_sync(self, text: str, sess: Any = None) -> list[float]:
        return self._encode_texts_sync([text], sess=sess, batch_size=1)[0]

    def _encode_texts_sync(
        self, texts: Sequence[str], *, sess: Any = None, batch_size: int = 128
    ) -> list[list[float]]:
        if not texts:
            return []
        sess = sess if sess is not None else self._text_sess
        inputs = _clip_text_inputs(sess)
        output_name = _clip_output_name(sess, "text_embeds")
        token_to_id = getattr(self._tokenizer, "token_to_id", None)
        eos_id = token_to_id("<|endoftext|>") if callable(token_to_id) else None
        if eos_id is None:
            eos_id = _CLIP_EOS_ID
        encode_batch = getattr(self._tokenizer, "encode_batch", None)
        step = 1 if inputs[0].shape[0] == 1 else max(1, int(batch_size))
        results: list[list[float]] = []
        for start in range(0, len(texts), step):
            chunk = [str(t).lower() for t in texts[start : start + step]]
            encodings = (
                encode_batch(chunk)
                if callable(encode_batch)
                else [self._tokenizer.encode(t) for t in chunk]
            )
            feed = _clip_text_feed(inputs, [enc.ids for enc in encodings], pad_id=eos_id)
            embeds = sess.run([output_name], feed)[0]
            for row in embeds:
                results.append(l2_normalize(row.tolist(), CLIP_DIM))
        return results

    def _encode_image_crops_sync(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]:
        with Image.open(BytesIO(image_bytes)) as img:
            img.load()
            w, h = img.size
            tensors = []
            for x1, y1, x2, y2 in regions or [(0.0, 0.0, 1.0, 1.0)]:
                left = max(0, min(w - 1, int(x1 * w)))
                top = max(0, min(h - 1, int(y1 * h)))
                right = max(left + 1, min(w, round(x2 * w)))
                bottom = max(top + 1, min(h, round(y2 * h)))
                tensors.append(
                    preprocess_clip_image(img.crop((left, top, right, bottom)), model=self.clip_model)
                )
        embeds = self._run_vision(np.stack(tensors).astype(np.float32))
        return [l2_normalize(row.tolist(), CLIP_DIM) for row in embeds]

    def _run_vision(self, batch: np.ndarray) -> np.ndarray:
        sess = self._vision_sess
        providers = (session_provider_label(sess), getattr(sess, "gpu_retry_provider", None))
        if providers[0] == COREAI_PROVIDER:
            return sess.run(["image_embeds"], {"pixel_values": batch})[0]
        image_input = sess.get_inputs()[0]
        output_names = [_clip_output_name(sess, "image_embeds")]
        if len(batch) > 1 and (image_input.shape[0] == 1 or MIGRAPHX_EP in providers):
            # The pinned LAION vision graph has a fixed batch of 1.
            # MIGraphX compiles a program per input shape, so keep the batch size at 1, also
            # on a CPU fallback that can return to MIGraphX before this batch runs
            return np.concatenate(
                [sess.run(output_names, {image_input.name: image[None]})[0] for image in batch]
            )
        return sess.run(output_names, {image_input.name: batch})[0]

    def _encode_images_sync(self, images: list[bytes]) -> list[list[float] | None]:
        """Embed whole images in batched forward passes; undecodable images map to None."""
        tensors: list[np.ndarray] = []
        slots: list[int] = []
        for idx, data in enumerate(images):
            try:
                with Image.open(BytesIO(data)) as img:
                    img.load()
                    tensors.append(preprocess_clip_image(img, model=self.clip_model))
                slots.append(idx)
            except Exception as exc:  # PIL raises many types for truncated/corrupt bytes
                LOG.debug("Skipping undecodable image #%d (%d bytes): %s", idx, len(data), exc)
        out: list[list[float] | None] = [None] * len(images)
        for start in range(0, len(tensors), CLIP_MAX_BATCH):
            batch = np.stack(tensors[start : start + CLIP_MAX_BATCH]).astype(np.float32)
            embeds = self._run_vision(batch)
            for offset, row in enumerate(embeds):
                out[slots[start + offset]] = l2_normalize(row.tolist(), CLIP_DIM)
        return out

    async def embed_images_batch(self, images: list[bytes]) -> list[list[float] | None]:
        if not images:
            return []
        await self.prepare()
        return await asyncio.to_thread(self._encode_images_sync, images)

    async def embed_text(self, text: str) -> list[float]:
        sess = await self._acquire_text_session()
        return await asyncio.to_thread(self._encode_text_sync, text, sess)

    async def embed_texts_batch(
        self, texts: Sequence[str], *, batch_size: int = 128
    ) -> list[list[float]]:
        if not texts:
            return []
        sess = await self._acquire_text_session()
        return await asyncio.to_thread(
            self._encode_texts_sync, list(texts), sess=sess, batch_size=batch_size
        )

    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]:
        await self.prepare()
        return await asyncio.to_thread(self._encode_image_crops_sync, image_bytes, regions)

    async def close(self) -> None:
        if self._unload_handle is not None:
            self._unload_handle.cancel()
            self._unload_handle = None
        if self._unload_task is not None and not self._unload_task.done():
            self._unload_task.cancel()
        self._unload_task = None
        self._text_sess = None
        vision = getattr(self._vision_sess, "wrapped", None)
        if isinstance(vision, CoreAIVisionSession):
            await asyncio.to_thread(vision.close)
        self._vision_sess = None
        self._tokenizer = None
        self._ready = False


class OllamaTextEmbedder:
    """Optional zero-download 768-dim embedder backed by Ollama (e.g., nomic-embed-text)."""

    model_name = CLIP_MODEL_NAME  # Protect basic Find Anything expects this model label for 768-dim
    dimensions = CLIP_DIM

    def __init__(self, config: EmbeddingsConfig) -> None:
        self.config = config
        self._session: aiohttp.ClientSession | None = None
        self.active_provider = f"ollama:{config.ollama_model}"

    async def prepare(self) -> None:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30),
                headers={"User-Agent": USER_AGENT},
            )

    async def embed_text(self, text: str) -> list[float]:
        await self.prepare()
        assert self._session is not None
        base = self.config.ollama_base_url.rstrip("/")
        url = f"{base}/embed" if base.endswith("/api") else f"{base}/api/embed"
        async with self._session.post(
            url, json={"model": self.config.ollama_model, "input": text}
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Ollama embed HTTP {resp.status}")
            data = await resp.json()
        embeddings = data.get("embeddings") or []
        if not embeddings:
            raise RuntimeError("Ollama returned no embeddings")
        return l2_normalize(embeddings[0], CLIP_DIM)

    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]]
    ) -> list[list[float]]:
        raise NotImplementedError(
            "Ollama text embedder cannot directly embed raw images; use backend='clip' for image crops."
        )

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


def create_embedder(
    config: EmbeddingsConfig, *, acceleration: AccelerationConfig | None = None, cache_dir: Path | None = None
) -> Embedder:
    backend = str(config.backend or "clip").strip().lower()
    if backend == "clip":
        return ClipOnnxEmbedder(config, acceleration=acceleration, cache_dir=cache_dir)
    if backend == "ollama":
        normalize_clip_model(config.model, backend=backend)
        return OllamaTextEmbedder(config)
    raise ValueError(f"Unsupported embeddings backend: {config.backend!r}")
