"""Built-in local vision captions with OpenVINO GenAI (``vision.provider: openvino``).

The model runs in-process on a dedicated worker thread, so captions need no external inference
service. Models come from a pinned catalog (``data/openvino_vlm_models.json``): each file is
downloaded on first use from a fixed Hugging Face commit and checked against its SHA-256.
The device follows ``acceleration.openvino_device`` (or ``vision.device``), with a CPU fallback.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from importlib import resources
from pathlib import Path
from typing import Any

from .config import AccelerationConfig, VisionConfig

LOG = logging.getLogger(__name__)

CATALOG: dict[str, dict[str, Any]] = json.loads(
    resources.files("keystone").joinpath("data/openvino_vlm_models.json").read_text(encoding="utf-8")
)
OPENVINO_MODELS = tuple(CATALOG)
DEFAULT_OPENVINO_MODEL = "qwen3-vl-4b"
_MODEL_FILE = "openvino_language_model.xml"  # present in every exported VLM folder
_VERIFIED_MARKER = ".keystone-verified"
_HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/{path}"
# Hint that detections share the GPU first. Even without it, detection latency barely moves while a
# caption generates (the caption itself slows down); the hint is kept for GPUs that honour it.
_GPU_PROPERTIES = {"MODEL_PRIORITY": "LOW"}
_WARMUP_SIZE = (1540, 288)  # Keystone's 3-frame strip, so the first caption doesn't compile shapes

Downloader = Callable[[str, Path, str, Callable[[int], None]], None]
_MAX_TAGS = 12  # small models can repeat tags until max_tokens cuts the JSON off
_MAX_ITEMS = 6
#: How long a cancelled caption may hold the model's thread before it counts as stuck in the driver.
#: The streamer stops a healthy run at its next token; prefill (no tokens) takes well under this.
_HANG_GRACE_S = 120.0
_OUT_OF_MEMORY_RE = re.compile(r"out[ _]of[ _](?:\w+[ _])?memory|failed to allocate", re.IGNORECASE)


def _bounded_schema(schema: Any) -> Any:
    """Copy ``schema`` with ``maxItems`` on every array, so the grammar ends lists in time."""
    if isinstance(schema, list):
        return [_bounded_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {key: _bounded_schema(value) for key, value in schema.items()}
    if out.get("type") == "array" and "maxItems" not in out:
        out["maxItems"] = _MAX_ITEMS
    props = out.get("properties")
    if isinstance(props, dict) and isinstance(props.get("tags"), dict) and props["tags"].get("type") == "array":
        props["tags"] = {**props["tags"], "maxItems": schema["properties"]["tags"].get("maxItems", _MAX_TAGS)}
    return out


def normalize_openvino_model(value: Any, *, ollama_default: str = "") -> str:
    """Return a catalog key (``qwen3-vl-2b`` | ``-4b`` | ``-8b``) or a local model folder.

    Accepts the key, ``2b``/``4b``/``8b``, or the Hugging Face repo id. An empty value, or the
    Ollama default model left over from the stock config, selects the default model.
    """
    text = str(value or "").strip()
    if not text or (ollama_default and text == ollama_default):
        return DEFAULT_OPENVINO_MODEL
    lowered = text.lower()
    for key, spec in CATALOG.items():
        if lowered in (key, key.rsplit("-", 1)[-1], spec["repo"].lower()):
            return key
    if text.startswith(("/", "./", "~")) or (len(text) > 2 and text[1] == ":"):
        return str(Path(text).expanduser().resolve())  # a folder exported by the user (optimum-cli)
    choices = ", ".join(OPENVINO_MODELS)
    raise ValueError(
        f"vision.model {text!r} is not a built-in OpenVINO caption model. Use one of {choices}, "
        "or the path of an exported OpenVINO VLM folder."
    )


def _size_ok(path: Path, meta: dict[str, Any]) -> bool:
    return path.is_file() and path.stat().st_size == meta["size"]


def openvino_model_verified(key: str, model_dir: Path) -> bool:
    """True when catalog model ``key`` is fully downloaded and verified in ``model_dir/key``.

    A marker file records a verified revision, so this only compares file sizes instead of
    re-hashing gigabytes.
    """
    spec = CATALOG[key]
    folder = model_dir / key
    marker = folder / _VERIFIED_MARKER
    return (
        all(_size_ok(folder / rel, meta) for rel, meta in spec["files"].items())
        and marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == spec["revision"]
    )


def ensure_openvino_model(
    key: str,
    model_dir: Path,
    *,
    auto_download: bool = True,
    downloader: Downloader | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Make sure every file of catalog model ``key`` is in ``model_dir/key`` with the pinned hash."""
    from .embedder import _download_file
    from .face import _sha256_file

    spec = CATALOG[key]
    folder = model_dir / key
    if openvino_model_verified(key, model_dir):
        return folder
    marker = folder / _VERIFIED_MARKER
    marker.unlink(missing_ok=True)
    files: dict[str, dict[str, Any]] = spec["files"]
    total = sum(int(f["size"]) for f in files.values())
    fetch = downloader or _download_file
    done = 0

    def advance(n: int) -> None:
        nonlocal done
        done += n
        if on_progress is not None:
            on_progress(done, total)

    for rel, meta in files.items():
        path = folder / rel
        if _size_ok(path, meta) and _sha256_file(path) == meta["sha256"]:
            advance(int(meta["size"]))
            continue
        if not auto_download:
            raise RuntimeError(
                f"{key}: {rel} is missing or changed in {folder} and vision.auto_download is off"
            )
        url = _HF_URL.format(repo=spec["repo"], revision=spec["revision"], path=rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch(url, path, meta["sha256"], advance)
    marker.write_text(spec["revision"] + "\n", encoding="utf-8")
    return folder


def device_candidates(requested: str) -> tuple[list[str], str | None]:
    """Devices to try in order, ending with CPU, plus why the requested device wasn't usable.

    Raises when the isolated OpenVINO probe crashed or hung: loading OpenVINO in-process, even on
    CPU, could then take Keystone down with it.
    """
    from .ort_runtime import GPU_WATCHDOG, _resolve_openvino_device, probe_openvino_status

    probe = probe_openvino_status()
    if probe.crashed:
        raise RuntimeError(f"{probe.error}. Not loading the caption model in-process.")
    if GPU_WATCHDOG.suspended:
        return ["CPU"], "GPU suspended after repeated device losses"
    if requested.strip().upper() == "AUTO":
        requested = "AUTO:GPU,NPU,CPU"  # VLMPipeline needs concrete devices; bare AUTO means an accelerator, else CPU
    resolved, reason = _resolve_openvino_device(requested)
    if resolved is None:
        return ["CPU"], reason
    _mode, sep, targets = resolved.upper().partition(":")
    names = targets.split(",") if sep else [resolved.upper()]
    out = [name.strip().split("_", 1)[0] for name in names]  # ORT-style GPU_FP16 -> GPU
    out = [name for name in out if name and name not in ("AUTO", "CPU")] + ["CPU"]
    return list(dict.fromkeys(out)), reason


def _device_failure(exc: Exception) -> bool:
    """A lost device or exhausted memory: retrying the same run without a schema can't help."""
    from .ort_runtime import is_device_lost_error

    message = str(exc)
    return is_device_lost_error(message) or bool(_OUT_OF_MEMORY_RE.search(message))


def _perf_summary(result: Any) -> str:
    # Metrics are optional and individual getters can vary by OpenVINO GenAI version.
    metrics = None
    with suppress(Exception):
        metrics = getattr(result, "perf_metrics", None)
    if metrics is None:
        return ""
    fields = []
    for key, getter, unit in (
        ("generate", "get_generate_duration", "ms"),
        ("vision", "get_vision_encoding_duration", "ms"),
        ("embed", "get_prepare_embeddings_duration", "ms"),
        ("ttft", "get_ttft", "ms"),
        ("tpot", "get_tpot", "ms"),
        ("throughput", "get_throughput", "tok/s"),
    ):
        with suppress(Exception):
            value = getattr(metrics, getter)().mean
            fields.append(f" {key}={value:.1f}{unit}")
    input_tokens = output_tokens = None
    with suppress(Exception):
        input_tokens = int(metrics.get_num_input_tokens())
    with suppress(Exception):
        output_tokens = int(metrics.get_num_generated_tokens())
    if input_tokens is not None or output_tokens is not None:
        fields.append(f" tokens={input_tokens if input_tokens is not None else '?'}/"
                      f"{output_tokens if output_tokens is not None else '?'}")
    return "".join(fields)


class _Cancelled(Exception):
    """The caller gave up; generation stopped early."""


class _PipelineRunner:
    """Adapts a VLMPipeline to ``run()`` so ``GuardedSession`` counts its runs and reports GPU loss."""

    def __init__(self, pipe: Any) -> None:
        self.pipe = pipe

    def run(self, system: str, user: str, tensors: list[Any], config: Any, streamer: Any) -> Any:
        self.pipe.start_chat(system)
        try:
            return self.pipe.generate(user, images=tensors, generation_config=config, streamer=streamer)
        finally:
            self.pipe.finish_chat()


class OpenVinoCaptioner:
    """One local VLM. Loads lazily, generates one caption at a time on its own thread."""

    def __init__(self, vision: VisionConfig, acceleration: AccelerationConfig | None = None) -> None:
        accel = acceleration or AccelerationConfig()
        self.model = vision.model
        self.spec = CATALOG.get(self.model)
        self.model_dir = Path(vision.model_dir or "models/vision")
        self.label = f"vlm:{self.model if self.spec else Path(self.model).name}"
        from .ort_runtime import forces_cpu

        cpu = forces_cpu(accel, self.label)  # the same rule as the ONNX sessions
        self.requested_device = "CPU" if cpu else (vision.device or accel.openvino_device or "AUTO:GPU,CPU").strip()
        self.cache_dir = str(Path(accel.openvino_cache_dir) / "genai") if accel.openvino_cache_dir else ""
        self.auto_download = bool(vision.auto_download)
        self.state = "idle"  # idle | downloading | loading | ready | failed
        self.device: str | None = None
        self.fallback_reason: str | None = None
        self.last_error: str | None = None
        self.download_done = 0
        self.download_total = int(self.spec["size"]) if self.spec else 0
        self.load_seconds: float | None = None
        self.structured = True
        self.downloader: Downloader | None = None
        self.pipeline_factory: Callable[[str, str, dict[str, Any]], Any] | None = None
        self._session: Any = None
        self._failed_devices: dict[str, str] = {}  # devices that failed real captions, skipped on reload
        self._failures_in_a_row = 0
        self._running: threading.Event | None = None  # the cancel flag of the caption on the thread
        self._stuck = False  # a cancelled run never returned: the one worker thread is gone
        self._stuck_lock = threading.Lock()  # the run finishing and the hang check never both win
        self._waiting: set[asyncio.Future[str]] = set()  # captions submitted to the thread, not yet done
        self._closing = threading.Event()
        self._publish_lock = threading.Lock()  # close() and a finishing load never both win
        self._prepare_lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="keystone-vlm")

    # -- loading -------------------------------------------------------------------------------
    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self.state == "ready" or self._stuck:  # a reload would queue behind the stuck thread
                return
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, self._load_sync)

    def _check_closing(self) -> None:
        if self._closing.is_set():
            raise _Cancelled()

    def _progress(self, done: int, total: int) -> None:
        self._check_closing()  # shutdown: stop the download within one chunk instead of finishing gigabytes
        self.download_done, self.download_total = done, total

    def _model_path(self) -> Path:
        if self.spec is None:
            path = Path(self.model)
            if not (path / _MODEL_FILE).is_file():
                raise RuntimeError(f"{path} is not an exported OpenVINO VLM folder (no {_MODEL_FILE})")
            return path
        self.state = "downloading"
        return ensure_openvino_model(
            self.model, self.model_dir, auto_download=self.auto_download,
            downloader=self.downloader, on_progress=self._progress,
        )

    def _new_pipeline(self, path: str, device: str, props: dict[str, Any]) -> Any:
        if self.pipeline_factory is not None:
            return self.pipeline_factory(path, device, props)
        import openvino_genai

        return openvino_genai.VLMPipeline(path, device, **props)

    def _open_pipeline(self, path: str, device: str) -> Any:
        props: dict[str, Any] = {"CACHE_DIR": self.cache_dir} if self.cache_dir else {}
        if device.startswith("GPU"):
            props.update(_GPU_PROPERTIES)
        try:
            return self._new_pipeline(path, device, props)
        except Exception as exc:
            if "MODEL_PRIORITY" not in props or "priority" not in str(exc).lower():
                raise
            props.pop("MODEL_PRIORITY")  # older plugin builds reject the hint
            return self._new_pipeline(path, device, props)

    @property
    def active_provider(self) -> str:
        from .ort_runtime import OPENVINO_EP

        return f"{OPENVINO_EP}({self.device})" if self.device and self._session is not None else "unloaded"

    def _load_sync(self) -> None:
        from .ort_runtime import OPENVINO_EP, GuardedSession

        self._session = None
        try:
            # Both checks come before the download, so a setup that can't run the model fetches nothing.
            if self.pipeline_factory is None and importlib.util.find_spec("openvino_genai") is None:
                raise RuntimeError(
                    "vision.provider openvino needs the openvino-genai package: use an -intel image, "
                    "the Home Assistant app on amd64, or KEYSTONE_ACCEL=intel for a native install"
                )
            candidates, reason = device_candidates(self.requested_device)
            path = str(self._model_path())
            self.state = "loading"
            errors = [reason] if reason else []
            errors += [f"{device}: {error}" for device, error in self._failed_devices.items()]
            started = time.monotonic()
            session: Any = None
            fallback: str | None = None
            for device in (d for d in candidates if d not in self._failed_devices):
                self._check_closing()
                fallback = "; ".join(errors) or None
                try:
                    session = GuardedSession(
                        _PipelineRunner(self._open_pipeline(path, device)), label=self.label,
                        provider=f"{OPENVINO_EP}({device})",
                        requested_provider=f"{OPENVINO_EP}({self.requested_device})",
                        fallback_reason=fallback,
                    )
                    self._warm_up(session)
                    self.device = device
                    break
                except _Cancelled:
                    raise
                except Exception as exc:
                    session = None  # drop the failed pipeline before the next device loads its own
                    errors.append(f"{device}: {type(exc).__name__}: {exc}"[:400])
                    LOG.warning("Local vision model failed on %s: %s", device, exc)
            if session is None:
                raise RuntimeError("; ".join(errors) or "no OpenVINO device could load the model")
            with self._publish_lock:
                self._check_closing()  # close() ran during the compile: don't publish a session after it
                self._session = session
            self.fallback_reason = fallback
            self.load_seconds = round(time.monotonic() - started, 1)
            self.last_error = None
            self.state = "ready"
            LOG.info("Local vision model %s ready on %s in %.1fs", self.model, self.device, self.load_seconds)
        except _Cancelled:
            self.state = "idle"
            LOG.info("Local vision model %s: load stopped for shutdown", self.model)
        except Exception as exc:
            self.state = "failed"
            self.last_error = f"{type(exc).__name__}: {exc}"[:2000]
            LOG.error("Local vision model %s failed to load: %s", self.model, self.last_error)

    def _warm_up(self, session: Any) -> None:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", _WARMUP_SIZE, (40, 40, 40)).save(buf, format="JPEG")
        schema = {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]}
        tensors = self._tensors([buf.getvalue()])
        self._run(session, "Return JSON.", "Describe this image.", tensors, schema, 32, self._closing, watch_hang=True)

    # -- generation ----------------------------------------------------------------------------
    async def generate(
        self, system: str, user: str, images: list[bytes], *, schema: dict[str, Any] | None = None,
        max_tokens: int = 220,
    ) -> str:
        """Run one prompt with JPEG images. Also the entry point for other image questions."""
        await self.prepare()
        if self.state != "ready":
            raise RuntimeError(f"Local vision model not ready: {self.last_error or self.state}")
        cancel = threading.Event()
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            self._executor, self._generate_sync, system, user, images, schema, max_tokens, cancel
        )
        self._waiting.add(future)
        try:
            return await future
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if self._stuck and not (task and task.cancelling()):  # _check_stuck dropped this queued caption
                raise RuntimeError(f"Local vision model not ready: {self.last_error}") from None
            cancel.set()  # the streamer stops at the next token, freeing the GPU for whoever needs it
            loop.call_later(_HANG_GRACE_S, self._check_stuck, cancel)
            raise
        finally:
            self._waiting.discard(future)

    def _check_stuck(self, cancel: threading.Event) -> None:
        """Runs on the event loop ``_HANG_GRACE_S`` after a cancel: is that run still on the thread?

        A pipeline waiting on a GPU fence that never signals produces no token, so the streamer never
        sees the cancel and every later caption would queue behind it until its own budget ran out.
        """
        with self._stuck_lock:
            if self._running is not cancel or self._stuck or self._closing.is_set():
                return
            self._stuck = True
        self.state = "failed"
        self.last_error = (
            f"Caption generation on {self.device} did not return {_HANG_GRACE_S:.0f} s after it was "
            "cancelled: the OpenVINO pipeline is stuck (GPU driver hang?). Restart Keystone to recover."
        )
        LOG.error("Local vision model %s: %s", self.model, self.last_error)
        for waiting in list(self._waiting):  # captions queued behind the stuck run fail now, not at their budget
            waiting.cancel()
        from .ort_runtime import GPU_WATCHDOG

        GPU_WATCHDOG.report_hang(self.label, self.active_provider, self.last_error)

    def _generate_sync(
        self, system: str, user: str, images: list[bytes], schema: dict[str, Any] | None,
        max_tokens: int, cancel: threading.Event,
    ) -> str:
        if cancel.is_set():
            raise _Cancelled()
        session = self._session
        if session is None:
            raise RuntimeError("Local vision model not loaded")
        tensors = self._tensors(images)
        self._running = cancel
        try:
            text = self._run(session, system, user, tensors, schema, max_tokens, cancel)
        except _Cancelled:
            raise
        except Exception as exc:
            self._failures_in_a_row += 1
            if self.device != "CPU" and (_device_failure(exc) or self._failures_in_a_row >= 2):
                # The next load skips this device, so a GPU that keeps failing on real frames falls back
                # to CPU instead of reloading (and passing warm-up) on the same GPU again.
                self._failed_devices[str(self.device)] = f"{type(exc).__name__}: {exc}"[:400]
            self.state = "idle"  # reload on the next caption (GuardedSession reported any GPU loss)
            raise
        finally:
            with self._stuck_lock:
                self._running = None
                recovered, self._stuck = self._stuck, False
            if recovered:  # the driver let go after all: reload on the next caption
                LOG.warning("Local vision model %s: the stuck caption returned; reloading", self.model)
                self.state = "idle"
        self._failures_in_a_row = 0
        return text

    @staticmethod
    def _tensors(images: list[bytes]) -> list[Any]:
        import numpy as np
        import openvino
        from PIL import Image

        return [
            openvino.Tensor(np.array(Image.open(io.BytesIO(img)).convert("RGB"), dtype=np.uint8)[None])
            for img in images
        ]

    def _run(
        self, session: Any, system: str, user: str, tensors: list[Any], schema: dict[str, Any] | None,
        max_tokens: int, cancel: threading.Event, *, watch_hang: bool = False,
    ) -> str:
        import openvino_genai as og

        config = og.GenerationConfig()
        config.max_new_tokens = max(16, min(int(max_tokens or 220), 1024))
        config.do_sample = False
        structured = False
        if schema and self.structured:
            try:
                config.structured_output_config = og.StructuredOutputConfig(
                    json_schema=json.dumps(_bounded_schema(schema))
                )
                structured = True
            except Exception as exc:
                LOG.warning("Structured output unavailable for the local vision model: %s", exc)
                self.structured = False

        def streamer(_text: str) -> Any:
            return (og.StreamingStatus.CANCEL if cancel.is_set() else og.StreamingStatus.RUNNING).value

        # Warm-up uses the shared GPU hang watchdog; live captions use the cancellation grace timer.
        run_kwargs = {} if watch_hang else {"hang_timeout_s": None}
        started = time.monotonic()
        try:
            result = session.run(system, user, tensors, config, streamer, **run_kwargs)
        except Exception as exc:
            if not structured or cancel.is_set() or _device_failure(exc):
                raise
            LOG.warning("Structured generation failed (%s); retrying without a schema", exc)
            config.structured_output_config = None
            result = session.run(system, user, tensors, config, streamer, **run_kwargs)
            self.structured = False  # only once the schema-less run worked: the grammar was the problem
            structured = False
        wall_ms = (time.monotonic() - started) * 1000
        if cancel.is_set():
            raise _Cancelled()
        texts = getattr(result, "texts", None)
        text = str(texts[0] if texts else result)
        if LOG.isEnabledFor(logging.DEBUG):
            from .ort_runtime import extract_openvino_device

            LOG.debug(
                "OpenVINO caption model=%s device=%s wall=%.1fms structured=%s chars=%d%s",
                self.model, extract_openvino_device(session.provider), wall_ms, structured, len(text),
                _perf_summary(result),
            )
        return text

    # -- lifecycle and status ------------------------------------------------------------------
    def begin_shutdown(self) -> None:
        """Stop a load in progress at its next stage (download chunk, device, warm-up token)."""
        with self._publish_lock:
            self._closing.set()
            self._session = None

    def close(self) -> None:
        self.begin_shutdown()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "label": self.spec["label"] if self.spec else Path(self.model).name,
            "state": self.state,
            "device": self.device,
            "requestedDevice": self.requested_device,
            "fallbackReason": self.fallback_reason,
            "lastError": self.last_error,
            "loadSeconds": self.load_seconds,
            "sizeBytes": self.download_total,
        }
        if self.spec:
            out["repo"] = self.spec["repo"]
            out["revision"] = self.spec["revision"][:12]
        if self.state == "downloading":
            out["downloadedBytes"] = self.download_done
        return out
