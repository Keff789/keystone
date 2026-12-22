"""Shared ONNX Runtime acceleration and FFmpeg hardware decode probes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import re
import signal
import site
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from keystone_perception.onnx_models import _cpu_isa, _probe_run

from .hw_probe import probe_vaapi_device as probe_vaapi_device
from .hw_probe import probe_videotoolbox as probe_videotoolbox
from .npu_runtime import NpuGraph, NpuSession, npu_provider

if TYPE_CHECKING:
    from .config import AccelerationConfig

LOG = logging.getLogger(__name__)

ACCEL_PROVIDERS = ("auto", "cpu", "openvino", "coreml", "cuda", "migraphx")
OPENVINO_PRECISIONS = ("FP16", "FP32", "ACCURACY")
OPENVINO_ONNX_BACKENDS = ("auto", "onnxruntime", "openvino")
COREML_COMPUTE_UNITS = ("CPUAndNeuralEngine", "ALL", "CPUAndGPU", "CPUOnly")
COREML_MODEL_FORMATS = ("MLProgram", "NeuralNetwork")
MIGRAPHX_PRECISIONS = ("FP16", "FP32")
FFMPEG_HWACCEL_MODES = ("none", "auto", "vaapi", "videotoolbox")

OPENVINO_EP = "OpenVINOExecutionProvider"
COREML_EP = "CoreMLExecutionProvider"
CUDA_EP = "CUDAExecutionProvider"
MIGRAPHX_EP = "MIGraphXExecutionProvider"
CPU_EP = "CPUExecutionProvider"


def normalize_accel_provider(value: str) -> str:
    key = str(value or "auto").strip().lower()
    if key not in ACCEL_PROVIDERS:
        raise ValueError(
            f"acceleration.provider must be one of {ACCEL_PROVIDERS} (got {value!r})"
        )
    return key


def normalize_openvino_precision(value: str) -> str:
    key = str(value or "").strip().upper()
    if not key:
        return ""
    if key not in OPENVINO_PRECISIONS:
        raise ValueError(
            f"acceleration.openvino_precision must be one of {OPENVINO_PRECISIONS} (got {value!r})"
        )
    return key


def normalize_ffmpeg_hwaccel(value: str) -> str:
    key = str(value or "auto").strip().lower()
    if key not in FFMPEG_HWACCEL_MODES:
        raise ValueError(
            f"acceleration.ffmpeg_hwaccel must be one of {FFMPEG_HWACCEL_MODES} (got {value!r})"
        )
    return key


def available_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort

        return tuple(ort.get_available_providers() or ())
    except Exception:
        return ()


def _provider_available(provider: str) -> bool:
    return provider in available_providers()


def openvino_available() -> bool:
    return _provider_available(OPENVINO_EP)


def coreml_available() -> bool:
    return sys.platform == "darwin" and _provider_available(COREML_EP)


def migraphx_available() -> bool:
    return _provider_available(MIGRAPHX_EP)


def cuda_available() -> bool:
    return _provider_available(CUDA_EP)


_OPENVINO_PROBE_TIMEOUT_S = 10
_OPENVINO_PROBE_LOCK = threading.Lock()
_OPENVINO_PROBE_SCRIPT = (
    "import json\n"
    "from openvino import Core\n"
    "core = Core()\n"
    "devices = []\n"
    "for device_id in core.available_devices:\n"
    "    try:\n"
    "        name = core.get_property(device_id, 'FULL_DEVICE_NAME')\n"
    "    except Exception:\n"
    "        name = device_id\n"
    "    devices.append([str(device_id), str(name or device_id)])\n"
    "print(json.dumps(devices))\n"
)


@dataclass(frozen=True)
class OpenVinoProbeResult:
    devices: tuple[tuple[str, str], ...] | None
    error: str | None = None
    crashed: bool = False


def _signal_name(sig_num: int) -> str:
    try:
        return signal.Signals(sig_num).name
    except ValueError:
        return f"signal {sig_num}"


def _classify_openvino_probe_failure(returncode: int, stderr: str) -> OpenVinoProbeResult:
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    tail = lines[-1][:200] if lines else ""
    suffix = f": {tail}" if tail else ""
    if returncode < 0 or returncode > 128:
        sig_num = -returncode if returncode < 0 else returncode - 128
        return OpenVinoProbeResult(
            None,
            error=f"OpenVINO device probe crashed ({_signal_name(sig_num)}){suffix}",
            crashed=True,
        )
    if any(tok in (stderr or "") for tok in ("ModuleNotFoundError", "ImportError")):
        return OpenVinoProbeResult(None)
    return OpenVinoProbeResult(
        None,
        error=f"OpenVINO device probe failed (exit {returncode}){suffix}",
        crashed=False,
    )


@lru_cache(maxsize=1)
def _probe_openvino_status_cached() -> OpenVinoProbeResult:
    try:
        spec = importlib.util.find_spec("openvino")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return OpenVinoProbeResult(None)

    # Isolate native OpenVINO device enumeration in a short-lived child process so a
    # driver/library heap corruption (SIGABRT/SIGSEGV) or dual-runtime collision never
    # kills the Keystone daemon, and opt out of OpenVINO's GA4 telemetry in the child.
    try:
        with tempfile.TemporaryDirectory(prefix="keystone-ov-probe-") as tmp_dir:
            telemetry_dir = Path(tmp_dir) / "intel"
            telemetry_dir.mkdir()
            (telemetry_dir / "openvino_telemetry").write_text("0\n", encoding="ascii")
            env = {
                **os.environ,
                "HOME": tmp_dir,
                "XDG_CONFIG_HOME": tmp_dir,
                "DO_NOT_TRACK": "1",
            }
            if not env.get("PYTHONUSERBASE") and (user_base := site.getuserbase()):
                env["PYTHONUSERBASE"] = user_base
            result = subprocess.run(
                [sys.executable, "-c", _OPENVINO_PROBE_SCRIPT],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=_OPENVINO_PROBE_TIMEOUT_S,
                env=env,
                check=False,
            )
    except subprocess.TimeoutExpired:
        msg = f"OpenVINO device probe timed out after {_OPENVINO_PROBE_TIMEOUT_S}s"
        LOG.warning("%s; disabling OpenVINO for this run", msg)
        return OpenVinoProbeResult(None, error=msg, crashed=True)
    except OSError as exc:
        msg = f"OpenVINO device probe could not start: {exc}"
        LOG.warning("%s", msg)
        return OpenVinoProbeResult(None, error=msg, crashed=False)

    if result.returncode != 0:
        outcome = _classify_openvino_probe_failure(result.returncode, result.stderr)
        if outcome.error:
            LOG.warning("%s", outcome.error)
        return outcome

    output_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not output_lines:
        return OpenVinoProbeResult(None, error="OpenVINO device probe returned no output")
    try:
        parsed = json.loads(output_lines[-1])
        if not isinstance(parsed, list):
            raise ValueError("expected a JSON list")
        devices = tuple((str(device_id), str(name or device_id)) for device_id, name in parsed)
    except (ValueError, TypeError) as exc:
        msg = f"OpenVINO device probe returned invalid output: {exc}"
        LOG.warning("%s", msg)
        return OpenVinoProbeResult(None, error=msg)
    return OpenVinoProbeResult(devices)


def probe_openvino_status() -> OpenVinoProbeResult:
    """Return cached OpenVINO device enumeration outcome from an isolated subprocess."""
    with _OPENVINO_PROBE_LOCK:
        return _probe_openvino_status_cached()


def _clear_openvino_probe_cache() -> None:
    with _OPENVINO_PROBE_LOCK:
        _probe_openvino_status_cached.cache_clear()


probe_openvino_status.cache_clear = _clear_openvino_probe_cache  # type: ignore[attr-defined]


def probe_openvino_devices() -> tuple[tuple[str, str], ...] | None:
    """Return detected device IDs and names, or None if enumeration failed."""
    return probe_openvino_status().devices


probe_openvino_devices.cache_clear = _clear_openvino_probe_cache  # type: ignore[attr-defined]


def extract_openvino_device(provider_label: str) -> str | None:
    """Extract the device name from an ``OpenVINOExecutionProvider(<device>)`` label."""
    prefix = f"{OPENVINO_EP}("
    if provider_label.startswith(prefix) and provider_label.endswith(")"):
        dev = provider_label[len(prefix) : -1].strip()
        return dev or None
    return None


def session_provider_label(session: Any, *, openvino_device: str = "") -> str:
    """Return a clean human-readable provider label for an InferenceSession."""
    if isinstance(session, GuardedSession) and session.provider:
        return session.provider
    getter = getattr(session, "get_providers", None)
    providers = list(getter()) if callable(getter) else []
    if OPENVINO_EP in providers:
        return f"{OPENVINO_EP}({openvino_device})" if openvino_device else OPENVINO_EP
    if providers:
        return str(providers[0])
    return CPU_EP


def outputs_are_finite(outputs: list[Any]) -> bool:
    import numpy as np

    return bool(outputs) and all(
        np.isfinite(output).all()
        for output in outputs
        if np.issubdtype(np.asarray(output).dtype, np.inexact)
    )


# ---------------------------------------------------------------------------
# Inference health: every session records the outcome of each run().
# ---------------------------------------------------------------------------

#: Consecutive failed runs after which a model is reported as failing.
FAILING_AFTER = 3
_MAX_ERROR_CHARS = 2000
_DEFAULT_HANG_TIMEOUT = object()
_SESSION_HANG_TIMEOUT = object()

_REGISTRY: dict[str, weakref.WeakSet[GuardedSession]] = {}
_REGISTRY_LOCK = threading.Lock()


#: A CUDA or MIGraphX session that fell back to CPU during inference retries the GPU
#: after this delay. Each failed retry, or a new fallback within the maximum delay of
#: recovering, doubles it up to the maximum.
_GPU_RETRY_INITIAL_S = 300.0
_GPU_RETRY_MAX_S = 3600.0


def _now_ms() -> int:
    return int(time.time() * 1000)


def _monotonic() -> float:
    return time.monotonic()


def _start_background(target: Callable[[], None], name: str) -> None:
    threading.Thread(target=target, name=name, daemon=True).start()


class GuardedSession:
    """An ``InferenceSession`` that records whether each ``run()`` succeeds.

    It also tracks CPU fallback. Other methods are forwarded to the wrapped session.
    """

    def __init__(
        self,
        session: Any,
        *,
        label: str,
        provider: str = "",
        cpu_fallback: Callable[[], Any] | None = None,
        requested_provider: str = "",
        fallback_reason: str | None = None,
        openvino_require_finite: bool = False,
        accelerated_factory: Callable[[], Any] | None = None,
        hang_timeout_s: float | None | object = _DEFAULT_HANG_TIMEOUT,
    ) -> None:
        self._backend = (session, cpu_fallback)
        self._openvino_require_finite = openvino_require_finite
        self._hang_timeout_s = hang_timeout_s
        self._hung_runs: set[_InFlightGpuRun] = set()
        self._cpu_init_lock = threading.Lock()
        # Rebuilds the accelerated session after an inference fallback (CUDA and
        # MIGraphX only). It raises unless the new session activates ``provider``.
        self._gpu_provider = provider
        self._gpu_factory = accelerated_factory
        self._cpu_fallback = cpu_fallback
        self._cpu_session: Any = None
        self._retry_at: float | None = None
        self._retry_delay = _GPU_RETRY_INITIAL_S
        self._retrying = False
        self._recovered_at: float | None = None
        self.label = label
        self.provider = provider
        self.requested_provider = requested_provider or provider
        self.fallback_reason = fallback_reason[:_MAX_ERROR_CHARS] if fallback_reason else None
        self.created_at = _now_ms()
        self.runs = 0
        self.failures = 0
        self.consecutive_failures = 0
        self.last_error: str | None = None
        self.last_error_at: int | None = None
        self.last_success_at: int | None = None
        self._lock = threading.Lock()
        with _REGISTRY_LOCK:
            _REGISTRY.setdefault(label, weakref.WeakSet()).add(self)

    def run(
        self,
        *args: Any,
        check_openvino_outputs: bool = True,
        hang_timeout_s: float | None | object = _SESSION_HANG_TIMEOUT,
        **kwargs: Any,
    ) -> Any:
        if self._gpu_factory is not None:
            self._maybe_return_to_gpu()
        # Snapshot the provider with the backend so a concurrent fallback does
        # not misattribute an in-flight OpenVINO error to CPU.
        with self._lock:
            session, cpu_fallback = self._backend
            provider = self.provider
        timeout = self._hang_timeout_s if hang_timeout_s is _SESSION_HANG_TIMEOUT else hang_timeout_s
        hung = [False]
        try:
            if cpu_fallback is not None and not self._openvino_require_finite:
                try:
                    out = self._run_with_fallback(session, provider, timeout, hung, *args, **kwargs)
                finally:
                    provider = self.provider
            else:
                try:
                    out = self._run_backend(session, provider, timeout, hung, *args, **kwargs)
                finally:
                    # ORT can replace OpenVINO with its own CPU session during run().
                    if provider.startswith(OPENVINO_EP) and _session_dropped_openvino(session):
                        self._record_ort_cpu_switch(session)
                        provider = CPU_EP
                if self._openvino_require_finite and check_openvino_outputs and not outputs_are_finite(out):
                    # A concurrent ORT switch can finish before an older OpenVINO call.
                    # Retry unless this call started on CPU.
                    if cpu_fallback is None:
                        raise ValueError("non-finite inference output on CPU")
                    cpu = self._switch_to_cpu(session, "non-finite inference output")
                    provider = CPU_EP
                    out = cpu.run(*args, **kwargs)
                    if not outputs_are_finite(out):
                        raise ValueError("non-finite inference output on CPU")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
            with self._lock:
                self.runs += 1
                if not hung[0]:
                    self.failures += 1
                    self.consecutive_failures += 1
                self.last_error = error
                self.last_error_at = _now_ms()
            GPU_WATCHDOG.report(self.label, provider, error)
            raise
        with self._lock:
            self.runs += 1
            if not self._hung_runs:
                self.consecutive_failures = 0
            self.last_success_at = _now_ms()
        if provider_uses_gpu(provider):
            GPU_WATCHDOG.report_success()
        return out

    def _run_backend(
        self,
        session: Any,
        provider: str,
        hang_timeout_s: float | None | object,
        hung: list[bool],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        timeout = _GPU_RUN_HANG_TIMEOUT_S if hang_timeout_s is _DEFAULT_HANG_TIMEOUT else hang_timeout_s
        if not provider_uses_gpu(provider) or not isinstance(timeout, (int, float)) or not 0 < timeout < math.inf:
            return session.run(*args, **kwargs)
        watchdog = GPU_WATCHDOG
        run = watchdog._start_run(self, session, provider, timeout)
        try:
            return session.run(*args, **kwargs)
        finally:
            if run is not None:
                watchdog._finish_run(run)
                with self._lock:
                    run.finished = True
                    was_hung = run.hang_recorded
                    self._hung_runs.discard(run)
                if was_hung:
                    hung[0] = True
                    LOG.warning("%s on %s returned after being reported stuck", self.label, provider)

    def _record_hang(self, run: _InFlightGpuRun, error: str) -> bool:
        with self._lock:
            if run.finished:
                return False
            run.hang_recorded = True
            self._hung_runs.add(run)
            self.failures += 1
            self.consecutive_failures += 1
            self.last_error = error
            self.last_error_at = _now_ms()
            return True

    def _run_with_fallback(
        self,
        session: Any,
        provider: str,
        hang_timeout_s: float | None | object,
        hung: list[bool],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        try:
            outputs = self._run_backend(session, provider, hang_timeout_s, hung, *args, **kwargs)
            if not outputs_are_finite(outputs):
                raise ValueError("non-finite inference output")
            return outputs
        except Exception as exc:
            return self._switch_to_cpu(session, str(exc)).run(*args, **kwargs)

    def _switch_to_cpu(self, failed_session: Any, reason: str) -> Any:
        with self._cpu_init_lock:
            with self._lock:
                session, cpu_fallback = self._backend
                if session is not failed_session or cpu_fallback is None:
                    return self._cpu_session if self._cpu_session is not None else session
                provider = self.provider
                cpu_session = self._cpu_session
            LOG.warning("%s failed on %s: %s; switching to CPU", self.label, provider, reason)
            if cpu_session is None:
                cpu_session = cpu_fallback()
            with self._lock:
                self._cpu_session = cpu_session
                session, cpu_fallback = self._backend
                if session is failed_session and cpu_fallback is not None:
                    self._backend = (cpu_session, None)
                    self.provider = CPU_EP
                    self.fallback_reason = f"Inference failed: {reason}"[:_MAX_ERROR_CHARS]
                    if self._gpu_factory is not None:
                        now = _monotonic()
                        recovered = self._recovered_at
                        if recovered is not None and now - recovered < _GPU_RETRY_MAX_S:
                            self._retry_delay = min(self._retry_delay * 2, _GPU_RETRY_MAX_S)
                        else:
                            self._retry_delay = _GPU_RETRY_INITIAL_S
                        self._retry_at = now + self._retry_delay
                        LOG.info("%s retries %s in %d s", self.label, self._gpu_provider,
                                 self._retry_delay)
                return self._cpu_session

    def _maybe_return_to_gpu(self) -> None:
        """Past the cooldown, rebuild the accelerated session in the background.

        Runs keep using CPU until the new session is ready.
        """
        with self._lock:
            if (
                self._retry_at is None
                or self._retrying
                or _monotonic() < self._retry_at
                or GPU_WATCHDOG.suspended
            ):
                return
            self._retrying = True
        try:
            _start_background(self._return_to_gpu, f"gpu-retry {self.label}")
        except Exception as exc:
            self._finish_gpu_retry(None, exc)

    def _return_to_gpu(self) -> None:
        session = error = None
        try:
            session = self._gpu_factory()
        except Exception as exc:
            error = exc
        finally:
            self._finish_gpu_retry(session, error)

    def _finish_gpu_retry(self, session: Any, error: BaseException | None) -> None:
        with self._lock:
            self._retrying = False
            now = _monotonic()
            if session is None:
                self._retry_delay = delay = min(self._retry_delay * 2, _GPU_RETRY_MAX_S)
                self._retry_at = now + delay
            else:
                self._backend = (session, self._cpu_fallback)
                self.provider = self._gpu_provider
                self.fallback_reason = None
                self._retry_at = None
                self._recovered_at = now
        if session is None:
            LOG.warning("%s is still on CPU, %s did not start (%s); retrying in %d s",
                        self.label, self._gpu_provider, error, delay)
        else:
            LOG.info("%s is back on %s", self.label, self._gpu_provider)

    def _record_ort_cpu_switch(self, session: Any) -> None:
        with self._lock:
            if self.wrapped is session:
                self._backend = (session, None)
                self.provider = CPU_EP
                self.fallback_reason = (
                    self.fallback_reason or "ONNX Runtime switched to CPU during inference."
                )

    @property
    def gpu_retry_provider(self) -> str | None:
        """The provider this session returns to after an inference fallback, if any."""
        return self._gpu_provider if self._gpu_factory is not None else None

    @property
    def fell_back(self) -> bool:
        return self.fallback_reason is not None

    def record_cpu_fallback(self, requested_provider: str, reason: str) -> None:
        """Record the reason a caller loaded this CPU session."""
        with self._lock:
            self.requested_provider = requested_provider
            self.fallback_reason = reason[:_MAX_ERROR_CHARS]

    @property
    def failing(self) -> bool:
        return bool(self._hung_runs) or self.consecutive_failures >= FAILING_AFTER

    @property
    def wrapped(self) -> Any:
        return self._backend[0]

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes not found on the wrapper: delegate to the session.
        return getattr(self.wrapped, name)


def guard_session(
    session: Any, *, label: str, provider: str = "", hang_timeout_s: float | None | object = _DEFAULT_HANG_TIMEOUT,
) -> GuardedSession:
    """Wrap ``session`` (idempotent) so its runs count toward ``inference_health()``."""
    if isinstance(session, GuardedSession):
        return session
    return GuardedSession(session, label=label, provider=provider, hang_timeout_s=hang_timeout_s)


def inference_health() -> dict[str, dict[str, Any]]:
    """Per-model run health, keyed by session label (e.g. ``face:scrfd_2.5g``).

    Sessions sharing a label (a model reloaded, or a helper copy) are combined:
    the label is failing if any live session is, and reports its newest error.
    """
    with _REGISTRY_LOCK:
        groups = {label: list(sessions) for label, sessions in _REGISTRY.items()}
    report: dict[str, dict[str, Any]] = {}
    for label, sessions in sorted(groups.items()):
        if not sessions:
            continue
        newest_error = max(sessions, key=lambda s: s.last_error_at or 0)
        newest = max(sessions, key=lambda s: s.created_at)
        fallback = max((s for s in sessions if s.fell_back), key=lambda s: s.created_at, default=newest)
        report[label] = {
            "provider": newest.provider,
            "requestedProvider": fallback.requested_provider,
            "fellBack": fallback.fell_back,
            "fallbackReason": fallback.fallback_reason,
            "runs": sum(s.runs for s in sessions),
            "failures": sum(s.failures for s in sessions),
            "consecutiveFailures": max(s.consecutive_failures for s in sessions),
            "failing": any(s.failing for s in sessions),
            "lastError": newest_error.last_error,
            "lastErrorAt": newest_error.last_error_at,
            "lastSuccessAt": max((s.last_success_at or 0) for s in sessions) or None,
        }
    return report


# ---------------------------------------------------------------------------
# GPU device loss: detect it, restart for a fresh GPU context, fall back to CPU
# if it keeps happening.
# ---------------------------------------------------------------------------

#: Process exit code meaning "the GPU context was lost; restart me" (EX_TEMPFAIL).
GPU_LOSS_EXIT_CODE = 75
#: Device-lost errors from GPU sessions within ``_LOSS_WINDOW_S`` that confirm the loss.
_LOSS_THRESHOLD = 3
_LOSS_WINDOW_S = 120.0
_GPU_RUN_HANG_TIMEOUT_S = 120.0
_STATE_FILE = "gpu-device-loss.json"

# What OpenVINO's GPU plugin reports once the kernel has reset the engine and banned the
# process's OpenCL context (seen on Intel xe after "Engine memory CAT error"), plus the
# Level Zero / generic device-lost spellings.
_DEVICE_LOST_RE = re.compile(
    r"CL_OUT_OF_RESOURCES|CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST|CL_DEVICE_NOT_AVAILABLE"
    r"|CL_INVALID_COMMAND_QUEUE|ZE_RESULT_ERROR_DEVICE_LOST|DEVICE_LOST",
    re.IGNORECASE,
)


def forces_cpu(acceleration: Any, label: str) -> bool:
    """True when ``label`` must run on CPU: CPU mode, the cpu provider, or listed in cpu_models."""
    if acceleration is None:
        return False
    return (
        not getattr(acceleration, "enabled", True)
        or normalize_accel_provider(getattr(acceleration, "provider", "auto")) == "cpu"
        or label in getattr(acceleration, "cpu_models", ())
    )


def is_device_lost_error(message: str) -> bool:
    """True for errors that mean the GPU context is gone (not a bad input or shape)."""
    return bool(_DEVICE_LOST_RE.search(message or ""))


def provider_uses_gpu(provider: str) -> bool:
    """True when a session label runs on an OpenVINO GPU (or a device list including it)."""
    device = extract_openvino_device(provider or "")
    return bool(device) and openvino_targets_gpu(device)


def exit_for_restart(code: int = GPU_LOSS_EXIT_CODE) -> None:
    """Flush logs and leave immediately so the supervisor starts a fresh process.

    A graceful shutdown can hang on teardown of the dead GPU context (systemd had to
    SIGKILL Keystone after its 90 s stop timeout on 2026-12-02), so skip it.
    """
    for handler in logging.getLogger().handlers:
        try:
            handler.flush()
        except Exception:
            pass
    sys.stderr.flush()
    os._exit(code)


@dataclass(eq=False)
class _InFlightGpuRun:
    session: GuardedSession
    backend: Any
    provider: str
    deadline: float
    timeout_s: float
    reported: bool = False
    finished: bool = False
    hang_recorded: bool = False


class GpuWatchdog:
    """Turns a lost GPU context into a supervised restart, with a restart-loop guard.

    After the kernel resets the GPU engine it bans the faulting OpenCL context. All
    OpenVINO GPU sessions in the process share that context and every later run fails,
    and recreating sessions in-process reuses it, so only a new process recovers.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._in_flight_cond = threading.Condition(self._lock)
        self._in_flight: dict[int, _InFlightGpuRun] = {}
        self._next_wake: float | None = None
        self._monitor_thread: threading.Thread | None = None
        self.reset()

    def reset(self) -> None:
        with self._in_flight_cond:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._generation = object()
        self._in_flight.clear()
        self._next_wake = None
        self._in_flight_cond.notify()
        self.enabled = False
        self.state_path: Path | None = None
        self.max_restarts = 3
        self.window_minutes = 30
        self.suspended = False
        self.restart_history: list[int] = []
        self._losses: deque[float] = deque()
        self.loss_detected_at: int | None = None
        self.loss_label: str | None = None
        self.loss_error: str | None = None
        self.triggered = False
        self.stopping = False
        self.suspended_after = 0
        self.handler: Callable[[int], None] | None = None

    def configure(
        self,
        state_dir: str | Path,
        *,
        enabled: bool = True,
        max_restarts: int = 3,
        window_minutes: int = 30,
    ) -> None:
        """Load restart history; suspend the GPU if it was lost too often recently."""
        with self._lock:
            handler = self.handler
            self._reset_locked()
            self.handler = handler
            self.enabled = bool(enabled)
            self.max_restarts = max(1, int(max_restarts))
            self.window_minutes = max(1, int(window_minutes))
            self.state_path = Path(state_dir) / _STATE_FILE
            self.restart_history = self._read_history()
            recent = self._recent(self.restart_history)
            self.suspended = self.enabled and len(recent) >= self.max_restarts
            self.suspended_after = len(recent) if self.suspended else 0
        if self.suspended:
            LOG.error(
                "GPU suspended: Keystone restarted %d times in %d min after losing the GPU, "
                "so all models run on the CPU this time. Restart Keystone to try the GPU again.",
                len(recent),
                self.window_minutes,
            )

    def clear_history(self) -> None:
        """Forget past GPU-loss restarts (an operator stopped Keystone on purpose).

        Automatic recovery exits via ``os._exit`` and never reaches this, so only a
        deliberate stop or restart (SIGTERM/SIGINT) re-enables the GPU on the next start.
        """
        with self._lock:
            # Also disarm: an in-flight inference failing during teardown must not
            # exit with the restart code and re-record the history just cleared.
            self.stopping = True
            self._in_flight.clear()
            self._next_wake = None
            self._in_flight_cond.notify()
            self.restart_history = []
            if self.state_path is not None:
                try:
                    self.state_path.unlink(missing_ok=True)
                except OSError as exc:
                    LOG.warning("Could not clear GPU restart history %s: %s", self.state_path, exc)

    def _start_run(
        self, session: GuardedSession, backend: Any, provider: str, timeout_s: float,
    ) -> _InFlightGpuRun | None:
        run = _InFlightGpuRun(session, backend, provider, _monotonic() + timeout_s, timeout_s)
        with self._in_flight_cond:
            if self.stopping:
                return None
            if self._monitor_thread is None:
                monitor = threading.Thread(
                    target=self._monitor_runs, name="keystone-gpu-watchdog", daemon=True,
                )
                monitor.start()
                self._monitor_thread = monitor
            self._in_flight[id(run)] = run
            if self._next_wake is None or run.deadline < self._next_wake:
                self._in_flight_cond.notify()
        return run

    def _finish_run(self, run: _InFlightGpuRun) -> None:
        with self._in_flight_cond:
            self._in_flight.pop(id(run), None)

    def _monitor_runs(self) -> None:
        while True:
            run: _InFlightGpuRun | None = None
            with self._in_flight_cond:
                run = min(
                    (entry for entry in self._in_flight.values() if not entry.reported),
                    key=attrgetter("deadline"), default=None,
                )
                if run is None:
                    self._next_wake = None
                    self._in_flight_cond.wait()
                    continue
                remaining = run.deadline - _monotonic()
                if remaining > 0:
                    self._next_wake = run.deadline
                    run = None  # Don't pin the session while sleeping.
                    self._in_flight_cond.wait(min(remaining, threading.TIMEOUT_MAX))
                    self._next_wake = None
                    continue
                self._next_wake = None
                run.reported = True
                generation = self._generation
            try:
                dropped_openvino = run.provider.startswith(OPENVINO_EP) and _session_dropped_openvino(run.backend)
            except Exception:
                dropped_openvino = False
            if dropped_openvino:
                continue
            with self._lock:
                if self.stopping or generation is not self._generation:
                    continue
            error = f"Inference on {run.provider} did not return after {run.timeout_s:g} s (GPU driver hang)"
            if not run.session._record_hang(run, error):
                continue
            LOG.error("%s: %s", run.session.label, error)
            self.report_hang(run.session.label, run.provider, error, generation=generation)

    def _read_history(self) -> list[int]:
        if self.state_path is None:
            return []
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return [int(t) for t in data.get("restarts", []) if isinstance(t, (int, float))]
        except (OSError, ValueError, TypeError, AttributeError):
            return []

    def _recent(self, restarts: list[int]) -> list[int]:
        cutoff = _now_ms() - self.window_minutes * 60_000
        return sorted(t for t in restarts if t >= cutoff)

    def _record_restart(self) -> None:
        if self.state_path is None:
            return
        history = sorted([*self._read_history(), _now_ms()])[-max(20, self.max_restarts) :]
        self.restart_history = history
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"restarts": history}), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError as exc:
            LOG.warning("Could not record GPU restart in %s: %s", self.state_path, exc)

    def report_success(self) -> None:
        """A GPU run succeeded, so the context is alive: earlier errors were not a loss."""
        with self._lock:
            self._losses.clear()

    def report(self, label: str, provider: str, error: str) -> None:
        """Called by GuardedSession on every failed run."""
        if self.stopping or not provider_uses_gpu(provider) or not is_device_lost_error(error):
            return
        now = time.monotonic()
        with self._lock:
            self._losses.append(now)
            while self._losses and now - self._losses[0] > _LOSS_WINDOW_S:
                self._losses.popleft()
            if len(self._losses) < _LOSS_THRESHOLD:
                return
        self._trigger(
            label,
            error,
            f"GPU context lost: {_LOSS_THRESHOLD} device-lost errors in {_LOSS_WINDOW_S:.0f} s "
            f"(latest from {label}: {error.splitlines()[0][:300] if error else ''}). "
            "Every GPU model in this process will keep failing until it restarts.",
        )

    def report_hang(self, label: str, provider: str, error: str, *, generation: object | None = None) -> None:
        """A GPU run never returned (stuck in the driver): only a new process frees its thread."""
        if self.stopping or not provider_uses_gpu(provider):
            return
        self._trigger(label, error, f"GPU run stuck in {label}: {error[:300]}", generation=generation)

    def _trigger(self, label: str, error: str, headline: str, *, generation: object | None = None) -> None:
        with self._lock:
            if self.triggered or self.stopping or (generation is not None and generation is not self._generation):
                return
            self.triggered = True
            self.loss_detected_at = _now_ms()
            self.loss_label = label
            self.loss_error = error[:_MAX_ERROR_CHARS]
            enabled = self.enabled
            handler = self.handler if enabled else None
            if enabled:
                self._record_restart()
        LOG.critical("%s", headline)
        if not enabled:
            LOG.critical("acceleration.restart_on_gpu_loss is off; staying up with the GPU unusable.")
            return
        if handler is None:
            LOG.critical("No restart handler installed (not running as the daemon); not exiting.")
            return
        LOG.critical(
            "Exiting with code %d so the supervisor (systemd Restart=on-failure, Docker "
            "restart policy) starts Keystone with a new GPU context.",
            GPU_LOSS_EXIT_CODE,
        )
        handler(GPU_LOSS_EXIT_CODE)

    def status(self) -> dict[str, Any]:
        return {
            "restartOnLoss": self.enabled,
            "suspended": self.suspended,
            "suspendedAfterRestarts": self.suspended_after,
            # Recomputed on every read so restarts age out of the window while running.
            "recentRestarts": len(self._recent(self.restart_history)),
            "maxRestarts": self.max_restarts,
            "windowMinutes": self.window_minutes,
            "lossDetectedAt": self.loss_detected_at,
            "lossModel": self.loss_label,
            "lossError": self.loss_error,
        }


GPU_WATCHDOG = GpuWatchdog()


def _make_session_options(ort: Any, threads: int, *, allow_spinning: bool = True) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    if not allow_spinning:
        # Idle intra-op threads sleep instead of busy-waiting, leaving a small CPU quota to real work.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opt_level = getattr(ort, "GraphOptimizationLevel", None)
    if opt_level is not None and hasattr(opt_level, "ORT_ENABLE_ALL"):
        opts.graph_optimization_level = opt_level.ORT_ENABLE_ALL
    return opts


# OpenVINO GPU hint that sets CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL on OpenCL USM
# allocations. That flag causes Intel compute-runtime (NEO) to bypass its 16 MiB
# device USM pool (UsmMemAllocPool::flagsAreAllowed rejects it), avoiding xe CCS
# page-fault / CAT-error engine resets where pooled tensors are packed flush
# against an unmapped pool upper bound (intel/compute-runtime#1017, #1064).
_OPENVINO_GPU_LARGE_ALLOCATIONS_CONFIG = json.dumps(
    {"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}
)


def openvino_targets_gpu(device: str) -> bool:
    """Return True if an OpenVINO device spec can schedule work on a GPU."""
    for token in re.split(r"[:,]", device or ""):
        base = token.strip().upper().split(".", 1)[0].split("_", 1)[0]
        if base == "GPU":
            return True
    return False


def _resolve_openvino_device(device: str) -> tuple[str | None, str | None]:
    """Resolve missing OpenVINO targets before ORT silently selects the CPU."""
    probe = probe_openvino_status()
    if probe.crashed:
        return None, f"{probe.error}. Avoiding OpenVINO in-process."
    if device.upper() in {"CPU", "AUTO:CPU"}:
        return "CPU", None
    mode, sep, targets = device.upper().partition(":")
    if mode == "AUTO" and not sep:
        targets = "GPU,NPU"
    elif not sep:
        targets = mode
    # AUTO never gets CPU: with CPU listed, OpenVINO also compiles on its CPU plugin (to start
    # before the GPU is ready, or after a failed GPU compile), which needs about 5 GB instead of
    # 0.6 GB for int8 CLIP ViT-L/14 (#235). ONNX Runtime's CPU provider is the fallback, and
    # openvino_device: CPU still requests the CPU plugin explicitly.
    accelerators = [target.strip() for target in targets.split(",") if target.strip() != "CPU"]
    devices = probe.devices
    if devices is None:
        return (f"AUTO:{','.join(accelerators)}" if mode == "AUTO" else device), None
    available = {device_id.upper() for device_id, _ in devices}
    available |= {device_id.split(".", 1)[0] for device_id in available}
    matched = [target for target in accelerators if target.split("_", 1)[0] in available]
    if matched:
        if mode != "AUTO":
            return device, None
        if len(matched) == 1:
            # A bare GPU means GPU.0, so keep AUTO when it matches several devices: AUTO
            # prefers a discrete GPU over the integrated one.
            family = matched[0].split("_", 1)[0]
            count = sum(device_id.upper().split(".", 1)[0] == family for device_id, _ in devices)
            if count < 2:
                return matched[0], None
        return f"AUTO:{','.join(matched)}", None
    visible = ", ".join(device_id for device_id, _ in devices) or "no devices"
    return None, f"OpenVINO found {visible} and no accelerator matching {device}."


def _is_load_config_rejection(exc: Exception) -> bool:
    """Return True when an older OpenVINO/ORT rejected our injected ``load_config``."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "gpu_enable_large_allocations",
            "load_config",
            "supported properties",
            "unsupported property",
            "unknown option",
        )
    )


def _session_dropped_openvino(session: Any) -> bool:
    """Return True when ORT silently dropped OpenVINOExecutionProvider on init."""
    getter = getattr(session, "get_providers", None)
    if not callable(getter):
        return False
    return OPENVINO_EP not in list(getter() or ())


def build_openvino_provider_options(
    *,
    device: str,
    cache_dir: str = "",
    precision: str = "",
    threads: int = 2,
    gpu_large_allocations: bool = True,
) -> dict[str, str]:
    """Build string-valued ONNX Runtime OpenVINOExecutionProvider options."""
    dev = (device or "AUTO:GPU,CPU").strip() or "AUTO:GPU,CPU"
    opts: dict[str, str] = {
        "device_type": dev,
        "num_of_threads": str(max(1, int(threads))),
    }
    if cache_dir:
        try:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            opts["cache_dir"] = str(cache_dir)
        except OSError as exc:
            LOG.warning("Could not create OpenVINO cache directory %s: %s", cache_dir, exc)
    prec = (precision or "").strip().upper()
    if prec and dev.upper() != "CPU":
        opts["precision"] = prec
    if gpu_large_allocations and openvino_targets_gpu(dev):
        opts["load_config"] = _OPENVINO_GPU_LARGE_ALLOCATIONS_CONFIG
    return opts


def _coreml_options(path: Path, acceleration: AccelerationConfig, ort_version: str) -> dict[str, str]:
    options = {
        "MLComputeUnits": acceleration.coreml_compute_units,
        "ModelFormat": acceleration.coreml_model_format,
    }
    if acceleration.coreml_cache_dir:
        try:
            # ORT can fall back to hashing only the model filename. Isolate models
            # and invalidate their compiled artifacts when weights or options change.
            stat = path.stat()
            key = hashlib.sha256(
                repr((path.resolve(), stat.st_size, stat.st_mtime_ns, ort_version, options)).encode()
            ).hexdigest()
            cache = Path(acceleration.coreml_cache_dir) / key
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            options["ModelCacheDirectory"] = str(cache)
        except OSError as exc:
            LOG.warning("Could not prepare CoreML cache for %s: %s", path.name, exc)
    return options


class _SerializedSession:
    """Runs one session's inferences one at a time and forwards everything else.

    Overlapping runs on one MIGraphX session return wrong results (separate sessions
    are fine).
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self._lock = threading.Lock()

    def run(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._session.run(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def _migraphx_options(acceleration: AccelerationConfig) -> dict[str, str]:
    fp16 = acceleration.migraphx_precision == "FP16"
    options = {"migraphx_fp16_enable": "1" if fp16 else "0"}
    if acceleration.migraphx_cache_dir:
        # Compiled programs are keyed by graph, GPU arch and input shapes, but not by
        # precision, so each precision needs its own directory.
        cache = Path(acceleration.migraphx_cache_dir) / acceleration.migraphx_precision.lower()
        try:
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            options["migraphx_model_cache_dir"] = str(cache)
        except OSError as exc:
            LOG.warning("Could not prepare MIGraphX cache %s: %s", cache, exc)
    return options


_OV_TO_ORT_TYPES = {
    "f32": "tensor(float)", "f16": "tensor(float16)", "f64": "tensor(double)", "bf16": "tensor(bfloat16)",
    "i64": "tensor(int64)", "i32": "tensor(int32)", "i16": "tensor(int16)", "i8": "tensor(int8)",
    "u64": "tensor(uint64)", "u32": "tensor(uint32)", "u16": "tensor(uint16)", "u8": "tensor(uint8)",
    "boolean": "tensor(bool)",
}


@dataclass(frozen=True)
class _OpenVinoNodeArg:
    """The ``onnxruntime.NodeArg`` fields Keystone reads: name, shape (None for a dynamic dim) and type."""

    name: str
    shape: list[int | None]
    type: str


class _OpenVinoGpuSession:
    """An ONNX model compiled for a GPU by the ``openvino`` package, behind the ``InferenceSession`` API.

    onnxruntime-openvino ships its own OpenVINO build with its own GPU plugin. When the
    OpenVINO caption model (openvino_genai, from the ``openvino`` package) runs in the same
    process, two GPU plugins drive the same Intel GPU, and the caption model can segfault
    when an ONNX Runtime session runs at the same time. Compiling the ONNX models with the
    ``openvino`` package leaves one GPU plugin in the process, and the models still run in
    parallel. Callers run sessions from several threads, so each thread gets its own infer request.
    """

    def __init__(self, path: str, device: str, *, cache_dir: str, precision: str, large_allocations: bool) -> None:
        import openvino as ov

        config: dict[str, str] = {}
        if cache_dir:
            config["CACHE_DIR"] = cache_dir
        if precision == "ACCURACY":
            config["EXECUTION_MODE_HINT"] = "ACCURACY"
        elif precision:
            config["INFERENCE_PRECISION_HINT"] = {"FP16": "f16", "FP32": "f32"}[precision]
        if large_allocations:
            config["GPU_ENABLE_LARGE_ALLOCATIONS"] = "YES"
        self._compiled = ov.Core().compile_model(path, device, config)
        self._inputs = [self._node_arg(port) for port in self._compiled.inputs]
        self._outputs = [self._node_arg(port) for port in self._compiled.outputs]
        self._output_index = {
            name: index for index, port in enumerate(self._compiled.outputs) for name in port.get_names()
        }
        self._local = threading.local()

    @staticmethod
    def _node_arg(port: Any) -> _OpenVinoNodeArg:
        shape = [dim.get_length() if dim.is_static else None for dim in port.get_partial_shape()]
        element = port.get_element_type().get_type_name()
        return _OpenVinoNodeArg(port.get_any_name(), shape, _OV_TO_ORT_TYPES.get(element, f"tensor({element})"))

    def get_inputs(self) -> list[_OpenVinoNodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[_OpenVinoNodeArg]:
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        return [OPENVINO_EP]

    def run(self, output_names: list[str] | None, input_feed: dict[str, Any], run_options: Any = None) -> list[Any]:
        import numpy as np

        request = getattr(self._local, "request", None)
        if request is None:
            request = self._local.request = self._compiled.create_infer_request()
        result = request.infer(input_feed)
        ports = self._compiled.outputs
        if output_names is not None:
            ports = [ports[self._output_index[name]] for name in output_names]
        # The infer request reuses its output buffers on the next call.
        return [np.array(result[port], copy=True) for port in ports]


def _onnx_gpu_through_openvino_package(acceleration: AccelerationConfig | None, device: str) -> bool:
    """Whether ONNX models for this OpenVINO GPU device are compiled by the ``openvino`` package.

    ``Config.validate`` resolves ``openvino_onnx_backend: auto`` to ``openvino`` when the
    OpenVINO caption model runs in the process; an unresolved ``auto`` keeps ONNX Runtime.
    """
    backend = getattr(acceleration, "openvino_onnx_backend", "auto")
    return backend == "openvino" and openvino_targets_gpu(device)


def _cached_session(
    ort: Any, path: Path, threads: int, cache_dir: Path | None, *, allow_spinning: bool = True,
    **providers: Any,
) -> Any:
    """Keep optimized graphs specific to the source model, runtime, CPU and execution provider."""
    def load(source: Path, output: Path | None = None) -> Any:
        opts = _make_session_options(ort, threads, allow_spinning=allow_spinning)
        if output:
            opts.optimized_model_filepath = str(output)
        return ort.InferenceSession(str(source), opts, **providers)

    if cache_dir is None:
        return load(path)
    try:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, platform.machine(), _cpu_isa(), providers)
        suffix = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        graph = cache_dir / f"{path.stem}-{ort.__version__}-{suffix}.onnx"
        if graph.is_file():
            try:
                session = load(graph)
                # Only CPU graphs carry host-specific layouts. A GPU probe could trip the device watchdog.
                if providers.get("providers") == [CPU_EP]:
                    _probe_run(session)
                return session
            except Exception:
                session = None  # Release the failed model before loading its replacement.
                LOG.warning("Rebuilding unusable optimized model %s", graph.name)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            output = Path(tmp) / graph.name
            session = load(path, output)
            try:
                output.replace(graph)
            except OSError:
                LOG.debug("Could not publish optimized model %s", graph.name)
            return session
    except Exception:
        # Some execution providers cannot serialize their optimized graph.
        LOG.debug("Optimized model cache unavailable for %s", path.name, exc_info=True)
    return load(path)


def create_onnx_session(
    model_path: str | Path,
    *,
    threads: int = 2,
    acceleration: AccelerationConfig | None = None,
    allow_openvino: bool = True,
    allow_coreml: bool = False,
    allow_cuda: bool = False,
    allow_migraphx: bool = False,
    openvino_require_finite: bool = False,
    label: str = "",
    verify: Callable[[], None] | None = None,
    graph_cache_dir: Path | None = None,
    allow_spinning: bool = True,
    npu_graph: NpuGraph | None = None,
) -> tuple[GuardedSession, str]:
    """Return a guarded ONNX session and its initial provider label.

    Models that require finite OpenVINO outputs can opt in to a lazy CPU retry.
    ORT still handles provider errors and its own provider switches.
    ``verify`` runs before the model file is reopened to rebuild a CUDA or MIGraphX
    session after a fallback; it raises to keep the session on CPU.
    ``allow_spinning=False`` stops idle intra-op threads from busy-waiting.
    ``npu_graph`` lets ``acceleration.npu_models`` replace this model with a compiled artifact.
    """
    import onnxruntime as ort

    path_str = str(model_path)
    tag = label or Path(model_path).name
    n_threads = max(1, int(threads))

    provider_mode = normalize_accel_provider(
        getattr(acceleration, "provider", "auto") if acceleration is not None else "auto"
    )
    if forces_cpu(acceleration, tag):
        provider_mode = "cpu"
    device = (getattr(acceleration, "openvino_device", "") or "").strip() or "AUTO:GPU,CPU"
    cache_dir = (
        str(getattr(acceleration, "openvino_cache_dir", "") or "").strip()
        if acceleration is not None
        else ""
    )
    precision = (
        normalize_openvino_precision(getattr(acceleration, "openvino_precision", "FP16"))
        if acceleration is not None
        else "FP16"
    )
    gpu_large_allocations = (
        bool(getattr(acceleration, "openvino_gpu_large_allocations", True))
        if acceleration is not None
        else True
    )

    available = list(ort.get_available_providers() or ())
    requested_provider = CPU_EP
    fallback_reason = None

    def create_cpu() -> Any:
        return _cached_session(
            ort, Path(model_path), n_threads, graph_cache_dir, allow_spinning=allow_spinning, providers=[CPU_EP]
        )

    def try_accelerated(
        ep: str, options: Callable[[], dict[str, str]], *, usable: bool = True
    ) -> tuple[GuardedSession, str] | None:
        nonlocal requested_provider, fallback_reason
        requested_provider = ep
        if not usable or ep not in available:
            fallback_reason = f"{ep} is unavailable."
        elif GPU_WATCHDOG.suspended and ep != COREML_EP:
            fallback_reason = "The GPU watchdog suspended acceleration after repeated device losses."
        else:

            def create(*, retry: bool = False) -> tuple[Any, str]:
                session = _cached_session(
                    ort, Path(model_path), n_threads, graph_cache_dir, allow_spinning=allow_spinning,
                    providers=[ep, CPU_EP],
                    provider_options=[options(), {}],
                )
                active = session_provider_label(session)
                if active == ep:
                    session.disable_fallback()
                    if ep == MIGRAPHX_EP:
                        session = _SerializedSession(session)
                elif retry:
                    raise RuntimeError(f"ONNX Runtime did not activate {ep}")
                return session, active

            try:
                session, active = create()
                if active == ep:
                    # A GPU shared with other processes can run out of memory for a
                    # while, so CUDA and MIGraphX try the GPU again after a fallback.
                    def rebuild() -> Any:
                        if verify is not None:
                            verify()
                        return create(retry=True)[0]

                    return GuardedSession(
                        session, label=tag, provider=active, cpu_fallback=create_cpu,
                        accelerated_factory=rebuild if ep in {CUDA_EP, MIGRAPHX_EP} else None,
                    ), active
                fallback_reason = f"ONNX Runtime did not activate {ep}." if active == CPU_EP else None
                LOG.warning("%s session for %s initialized on %s", ep, tag, active)
                return GuardedSession(
                    session, label=tag, provider=active, requested_provider=ep,
                    fallback_reason=fallback_reason,
                ), active
            except Exception as exc:
                fallback_reason = f"Session initialization failed: {exc}"
        LOG.warning("%s for %s: %s Using CPU.", ep, tag, fallback_reason)
        return None

    npu_model = getattr(acceleration, "npu_models", {}).get(tag) if acceleration is not None else None
    if npu_model and npu_graph is not None and not forces_cpu(acceleration, tag):
        def create_npu() -> Any:
            return NpuSession(npu_model, npu_graph, token=acceleration.npu_token)

        requested_provider = npu_provider(npu_model)
        try:
            return GuardedSession(
                create_npu(), label=tag, provider=requested_provider, cpu_fallback=create_cpu,
                accelerated_factory=lambda: create_npu().warm_up(),
            ), requested_provider
        except Exception as exc:
            fallback_reason = f"Session initialization failed: {exc}"
            LOG.warning("%s for %s: %s", requested_provider, tag, fallback_reason)

    if allow_cuda and provider_mode == "cuda":
        result = try_accelerated(CUDA_EP, lambda: {
            # Limit arena growth and cuDNN workspace across concurrent model sessions.
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        })
        if result:
            return result

    if allow_migraphx and provider_mode == "migraphx":
        result = try_accelerated(MIGRAPHX_EP, lambda: _migraphx_options(acceleration))
        if result:
            return result

    want_coreml = allow_coreml and acceleration is not None and (
        provider_mode == "coreml"
        or (provider_mode == "auto" and sys.platform == "darwin" and platform.machine() == "arm64")
    )
    if want_coreml and (provider_mode == "coreml" or COREML_EP in available):
        result = try_accelerated(
            COREML_EP, lambda: _coreml_options(Path(model_path), acceleration, ort.__version__),
            usable=sys.platform == "darwin",
        )
        if result:
            return result

    want_ov = allow_openvino and provider_mode in {"auto", "openvino"}
    resolved_device = None
    if want_ov and (OPENVINO_EP in available or provider_mode == "openvino"):
        requested_provider = f"{OPENVINO_EP}({device})"
        if GPU_WATCHDOG.suspended:
            fallback_reason = "The GPU watchdog suspended acceleration after repeated device losses."
        elif OPENVINO_EP not in available:
            fallback_reason = f"{OPENVINO_EP} is unavailable."
        else:
            resolved_device, fallback_reason = _resolve_openvino_device(device)
        if fallback_reason:
            LOG.warning("%s for %s: %s Using CPU.", OPENVINO_EP, tag, fallback_reason)

    if resolved_device is not None and _onnx_gpu_through_openvino_package(acceleration, resolved_device):
        LOG.info("Compiling %s with the openvino package on %s", tag, resolved_device)
        # No fallback to ONNX Runtime's OpenVINO provider: it would bring back the second GPU plugin.
        for large_allocations in dict.fromkeys((gpu_large_allocations, False)):
            try:
                session = _OpenVinoGpuSession(
                    path_str, resolved_device, cache_dir=cache_dir, precision=precision,
                    large_allocations=large_allocations,
                )
            except Exception as exc:
                if large_allocations and _is_load_config_rejection(exc):
                    LOG.warning(
                        "OpenVINO rejected GPU_ENABLE_LARGE_ALLOCATIONS for %s (device=%s): %s; retrying without it",
                        tag, resolved_device, exc,
                    )
                    continue
                fallback_reason = f"The openvino package could not compile the model: {exc}"
                break
            active = f"{OPENVINO_EP}({resolved_device})"
            return GuardedSession(
                session, label=tag, provider=active, requested_provider=requested_provider,
                fallback_reason=fallback_reason, cpu_fallback=create_cpu if openvino_require_finite else None,
                openvino_require_finite=openvino_require_finite,
            ), active
        LOG.warning("%s for %s (device=%s): %s Using CPU.", OPENVINO_EP, tag, resolved_device, fallback_reason)
        return GuardedSession(
            create_cpu(), label=tag, provider=CPU_EP, requested_provider=requested_provider,
            fallback_reason=fallback_reason,
        ), CPU_EP

    if resolved_device is not None:
        # Before the compile, so a host that runs out of memory still logs the backend.
        LOG.info("Compiling %s with OpenVINO on %s", tag, resolved_device)
        ov_opts = build_openvino_provider_options(
            device=resolved_device,
            cache_dir=cache_dir,
            precision=precision,
            threads=n_threads,
            gpu_large_allocations=gpu_large_allocations,
        )
        attempts = [ov_opts]
        if "load_config" in ov_opts:
            attempts.append({key: value for key, value in ov_opts.items() if key != "load_config"})
        for options in attempts:
            with_load_config = "load_config" in options
            try:
                sess = _cached_session(
                    ort, Path(model_path), n_threads, graph_cache_dir, allow_spinning=allow_spinning,
                    providers=[OPENVINO_EP, CPU_EP],
                    provider_options=[options, {}],
                )
            except Exception as exc:
                if with_load_config and _is_load_config_rejection(exc):
                    LOG.warning(
                        "OpenVINO rejected GPU_ENABLE_LARGE_ALLOCATIONS for %s (device=%s): "
                        "%s; retrying OpenVINO without load_config",
                        tag, resolved_device, exc,
                    )
                    continue
                fallback_reason = f"OpenVINO session initialization failed: {exc}"
                LOG.warning(
                    "OpenVINO session init failed for %s (device=%s): %s; falling back to %s",
                    tag, resolved_device, exc, CPU_EP,
                )
                break
            if with_load_config and _session_dropped_openvino(sess):
                LOG.warning(
                    "OpenVINO silently fell back to %s for %s with GPU_ENABLE_LARGE_ALLOCATIONS "
                    "(device=%s); retrying OpenVINO without load_config",
                    session_provider_label(sess), tag, resolved_device,
                )
                del sess
                continue
            active = session_provider_label(sess, openvino_device=ov_opts["device_type"])
            if active == CPU_EP:
                fallback_reason = fallback_reason or "ONNX Runtime initialized the OpenVINO session on CPU."
            require_finite = openvino_require_finite and active.startswith(OPENVINO_EP)
            sess = GuardedSession(
                sess, label=tag, provider=active, requested_provider=requested_provider,
                fallback_reason=fallback_reason, cpu_fallback=create_cpu if require_finite else None,
                openvino_require_finite=require_finite,
            )
            LOG.debug(
                "Created ONNX session for %s using %s (threads=%d, cache=%s)",
                tag,
                active,
                n_threads,
                ov_opts.get("cache_dir", "disabled"),
            )
            return sess, active

    return GuardedSession(
        create_cpu(), label=tag, provider=CPU_EP, requested_provider=requested_provider,
        fallback_reason=fallback_reason,
    ), CPU_EP
