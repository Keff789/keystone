"""GPU device-loss recovery: detect a banned GPU context, restart, and guard against loops."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from keystone import ort_runtime
from keystone.config import Config
from keystone.ort_runtime import (
    CPU_EP,
    GPU_LOSS_EXIT_CODE,
    GPU_WATCHDOG,
    OPENVINO_EP,
    GpuWatchdog,
    create_onnx_session,
    guard_session,
    inference_health,
    is_device_lost_error,
    provider_uses_gpu,
)

GPU = "OpenVINOExecutionProvider(GPU)"
# The two messages Keystone logged after an Intel xe engine reset ("Engine memory CAT error").
FIRST = (
    "RuntimeException: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running "
    "OpenVINO-EP-subgraph_2 node. Exception from src/plugins/intel_gpu/src/runtime/ocl/ocl_memory.cpp:584:\n"
    "[GPU] clWaitForEvents, error code: -14 CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST"
)
LATER = (
    "RuntimeException: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running "
    "OpenVINO-EP-subgraph_7 node. Exception from src/plugins/intel_gpu/src/runtime/ocl/ocl_common.hpp:56:\n"
    "[GPU] CL_OUT_OF_RESOURCES exception."
)


def test_classifies_device_lost_errors_and_gpu_providers() -> None:
    assert is_device_lost_error(FIRST) and is_device_lost_error(LATER)
    assert is_device_lost_error("ZE_RESULT_ERROR_DEVICE_LOST")
    assert not is_device_lost_error("Got invalid dimensions for input: pixel_values")
    assert not is_device_lost_error("")
    assert provider_uses_gpu(GPU)
    assert provider_uses_gpu("OpenVINOExecutionProvider(AUTO:GPU,CPU)")
    assert not provider_uses_gpu("OpenVINOExecutionProvider(CPU)")
    assert not provider_uses_gpu(CPU_EP)


def test_three_device_lost_errors_restart_once_and_record_it(
    watchdog: tuple[GpuWatchdog, list[int]], tmp_path: Path
) -> None:
    wd, calls = watchdog
    wd.report("face:scrfd_2.5g", GPU, FIRST)
    wd.report("aiport:yolox_m", GPU, LATER)
    assert calls == []  # two could be transient
    wd.report("aiport:yolox_m", GPU, LATER)
    assert calls == [GPU_LOSS_EXIT_CODE]
    for _ in range(10):  # every later error in the same process is ignored
        wd.report("clip:vision", GPU, LATER)
    assert calls == [GPU_LOSS_EXIT_CODE]

    status = wd.status()
    assert status["lossModel"] == "aiport:yolox_m"
    assert "CL_OUT_OF_RESOURCES" in status["lossError"]
    history = json.loads((tmp_path / "gpu-device-loss.json").read_text())["restarts"]
    assert len(history) == 1


def test_ignores_cpu_sessions_and_unrelated_errors(watchdog: tuple[GpuWatchdog, list[int]]) -> None:
    wd, calls = watchdog
    for _ in range(5):
        wd.report("aiport:vad", CPU_EP, LATER)  # a CPU model can't lose the GPU
        wd.report("clip:vision", GPU, "Got invalid dimensions for input")
    assert calls == []
    assert wd.status()["lossDetectedAt"] is None


def test_a_stuck_gpu_run_restarts_at_once(watchdog: tuple[GpuWatchdog, list[int]]) -> None:
    wd, calls = watchdog
    wd.report_hang("vlm:qwen3-vl-2b", "OpenVINOExecutionProvider(CPU)", "stuck")  # no GPU context to renew
    assert calls == []
    wd.report_hang("vlm:qwen3-vl-2b", GPU, "did not return 120 s after it was cancelled")
    wd.report_hang("vlm:qwen3-vl-2b", GPU, "again")  # one restart per process
    assert calls == [GPU_LOSS_EXIT_CODE]
    status = wd.status()
    assert status["lossModel"] == "vlm:qwen3-vl-2b" and "did not return" in status["lossError"]
    assert status["recentRestarts"] == 1  # counts toward the same restart-loop guard


@pytest.mark.parametrize("enabled", [True, False])
def test_guarded_session_detects_a_blocked_gpu_run(tmp_path, watchdog, monkeypatch, caplog, enabled):
    wd, calls = watchdog
    wd.configure(tmp_path, enabled=enabled)
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()

    def restart(code):
        calls.append(code)
        exited.set()

    wd.handler = restart

    class Backend:
        def run(self, *, block=False):
            if block:
                entered.set()
                release.wait()
            return [1]

    session = guard_session(Backend(), label="clip:vision", provider=GPU)
    monkeypatch.setattr(ort_runtime, "_GPU_RUN_HANG_TIMEOUT_S", 0.05, raising=False)
    history = tmp_path / "gpu-device-loss.json"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(session.run, block=True)
        try:
            assert entered.wait(1)
            deadline = time.monotonic() + 1
            while wd.status()["lossDetectedAt"] is None and time.monotonic() < deadline:
                time.sleep(0.005)
            assert wd.status()["lossModel"] == "clip:vision"
            health = inference_health()["clip:vision"]
            assert health["failing"] and health["failures"] == 1
            assert "did not return" in health["lastError"]
            assert session.run() == [1]
            assert inference_health()["clip:vision"]["failing"]  # The first call is still blocked.
            if enabled:
                assert exited.wait(1)
                assert calls == [75] and len(json.loads(history.read_text())["restarts"]) == 1
            else:
                assert calls == [] and not history.exists()
        finally:
            release.set()
        assert future.result(timeout=1) == [1]
    health = inference_health()["clip:vision"]
    assert not health["failing"] and health["failures"] == 1 and health["runs"] == 2
    assert "returned after" in caplog.text


def test_onnx_gpu_hang_timeout_does_not_cover_cpu_fallback(watchdog, monkeypatch):
    wd, calls = watchdog
    monkeypatch.setattr(ort_runtime, "_GPU_RUN_HANG_TIMEOUT_S", 0.01, raising=False)

    class FailedGpu:
        def run(self):
            raise ValueError("unsupported input")

    class SlowCpu:
        def run(self):
            time.sleep(0.06)
            return [1.0]

    session = ort_runtime.GuardedSession(FailedGpu(), label="test:cpu-fallback", provider=GPU, cpu_fallback=SlowCpu)
    assert session.run() == [1.0]
    assert session.provider == CPU_EP
    assert wd.status()["lossDetectedAt"] is None and calls == []


def test_ort_cpu_retry_crossing_hang_timeout_does_not_trigger_gpu_loss(watchdog, monkeypatch):
    wd, calls = watchdog
    monkeypatch.setattr(ort_runtime, "_GPU_RUN_HANG_TIMEOUT_S", 0.03, raising=False)

    class SwitchingOrtSession:
        def __init__(self) -> None:
            self.providers = [OPENVINO_EP, CPU_EP]

        def get_providers(self) -> list[str]:
            return list(self.providers)

        def run(self, *_args: Any) -> list[float]:
            self.providers = [CPU_EP]
            time.sleep(0.08)
            return [1.0]

    session = guard_session(SwitchingOrtSession(), label="test:ort-cpu-retry", provider=GPU)
    assert session.run(None, {}) == [1.0]
    health = inference_health()["test:ort-cpu-retry"]
    assert session.provider == CPU_EP and health["provider"] == CPU_EP
    assert health["failures"] == 0 and not health["failing"]
    assert wd.status()["lossDetectedAt"] is None and calls == []


def test_slow_cpu_fallback_init_does_not_block_gpu_hang_recovery_or_other_sessions(watchdog, monkeypatch):
    wd, calls = watchdog
    monkeypatch.setattr(ort_runtime, "_GPU_RUN_HANG_TIMEOUT_S", 0.04, raising=False)
    init_started, init_release = threading.Event(), threading.Event()
    hang_started, hang_release = threading.Event(), threading.Event()
    exited = threading.Event()

    def restart(code: int) -> None:
        calls.append(code)
        exited.set()

    wd.handler = restart

    class ClipGpuBackend:
        def run(self, mode: str) -> list[float]:
            if mode == "nan":
                return [float("nan")]
            hang_started.set()
            hang_release.wait(5)
            return [1.0]

    class CpuBackend:
        def run(self, _mode: str) -> list[float]:
            return [1.0]

    def slow_cpu_fallback() -> CpuBackend:
        init_started.set()
        init_release.wait(5)
        return CpuBackend()

    class OtherGpuBackend:
        def run(self) -> list[float]:
            return [2.0]

    clip = ort_runtime.GuardedSession(
        ClipGpuBackend(),
        label="test:clip-concurrent-fallback",
        provider=GPU,
        cpu_fallback=slow_cpu_fallback,
        openvino_require_finite=True,
    )
    other = guard_session(OtherGpuBackend(), label="test:other-gpu", provider=GPU)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fallback_future = pool.submit(clip.run, "nan")
        hang_future = None
        try:
            assert init_started.wait(2)
            hang_future = pool.submit(clip.run, "hang")
            assert hang_started.wait(2)
            assert exited.wait(1), "slow CPU fallback init blocked GPU hang recovery"
            assert calls == [GPU_LOSS_EXIT_CODE]
            assert wd.status()["lossModel"] == "test:clip-concurrent-fallback"
            assert other.run() == [2.0]
        finally:
            hang_release.set()
            init_release.set()
        assert fallback_future.result(timeout=2) == [1.0]
        assert hang_future is not None and hang_future.result(timeout=2) == [1.0]


def test_hung_run_that_later_raises_counts_as_one_failure(tmp_path, watchdog, monkeypatch):
    wd, calls = watchdog
    wd.configure(tmp_path, enabled=False)
    monkeypatch.setattr(ort_runtime, "_GPU_RUN_HANG_TIMEOUT_S", 0.04, raising=False)
    entered, release = threading.Event(), threading.Event()

    class HungThenFails:
        def run(self) -> list[float]:
            entered.set()
            release.wait(5)
            raise RuntimeError(LATER)

    session = guard_session(HungThenFails(), label="test:hung-then-raises", provider=GPU)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(session.run)
        try:
            assert entered.wait(2)
            deadline = time.monotonic() + 1
            while wd.status()["lossDetectedAt"] is None and time.monotonic() < deadline:
                time.sleep(0.005)
            while_blocked = inference_health()["test:hung-then-raises"]
            assert while_blocked["failing"] is True
            assert while_blocked["failures"] == 1
            assert while_blocked["consecutiveFailures"] == 1
        finally:
            release.set()
        with pytest.raises(RuntimeError):
            future.result(timeout=2)

    after = inference_health()["test:hung-then-raises"]
    assert after["runs"] == 1
    assert after["failures"] == 1
    assert after["consecutiveFailures"] == 1
    assert after["failing"] is False
    assert calls == []


@pytest.mark.parametrize("disarm", ["reset", "clear_history"])
def test_disarming_watchdog_discards_pending_runs_and_reuses_monitor(tmp_path, watchdog, disarm):
    wd, calls = watchdog
    entered, release = threading.Event(), threading.Event()

    class Backend:
        def run(self, *, block=False):
            if block:
                entered.set()
                release.wait()
            return [1]

    session = guard_session(Backend(), label="test:pending", provider=GPU)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(session.run, block=True)
        try:
            assert entered.wait(1)
            monitor = wd._monitor_thread
            assert monitor is not None and monitor.is_alive()
            with wd._in_flight_cond:
                assert len(wd._in_flight) == 1
            getattr(wd, disarm)()
            with wd._in_flight_cond:
                assert not wd._in_flight
            wd.configure(tmp_path)
            assert session.run() == [1]
            assert wd._monitor_thread is monitor
        finally:
            release.set()
        assert future.result(timeout=1) == [1]
    assert wd.status()["lossDetectedAt"] is None and calls == []


def test_disabled_watchdog_reports_but_never_exits(tmp_path: Path) -> None:
    calls: list[int] = []
    wd = GpuWatchdog()
    wd.handler = calls.append
    wd.configure(tmp_path, enabled=False)
    for _ in range(3):
        wd.report("face:scrfd_2.5g", GPU, LATER)
    assert calls == []
    assert wd.status()["lossDetectedAt"] is not None
    assert not (tmp_path / "gpu-device-loss.json").exists()


def test_guarded_gpu_session_triggers_the_restart(watchdog: tuple[GpuWatchdog, list[int]]) -> None:
    _, calls = watchdog

    class _Dead:
        def run(self, *_: Any) -> None:
            raise RuntimeError(LATER)

    sess = guard_session(_Dead(), label="test:dead-gpu", provider=GPU)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            sess.run(None, {})
    assert calls == [GPU_LOSS_EXIT_CODE]


def test_repeated_losses_suspend_the_gpu_and_force_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = int(time.time() * 1000)
    old = now_ms - 45 * 60_000  # outside the 30-minute window
    state = tmp_path / "gpu-device-loss.json"

    wd = GpuWatchdog()
    state.write_text(json.dumps({"restarts": [old, now_ms - 60_000, now_ms - 30_000]}))
    wd.configure(tmp_path, max_restarts=3, window_minutes=30)
    assert wd.suspended is False and wd.status()["recentRestarts"] == 2

    state.write_text(json.dumps({"restarts": [now_ms - 90_000, now_ms - 60_000, now_ms - 30_000]}))
    wd.configure(tmp_path, max_restarts=3, window_minutes=30)
    assert wd.suspended is True

    # A suspended GPU makes the session factory skip OpenVINO entirely.
    import onnxruntime as ort

    created: list[Any] = []

    class _Ort:
        def __init__(self, path: str, opts: Any = None, providers: Any = None, **_: Any) -> None:
            created.append(providers)
            self.providers = providers

        def get_providers(self) -> list[str]:
            return list(self.providers)

    monkeypatch.setattr(ort, "InferenceSession", _Ort)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [OPENVINO_EP, CPU_EP])
    monkeypatch.setattr("keystone.ort_runtime.GPU_WATCHDOG", wd)
    _, label = create_onnx_session(tmp_path / "m.onnx", label="test:suspended")
    assert label == CPU_EP and created == [[CPU_EP]]

    # A corrupt history file never suspends.
    state.write_text("{not json")
    wd.configure(tmp_path)
    assert wd.suspended is False


def test_runtime_configures_the_watchdog_and_reports_it(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from keystone.app import KeystoneRuntime

    cfg = Config(state_dir=tmp_path)
    cfg.acceleration.gpu_loss_max_restarts = 2
    runtime = KeystoneRuntime(cfg, embedder=SimpleNamespace(active_provider=CPU_EP))  # type: ignore[arg-type]
    report = runtime.get_status()["acceleration"]["gpuWatchdog"]
    assert report["restartOnLoss"] is True
    assert report["maxRestarts"] == 2 and report["windowMinutes"] == 30
    assert report["suspended"] is False
    GPU_WATCHDOG.reset()


@pytest.mark.parametrize(("field", "value"), [("gpu_loss_max_restarts", 0), ("gpu_loss_window_minutes", 0)])
def test_rejects_invalid_gpu_loss_settings(tmp_path: Path, field: str, value: int) -> None:
    cfg = Config(state_dir=tmp_path)
    setattr(cfg.acceleration, field, value)
    with pytest.raises(ValueError):
        cfg.resolve_defaults()


def test_daemon_handler_exits_the_process_with_the_restart_code(tmp_path: Path) -> None:
    """End to end in a child process: the real handler ends the process with code 75."""
    import subprocess
    import sys

    script = f"""
import sys
from keystone.ort_runtime import GPU_WATCHDOG, exit_for_restart, guard_session
GPU_WATCHDOG.configure({str(tmp_path)!r})
GPU_WATCHDOG.handler = exit_for_restart
class Dead:
    def run(self, *a):
        raise RuntimeError({LATER!r})
s = guard_session(Dead(), label="face:scrfd_2.5g", provider={GPU!r})
for _ in range(5):
    try:
        s.run(None, {{}})
    except RuntimeError:
        pass
print("still running")
sys.exit(0)
"""
    src = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script], env={"PYTHONPATH": src}, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == GPU_LOSS_EXIT_CODE, proc.stderr
    assert "still running" not in proc.stdout
    assert "GPU context lost" in proc.stderr
    assert len(json.loads((tmp_path / "gpu-device-loss.json").read_text())["restarts"]) == 1


def test_a_deliberate_restart_clears_the_suspension(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    state = tmp_path / "gpu-device-loss.json"
    state.write_text(json.dumps({"restarts": [now_ms - 90_000, now_ms - 60_000, now_ms - 30_000]}))
    wd = GpuWatchdog()
    wd.configure(tmp_path)
    assert wd.suspended is True

    wd.clear_history()  # what the daemon does on SIGTERM/SIGINT
    assert not state.exists()
    assert wd.status()["recentRestarts"] == 0
    wd.configure(tmp_path)  # the next start
    assert wd.suspended is False


def test_status_ages_restarts_out_of_the_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import keystone.ort_runtime as rt

    now_ms = int(time.time() * 1000)
    (tmp_path / "gpu-device-loss.json").write_text(json.dumps({"restarts": [now_ms - 60_000]}))
    wd = GpuWatchdog()
    wd.configure(tmp_path, window_minutes=30)
    assert wd.status()["recentRestarts"] == 1

    monkeypatch.setattr(rt, "_now_ms", lambda: now_ms + 31 * 60_000)  # still running 31 min later
    assert wd.status()["recentRestarts"] == 0


def test_successful_gpu_runs_reset_the_loss_count(watchdog: tuple[GpuWatchdog, list[int]]) -> None:
    """Errors interleaved with GPU successes are not a lost context (e.g. one OOM'd input)."""
    _, calls = watchdog
    state = {"fail": True}

    class _Flaky:
        def run(self, *_: Any) -> list[int]:
            if state["fail"]:
                raise RuntimeError(LATER)
            return [1]

    sess = guard_session(_Flaky(), label="test:flaky-gpu", provider=GPU)
    for _ in range(4):  # fail, fail, succeed — never three losses in a row
        for _ in range(2):
            with pytest.raises(RuntimeError):
                sess.run(None, {})
        state["fail"] = False
        sess.run(None, {})
        state["fail"] = True
    assert calls == []

    for _ in range(3):  # a genuinely dead context never succeeds
        with pytest.raises(RuntimeError):
            sess.run(None, {})
    assert calls == [GPU_LOSS_EXIT_CODE]


def test_restart_limits_above_twenty_can_still_suspend(tmp_path: Path) -> None:
    wd = GpuWatchdog()
    wd.handler = lambda _code: None
    for _ in range(23):  # 23 separate recovery exits (one process each)
        wd.configure(tmp_path, max_restarts=21, window_minutes=30)
        assert not wd.suspended or _ >= 21
        for _ in range(3):
            wd.report("aiport:yolox_m", GPU, LATER)
    stored = json.loads((tmp_path / "gpu-device-loss.json").read_text())["restarts"]
    assert len(stored) >= 21
    wd.configure(tmp_path, max_restarts=21, window_minutes=30)
    assert wd.suspended is True
    assert wd.status()["suspendedAfterRestarts"] >= 21


def test_quoted_false_disables_restarts(tmp_path: Path) -> None:
    cfg = Config(state_dir=tmp_path)
    cfg.acceleration.restart_on_gpu_loss = "false"  # type: ignore[assignment]  # as YAML yields '"false"'
    cfg.resolve_defaults()
    assert cfg.acceleration.restart_on_gpu_loss is False
    cfg.acceleration.restart_on_gpu_loss = "yes"  # type: ignore[assignment]
    cfg.resolve_defaults()
    assert cfg.acceleration.restart_on_gpu_loss is True


def test_a_deliberate_stop_disarms_the_watchdog(watchdog: tuple[GpuWatchdog, list[int]], tmp_path: Path) -> None:
    wd, calls = watchdog
    wd.report("aiport:yolox_m", GPU, LATER)
    wd.report("aiport:yolox_m", GPU, LATER)
    wd.clear_history()  # SIGTERM received; teardown begins
    wd.report("aiport:yolox_m", GPU, LATER)  # an in-flight inference fails during teardown
    assert calls == []
    assert not (tmp_path / "gpu-device-loss.json").exists()
