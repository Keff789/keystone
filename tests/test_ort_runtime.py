"""Tests for shared ONNX Runtime / OpenVINO acceleration and AI Port VA-API fallback."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import sys
import threading
import time
import types
import weakref
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import keystone.aiport as aiport_mod
import keystone.hw_probe as hw_probe
import keystone.ort_runtime as ort_runtime
from keystone.aiport import (
    AiPortService,
    PairedCameraState,
    build_analyzer_ffmpeg_args,
)
from keystone.aiport_detector import SmartDetectTracker, SnapshotRingBuffer, YoloxDetector
from keystone.app import KeystoneRuntime
from keystone.config import (
    AccelerationConfig,
    Config,
    EmbeddingsConfig,
    EnhanceConfig,
    FacesConfig,
    LprConfig,
    SttConfig,
    load_config,
)
from keystone.coreai_clip import COREAI_PROVIDER
from keystone.embedder import CLIP_DIM, ClipOnnxEmbedder, clip_model_files
from keystone.enhancer import GFPGAN_SIZE, FaceEnhancer
from keystone.face import DETECTOR_MODELS, RECOGNIZER_MODELS, FaceRecognizer
from keystone.lpr import PLATE_DETECTORS, PLATE_OCR_MODELS, LicensePlateRecognizer
from keystone.ort_runtime import (
    COREML_EP,
    CPU_EP,
    CUDA_EP,
    MIGRAPHX_EP,
    OPENVINO_EP,
    build_openvino_provider_options,
    coreml_available,
    create_onnx_session,
    extract_openvino_device,
    openvino_available,
    probe_vaapi_device,
    probe_videotoolbox,
)
from keystone.stt import WhisperOnnxTranscriber, whisper_model_files
from keystone.web_ui import create_status_app


class _FakeOrtEnv:
    """Fake onnxruntime module recording SessionOptions, providers, and provider_options."""

    def __init__(
        self,
        *,
        available_providers: list[str] | None = None,
        fail_provider: str | None = None,
        silent_cpu_fallback: bool = False,
        session_factory: Any = None,
    ) -> None:
        self.available_providers = list(
            available_providers if available_providers is not None else [OPENVINO_EP, CPU_EP]
        )
        self.fail_provider = fail_provider
        self.silent_cpu_fallback = silent_cpu_fallback
        self.session_factory = session_factory
        self.calls: list[dict[str, Any]] = []
        env = self

        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                env.calls.append(
                    {
                        "path": path,
                        "opts": sess_options,
                        "providers": list(providers or []),
                        "provider_options": provider_options,
                    }
                )
                if providers and env.fail_provider in providers:
                    raise RuntimeError(f"{env.fail_provider} compile failed")
                self.path = path
                self._requested_providers = list(providers or [CPU_EP])
                self._delegate = env.session_factory(path) if env.session_factory else None

            def get_providers(self) -> list[str]:
                if env.silent_cpu_fallback:
                    return [CPU_EP]
                return list(self._requested_providers)

            def get_inputs(self) -> list[Any]:
                if self._delegate is not None:
                    return self._delegate.get_inputs()
                return [types.SimpleNamespace(name="input", shape=[1, 3, 224, 224])]

            def disable_fallback(self) -> None:
                env.calls[-1]["fallbackDisabled"] = True

            def get_outputs(self) -> list[Any]:
                if self._delegate is not None:
                    return self._delegate.get_outputs()
                return [types.SimpleNamespace(name="output", shape=[1, 10])]

            def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
                if self._delegate is not None:
                    return self._delegate.run(outputs, feeds)
                return [np.zeros((1, 10), dtype=np.float32)]

        self.module = types.SimpleNamespace(
            __version__="test",
            GraphOptimizationLevel=GraphOptimizationLevel,
            SessionOptions=SessionOptions,
            InferenceSession=InferenceSession,
            get_available_providers=lambda: list(env.available_providers),
        )


def _install_fake_ort(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> _FakeOrtEnv:
    env = _FakeOrtEnv(**kwargs)
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    return env


@pytest.fixture(autouse=True)
def _isolate_openvino_probe(monkeypatch):
    monkeypatch.setitem(sys.modules, "openvino", None)
    ort_runtime.probe_openvino_devices.cache_clear()
    yield
    ort_runtime.probe_openvino_devices.cache_clear()


def _make_jpeg(size: tuple[int, int] = (64, 48), color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# AccelerationConfig defaults, YAML, env vars, validation
# ---------------------------------------------------------------------------


def test_acceleration_config_defaults_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    assert cfg.acceleration.enabled is True
    assert cfg.acceleration.provider == "auto"
    assert cfg.acceleration.openvino_device == "AUTO:GPU,CPU"
    assert cfg.acceleration.openvino_cache_dir == str(tmp_path.resolve() / "ov_cache")
    assert cfg.acceleration.openvino_precision == "FP16"
    assert cfg.acceleration.openvino_gpu_large_allocations is True
    assert cfg.acceleration.ffmpeg_hwaccel == "auto"
    assert ort_runtime.normalize_ffmpeg_hwaccel("") == "auto"
    assert cfg.acceleration.ffmpeg_device == "/dev/dri/renderD128"
    assert cfg.acceleration.ffmpeg_transcode == "auto"
    assert cfg.acceleration.ffmpeg_transcode_rc_mode == "bitrate"
    assert cfg.acceleration.ffmpeg_transcode_qp == 26

    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 127.0.0.1\n"
        "acceleration:\n"
        '  enabled: "false"\n'
        "  provider: openvino\n"
        "  openvino_device: NPU\n"
        "  openvino_precision: FP32\n"
        "  openvino_gpu_large_allocations: false\n"
        "  ffmpeg_hwaccel: auto\n"
        "  ffmpeg_transcode: VAAPI\n"
        "  ffmpeg_transcode_rc_mode: CQP\n"
        "  ffmpeg_transcode_qp: 51\n"
        "  ffmpeg_device: /dev/dri/renderD129\n",
        encoding="utf-8",
    )
    loaded = load_config(yml)
    assert loaded.acceleration.enabled is False
    assert loaded.acceleration.provider == "openvino"
    assert loaded.acceleration.openvino_device == "NPU"
    assert loaded.acceleration.openvino_precision == "FP32"
    assert loaded.acceleration.openvino_gpu_large_allocations is False
    assert loaded.acceleration.ffmpeg_hwaccel == "auto"
    assert loaded.acceleration.ffmpeg_device == "/dev/dri/renderD129"
    assert loaded.acceleration.ffmpeg_transcode == "vaapi"
    assert loaded.acceleration.ffmpeg_transcode_rc_mode == "cqp"
    assert loaded.acceleration.ffmpeg_transcode_qp == 51

    monkeypatch.setenv("KEYSTONE_ACCEL_ENABLED", "true")
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "cpu")
    monkeypatch.setenv("KEYSTONE_ACCEL_OPENVINO_DEVICE", "AUTO:NPU,GPU,CPU")
    monkeypatch.setenv("KEYSTONE_ACCEL_OPENVINO_CACHE_DIR", str(tmp_path / "custom_ov"))
    monkeypatch.setenv("KEYSTONE_ACCEL_PRECISION", "ACCURACY")
    monkeypatch.setenv("KEYSTONE_ACCEL_OPENVINO_GPU_LARGE_ALLOCATIONS", "true")
    monkeypatch.setenv("KEYSTONE_ACCEL_FFMPEG_HWACCEL", "vaapi")
    monkeypatch.setenv("KEYSTONE_ACCEL_FFMPEG_DEVICE", "/dev/dri/renderD130")
    monkeypatch.setenv("KEYSTONE_ACCEL_FFMPEG_TRANSCODE", "none")
    monkeypatch.setenv("KEYSTONE_ACCEL_FFMPEG_TRANSCODE_RC_MODE", "bitrate")
    monkeypatch.setenv("KEYSTONE_ACCEL_FFMPEG_TRANSCODE_QP", "1")
    overridden = load_config(yml)
    assert overridden.acceleration.enabled is True
    assert overridden.acceleration.provider == "cpu"
    assert overridden.acceleration.openvino_device == "AUTO:NPU,GPU,CPU"
    assert overridden.acceleration.openvino_cache_dir == str(tmp_path / "custom_ov")
    assert overridden.acceleration.openvino_precision == "ACCURACY"
    assert overridden.acceleration.openvino_gpu_large_allocations is True
    assert overridden.acceleration.ffmpeg_hwaccel == "vaapi"
    assert overridden.acceleration.ffmpeg_device == "/dev/dri/renderD130"
    assert overridden.acceleration.ffmpeg_transcode == "none"
    assert overridden.acceleration.ffmpeg_transcode_rc_mode == "bitrate"
    assert overridden.acceleration.ffmpeg_transcode_qp == 1

    monkeypatch.setenv("KEYSTONE_ACCEL_ENABLED", "false")
    assert load_config(yml).acceleration.enabled is False


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("provider", "tensorrt"),
        ("openvino_precision", "BF16"),
        ("ffmpeg_hwaccel", "nvdec"),
        ("ffmpeg_transcode", "qsv"),
        ("ffmpeg_transcode_rc_mode", "cbr"),
    ],
)
def test_acceleration_config_rejects_invalid_values(tmp_path: Path, field: str, bad_value: str):
    cfg = Config(state_dir=tmp_path)
    setattr(cfg.acceleration, field, bad_value)
    with pytest.raises(ValueError):
        cfg.resolve_defaults()


@pytest.mark.parametrize("qp", ["0", "52", "26.5", "true", "invalid"])
def test_acceleration_config_rejects_invalid_transcode_qp(tmp_path: Path, qp: str):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"device:\n  advertise_ip: 127.0.0.1\nacceleration:\n  ffmpeg_transcode_qp: {qp}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="acceleration.ffmpeg_transcode_qp"):
        load_config(yml, use_env=False)


# ---------------------------------------------------------------------------
# create_onnx_session — OpenVINO selection, options, and safe CPU fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["auto", "openvino", "coreml", "cuda", "migraphx"])
def test_disabled_acceleration_forces_cpu(monkeypatch, provider):
    env = _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, COREML_EP, CUDA_EP, MIGRAPHX_EP, CPU_EP]
    )
    monkeypatch.setattr(sys, "platform", "darwin" if provider == "coreml" else "linux")
    session, active = create_onnx_session(
        "model.onnx",
        acceleration=AccelerationConfig(enabled=False, provider=provider),
        allow_coreml=True,
        allow_cuda=True,
        allow_migraphx=True,
    )
    assert active == CPU_EP
    assert session.get_providers() == [CPU_EP]
    assert [call["providers"] for call in env.calls] == [[CPU_EP]]


def test_create_onnx_session_openvino_auto_and_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env = _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CPU_EP])
    cache_dir = tmp_path / "ov_cache"
    accel = AccelerationConfig(
        provider="auto",
        openvino_device="AUTO:GPU,CPU",
        openvino_cache_dir=str(cache_dir),
        openvino_precision="FP16",
    )
    sess, label = create_onnx_session(
        tmp_path / "model.onnx", threads=4, acceleration=accel, label="test:model"
    )
    assert openvino_available() is True
    assert cache_dir.is_dir()
    # Without the openvino package to probe devices, AUTO still drops CPU (#235).
    assert label == "OpenVINOExecutionProvider(AUTO:GPU)"
    assert extract_openvino_device(label) == "AUTO:GPU"
    assert len(env.calls) == 1
    call = env.calls[0]
    assert call["providers"] == [OPENVINO_EP, CPU_EP]
    assert call["provider_options"] == [
        {
            "device_type": "AUTO:GPU",
            "num_of_threads": "4",
            "cache_dir": str(cache_dir),
            "precision": "FP16",
            "load_config": json.dumps({"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}),
        },
        {},
    ]
    assert call["opts"].intra_op_num_threads == 4
    assert call["opts"].inter_op_num_threads == 1
    assert call["opts"].graph_optimization_level == 99
    assert sess.get_providers() == [OPENVINO_EP, CPU_EP]


def test_openvino_cpu_device_omits_precision(tmp_path: Path):
    opts = build_openvino_provider_options(
        device="CPU", cache_dir=str(tmp_path / "ov"), precision="FP16", threads=3
    )
    assert opts["device_type"] == "CPU"
    assert opts["num_of_threads"] == "3"
    assert "precision" not in opts
    assert "load_config" not in opts

    gpu_opts = build_openvino_provider_options(
        device="GPU", cache_dir="", precision="FP16", threads=2
    )
    assert gpu_opts["precision"] == "FP16"
    assert "cache_dir" not in gpu_opts
    assert json.loads(gpu_opts["load_config"]) == {"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}


@pytest.mark.parametrize(
    ("device", "expect_load_config"),
    [
        ("GPU", True),
        ("GPU.0", True),
        ("GPU_FP16", True),
        ("AUTO:GPU,CPU", True),
        ("AUTO:NPU,GPU.0,CPU", True),
        ("HETERO:GPU,CPU", True),
        ("CPU", False),
        ("NPU", False),
        ("AUTO:NPU,CPU", False),
    ],
)
def test_openvino_gpu_large_allocations_device_filtering_and_opt_out(
    device: str, expect_load_config: bool
):
    opts = build_openvino_provider_options(device=device, threads=2)
    if expect_load_config:
        assert json.loads(opts["load_config"]) == {"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}
    else:
        assert "load_config" not in opts

    disabled = build_openvino_provider_options(
        device=device, threads=2, gpu_large_allocations=False
    )
    assert "load_config" not in disabled


@pytest.mark.parametrize(
    "error_msg",
    [
        "[GPU] Property GPU_ENABLE_LARGE_ALLOCATIONS is not in a list of supported properties",
        "Invalid provider_option key: load_config",
    ],
)
def test_create_onnx_session_retries_without_load_config_on_older_openvino(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error_msg: str,
):
    calls: list[dict[str, Any]] = []

    class _CompatOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                calls.append({"providers": list(providers or []), "opts": provider_options})
                if provider_options and "load_config" in (provider_options[0] or {}):
                    raise RuntimeError(error_msg)
                self._providers = list(providers or [CPU_EP])

            def get_providers(self) -> list[str]:
                return list(self._providers)

        @staticmethod
        def get_available_providers() -> list[str]:
            return [OPENVINO_EP, CPU_EP]

    monkeypatch.setitem(sys.modules, "onnxruntime", _CompatOrt)
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "model.onnx", threads=2, acceleration=accel, label="face:det"
        )
    assert label == "OpenVINOExecutionProvider(GPU)"
    assert sess.get_providers() == [OPENVINO_EP, CPU_EP]
    assert len(calls) == 2
    assert "load_config" in calls[0]["opts"][0]
    assert "load_config" not in calls[1]["opts"][0]
    assert "retrying OpenVINO without load_config" in caplog.text


def test_create_onnx_session_retries_on_silent_cpu_fallback_from_load_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    calls: list[dict[str, Any]] = []
    first_session_ref: weakref.ReferenceType[Any] | None = None
    first_released_before_retry = False

    class _SilentFallbackOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                nonlocal first_session_ref, first_released_before_retry
                if first_session_ref is not None:
                    first_released_before_retry = first_session_ref() is None
                calls.append({"providers": list(providers or []), "opts": provider_options})
                if provider_options and "load_config" in (provider_options[0] or {}):
                    # Mimic ORT silently catching the EP init error and returning a CPU session.
                    self._providers = [CPU_EP]
                    first_session_ref = weakref.ref(self)
                else:
                    self._providers = list(providers or [CPU_EP])

            def get_providers(self) -> list[str]:
                return list(self._providers)

        @staticmethod
        def get_available_providers() -> list[str]:
            return [OPENVINO_EP, CPU_EP]

    monkeypatch.setitem(sys.modules, "onnxruntime", _SilentFallbackOrt)
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "model.onnx", threads=2, acceleration=accel, label="face:det"
        )
    assert label == "OpenVINOExecutionProvider(GPU)"
    assert sess.get_providers() == [OPENVINO_EP, CPU_EP]
    assert len(calls) == 2
    assert first_released_before_retry is True
    assert "load_config" in calls[0]["opts"][0]
    assert "load_config" not in calls[1]["opts"][0]
    assert "retrying OpenVINO without load_config" in caplog.text


def test_create_onnx_session_falls_back_to_cpu_when_retry_also_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    calls: list[list[str]] = []

    class _AlwaysFailOvOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                calls.append(list(providers or []))
                if providers and OPENVINO_EP in providers:
                    if provider_options and "load_config" in (provider_options[0] or {}):
                        raise RuntimeError("Unsupported property GPU_ENABLE_LARGE_ALLOCATIONS")
                    raise RuntimeError("GPU compile error")
                self._providers = [CPU_EP]

            def get_providers(self) -> list[str]:
                return list(self._providers)

        @staticmethod
        def get_available_providers() -> list[str]:
            return [OPENVINO_EP, CPU_EP]

    monkeypatch.setitem(sys.modules, "onnxruntime", _AlwaysFailOvOrt)
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "model.onnx", threads=2, acceleration=accel, label="face:det"
        )
    assert label == CPU_EP
    assert sess.get_providers() == [CPU_EP]
    assert calls == [[OPENVINO_EP, CPU_EP], [OPENVINO_EP, CPU_EP], [CPU_EP]]
    assert "falling back to CPUExecutionProvider" in caplog.text


def test_create_onnx_session_cpu_override_and_allow_openvino_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env = _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CPU_EP])
    accel_cpu = AccelerationConfig(provider="cpu", openvino_device="GPU")
    _, label_cpu = create_onnx_session(tmp_path / "a.onnx", threads=2, acceleration=accel_cpu)
    assert label_cpu == CPU_EP
    assert env.calls[-1]["providers"] == [CPU_EP]
    assert env.calls[-1]["provider_options"] is None

    accel_ov = AccelerationConfig(provider="openvino", openvino_device="GPU")
    _, label_disallowed = create_onnx_session(
        tmp_path / "b.onnx", threads=2, acceleration=accel_ov, allow_openvino=False
    )
    assert label_disallowed == CPU_EP
    assert env.calls[-1]["providers"] == [CPU_EP]


def test_create_onnx_session_openvino_failure_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    env = _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, CPU_EP], fail_provider=OPENVINO_EP
    )
    accel = AccelerationConfig(
        provider="openvino",
        openvino_device="GPU",
        openvino_cache_dir=str(tmp_path / "ov"),
    )
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "broken.onnx", threads=2, acceleration=accel, label="yolox"
        )
    assert label == CPU_EP
    assert sess.get_providers() == [CPU_EP]
    assert len(env.calls) == 2
    assert env.calls[0]["providers"] == [OPENVINO_EP, CPU_EP]
    assert env.calls[1]["providers"] == [CPU_EP]
    assert env.calls[1]["provider_options"] is None
    assert "falling back to CPUExecutionProvider" in caplog.text


def test_create_onnx_session_openvino_missing_warns_when_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    _install_fake_ort(monkeypatch, available_providers=[CPU_EP])
    assert openvino_available() is False
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        _, label = create_onnx_session(tmp_path / "m.onnx", threads=2, acceleration=accel)
    assert label == CPU_EP
    assert "unavailable" in caplog.text


def test_create_onnx_session_silent_cpu_fallback_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, CPU_EP], silent_cpu_fallback=True
    )
    accel = AccelerationConfig(provider="auto", openvino_device="GPU")
    _, label = create_onnx_session(tmp_path / "m.onnx", threads=2, acceleration=accel)
    assert label == CPU_EP


@pytest.mark.parametrize(
    ("spec", "devices", "target", "fell_back"),
    [
        # Without an accelerator, AUTO uses ORT's CPU provider, not OpenVINO's CPU plugin (#235).
        ("AUTO:GPU,CPU", ["CPU"], None, True),
        ("AUTO:NPU,GPU,CPU", ["CPU"], None, True),
        ("AUTO", ["CPU"], None, True),
        ("CPU", ["CPU"], "CPU", False),
        ("GPU", ["CPU"], None, True),
        ("NPU", ["CPU", "GPU"], None, True),
        ("GPU", ["CPU", "GPU.0"], "GPU", False),
        ("GPU.1", ["CPU", "GPU.0"], None, True),
        ("NPU", ["CPU", "NPU"], "NPU", False),
        # With an accelerator, AUTO drops CPU so OpenVINO can't compile on its CPU plugin (#235).
        ("AUTO:GPU,CPU", ["CPU", "GPU"], "GPU", False),
        ("AUTO:NPU,GPU,CPU", ["CPU", "NPU"], "NPU", False),
        ("AUTO:NPU,GPU,CPU", ["CPU", "GPU", "NPU"], "AUTO:NPU,GPU", False),
        ("AUTO", ["CPU", "GPU"], "GPU", False),
        ("AUTO:NPU,GPU", ["CPU", "GPU"], "GPU", False),
        # Bare GPU means GPU.0, so several GPUs stay in AUTO, which prefers the discrete one.
        ("AUTO:GPU,CPU", ["CPU", "GPU.0", "GPU.1"], "AUTO:GPU", False),
        ("AUTO", ["CPU", "GPU.0", "GPU.1"], "AUTO:GPU", False),
        ("AUTO:GPU.1,CPU", ["CPU", "GPU.0", "GPU.1"], "GPU.1", False),
    ],
)
def test_openvino_device_resolution(monkeypatch, caplog, spec, devices, target, fell_back):
    env = _install_fake_ort(monkeypatch)
    probe_result = ort_runtime.OpenVinoProbeResult(tuple((device, device) for device in devices))
    monkeypatch.setattr(ort_runtime, "probe_openvino_status", lambda: probe_result)
    with caplog.at_level("INFO", logger="keystone.ort_runtime"):
        session, provider = create_onnx_session(
            "model.onnx", acceleration=AccelerationConfig(provider="openvino", openvino_device=spec),
        )
    compiling = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Compiling")]
    assert compiling == ([] if target is None else [f"Compiling model.onnx with OpenVINO on {target}"])
    assert session.requested_provider == f"{OPENVINO_EP}({spec})"
    assert session.fell_back == fell_back
    assert bool(session.fallback_reason) == fell_back
    if target is None:
        assert provider == CPU_EP
        assert env.calls[0]["providers"] == [CPU_EP]
    else:
        assert provider == f"{OPENVINO_EP}({target})"
        options = env.calls[0]["provider_options"][0]
        assert options["device_type"] == target
        if target == "CPU":
            assert "load_config" not in options and "precision" not in options


class _FakeOpenVino:
    """Fake ``openvino`` package: ``Core().compile_model`` records its calls and returns a model
    whose infer requests reuse one output buffer, as OpenVINO's do."""

    def __init__(self, *, fail: bool = False, reject_large_allocations: bool = False) -> None:
        self.compiles: list[tuple[str, str, dict[str, str]]] = []
        self.requests: list[Any] = []
        env = self

        class Dim:
            def __init__(self, length: int | None) -> None:
                self.is_static = length is not None
                self._length = length

            def get_length(self) -> int:
                assert self._length is not None
                return self._length

        class Port:
            def __init__(self, name: str, shape: list[int | None], element: str) -> None:
                self._name, self._shape, self._element = name, shape, element

            def get_any_name(self) -> str:
                return self._name

            def get_names(self) -> set[str]:
                return {self._name}

            def get_partial_shape(self) -> list[Dim]:
                return [Dim(length) for length in self._shape]

            def get_element_type(self) -> Any:
                return types.SimpleNamespace(get_type_name=lambda: self._element)

        class InferRequest:
            def __init__(self, compiled: Any) -> None:
                self._compiled = compiled
                self._buffers = {port: np.zeros((1, 2), np.float32) for port in compiled.outputs}
                env.requests.append(self)

            def infer(self, feeds: dict[str, Any]) -> dict[Any, Any]:
                total = float(sum(np.asarray(value).sum() for value in feeds.values()))
                for index, buffer in enumerate(self._buffers.values()):
                    buffer[...] = total + index
                return self._buffers

        class CompiledModel:
            def __init__(self) -> None:
                self.inputs = [Port("images", [None, 3, 640, 640], "f32")]
                self.outputs = [Port("boxes", [1, None], "f32"), Port("scores", [1, 2], "u8")]

            def create_infer_request(self) -> InferRequest:
                return InferRequest(self)

        class Core:
            def compile_model(self, path: str, device: str, config: dict[str, str]) -> CompiledModel:
                env.compiles.append((path, device, dict(config)))
                if reject_large_allocations and "GPU_ENABLE_LARGE_ALLOCATIONS" in config:
                    raise RuntimeError("Unsupported property GPU_ENABLE_LARGE_ALLOCATIONS by CPU plugin")
                if fail:
                    raise RuntimeError("GPU compile failed")
                return CompiledModel()

        self.module = types.SimpleNamespace(Core=Core, __version__="test")


def _gpu_session(
    monkeypatch, tmp_path: Path, *, backend: str, device: str = "GPU", fail: bool = False,
    reject_large_allocations: bool = False,
):
    env = _install_fake_ort(monkeypatch)
    openvino = _FakeOpenVino(fail=fail, reject_large_allocations=reject_large_allocations)
    monkeypatch.setitem(sys.modules, "openvino", openvino.module)
    probe = ort_runtime.OpenVinoProbeResult((("CPU", "CPU"), ("GPU", "Intel(R) Graphics (iGPU)")))
    monkeypatch.setattr(ort_runtime, "probe_openvino_status", lambda: probe)
    accel = AccelerationConfig(
        provider="openvino", openvino_device=device, openvino_cache_dir=str(tmp_path / "ov_cache"),
        openvino_precision="FP16", openvino_onnx_backend=backend,
    )
    session, provider = create_onnx_session(tmp_path / "yolox.onnx", acceleration=accel, label="aiport:yolox_m")
    return env, openvino, session, provider


def test_openvino_package_compiles_gpu_models_instead_of_onnxruntime(monkeypatch, tmp_path):
    env, openvino, session, provider = _gpu_session(monkeypatch, tmp_path, backend="openvino")

    assert env.calls == []  # no onnxruntime-openvino session, so no second GPU plugin
    assert openvino.compiles == [(
        str(tmp_path / "yolox.onnx"), "GPU",
        {"CACHE_DIR": str(tmp_path / "ov_cache"), "INFERENCE_PRECISION_HINT": "f16",
         "GPU_ENABLE_LARGE_ALLOCATIONS": "YES"},
    )]
    assert provider == f"{OPENVINO_EP}(GPU)"
    assert session.provider == provider and not session.fell_back
    assert session.get_providers() == [OPENVINO_EP]
    [image] = session.get_inputs()
    assert (image.name, image.shape, image.type) == ("images", [None, 3, 640, 640], "tensor(float)")
    assert [(o.name, o.type) for o in session.get_outputs()] == [("boxes", "tensor(float)"), ("scores", "tensor(uint8)")]

    first = session.run(None, {"images": np.ones((1, 3, 2, 2), np.float32)})
    second = session.run(["scores"], {"images": np.zeros((1, 3, 2, 2), np.float32)})
    # The caller owns the arrays: the next run must not overwrite the first result.
    assert [float(out[0, 0]) for out in first] == [12.0, 13.0]
    assert [float(out[0, 0]) for out in second] == [1.0]


def test_openvino_package_session_has_one_infer_request_per_thread(monkeypatch, tmp_path):
    _, openvino, session, _ = _gpu_session(monkeypatch, tmp_path, backend="openvino")
    feeds = {"images": np.ones((1, 3, 2, 2), np.float32)}
    with ThreadPoolExecutor(max_workers=3) as pool:
        barrier = threading.Barrier(3)

        def run() -> None:
            barrier.wait()
            session.run(None, feeds)
            session.run(None, feeds)

        for future in [pool.submit(run) for _ in range(3)]:
            future.result()
    assert len(openvino.requests) == 3


def test_openvino_package_compile_failure_uses_cpu_not_onnxruntime_openvino(monkeypatch, tmp_path, caplog):
    with caplog.at_level("WARNING", logger="keystone.ort_runtime"):
        env, openvino, session, provider = _gpu_session(monkeypatch, tmp_path, backend="openvino", fail=True)
    assert len(openvino.compiles) == 1
    # ONNX Runtime's OpenVINO provider would load the second GPU plugin next to the caption model.
    assert [call["providers"] for call in env.calls] == [[CPU_EP]]
    assert provider == CPU_EP
    assert session.fell_back and "could not compile" in session.fallback_reason
    assert any("aiport:yolox_m" in r.getMessage() and "Using CPU" in r.getMessage() for r in caplog.records)


def test_openvino_package_retries_without_large_allocations(monkeypatch, tmp_path):
    env, openvino, session, provider = _gpu_session(
        monkeypatch, tmp_path, backend="openvino", reject_large_allocations=True
    )
    assert ["GPU_ENABLE_LARGE_ALLOCATIONS" in config for _, _, config in openvino.compiles] == [True, False]
    assert env.calls == []
    assert provider == f"{OPENVINO_EP}(GPU)" and not session.fell_back


@pytest.mark.parametrize(("backend", "device"), [("onnxruntime", "GPU"), ("openvino", "CPU")])
def test_onnxruntime_openvino_provider_when_not_a_gpu_or_not_selected(monkeypatch, tmp_path, backend, device):
    env, openvino, _, provider = _gpu_session(monkeypatch, tmp_path, backend=backend, device=device)
    assert openvino.compiles == []
    assert [call["providers"] for call in env.calls] == [[OPENVINO_EP, CPU_EP]]
    assert provider == f"{OPENVINO_EP}({device})"


@pytest.mark.parametrize(
    ("ai_key", "vision_provider", "backend", "resolved"),
    [
        (True, "openvino", None, "openvino"),
        (True, "ollama", None, "onnxruntime"),
        (True, "openvino", "onnxruntime", "onnxruntime"),
        (True, "ollama", "OpenVINO", "openvino"),
        # An AI-Port-only instance starts no caption client, so auto keeps ONNX Runtime...
        (False, "openvino", None, "onnxruntime"),
        # ...and an explicit choice still wins.
        (False, "openvino", "openvino", "openvino"),
        (False, "ollama", "openvino", "openvino"),
    ],
)
def test_openvino_onnx_backend_follows_the_caption_provider(tmp_path, ai_key, vision_provider, backend, resolved):
    acceleration = "" if backend is None else f"acceleration:\n  openvino_onnx_backend: {backend}\n"
    device = "" if ai_key else "device:\n  enabled: false\naiport:\n  enabled: true\n"
    path = tmp_path / "config.yaml"
    path.write_text(
        f"controller:\n  host: 192.0.2.10\n{device}vision:\n  provider: {vision_provider}\n{acceleration}",
        encoding="utf-8",
    )
    assert load_config(path, use_env=False).acceleration.openvino_onnx_backend == resolved


def test_openvino_onnx_backend_rejects_unknown_values(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "controller:\n  host: 192.0.2.10\nacceleration:\n  openvino_onnx_backend: tensorrt\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="openvino_onnx_backend"):
        load_config(path, use_env=False)


@pytest.mark.parametrize("device", ["AUTO:GPU,CPU", "CPU"])
def test_create_onnx_session_avoids_openvino_after_probe_crash(monkeypatch, device):
    env = _install_fake_ort(monkeypatch)
    monkeypatch.setattr(
        ort_runtime,
        "probe_openvino_status",
        lambda: ort_runtime.OpenVinoProbeResult(
            None, error="OpenVINO device probe crashed (SIGABRT)", crashed=True
        ),
    )
    session, provider = create_onnx_session(
        "model.onnx",
        acceleration=AccelerationConfig(provider="auto", openvino_device=device),
        label=f"test:ov-probe-crash:{device}",
    )
    assert provider == CPU_EP
    assert [call["providers"] for call in env.calls] == [[CPU_EP]]
    assert session.fell_back is True
    assert session.requested_provider == f"{OPENVINO_EP}({device})"
    assert session.fallback_reason and "SIGABRT" in session.fallback_reason


@pytest.mark.parametrize("require_finite", [False, True])
@pytest.mark.parametrize("value", [42.0, np.nan])
def test_openvino_ort_runtime_cpu_switch_is_reported(monkeypatch, require_finite, value):
    env = _install_fake_ort(monkeypatch)
    session, provider = create_onnx_session(
        "model.onnx", label="test:ov-runtime-switch", openvino_require_finite=require_finite,
    )
    assert provider.startswith(OPENVINO_EP)

    def run_on_cpu(*_args):
        session.wrapped.get_providers = lambda: [CPU_EP]
        return [np.array([value])]

    monkeypatch.setattr(session.wrapped, "run", run_on_cpu)
    fails = require_finite and np.isnan(value)
    for _ in range(2):
        if fails:
            with pytest.raises(ValueError, match="non-finite inference output on CPU"):
                session.run(None, {})
        else:
            np.testing.assert_equal(session.run(None, {})[0], [value])
    report = ort_runtime.inference_health()[session.label]
    assert report["provider"] == CPU_EP and report["fellBack"]
    assert report["requestedProvider"] == f"{OPENVINO_EP}(AUTO:GPU,CPU)"
    assert "switched to CPU during inference" in report["fallbackReason"]
    assert report["failures"] == (2 if fails else 0)
    assert len(env.calls) == 1


def test_openvino_default_policy_accepts_nonfinite_logits(monkeypatch):
    env = _install_fake_ort(monkeypatch)
    logits = np.array([1.0, -np.inf])
    monkeypatch.setattr(env.module.InferenceSession, "run", lambda *_: [logits])
    session, provider = create_onnx_session("decoder.onnx", label="test:decoder")
    assert provider.startswith(OPENVINO_EP)
    assert session.run(None, {})[0] is logits
    assert session.provider == provider and not session.fell_back
    assert len(env.calls) == 1 and session.failures == 0


@pytest.mark.parametrize("encoder", ["vision", "text"])
def test_openvino_clip_retries_real_input_and_reuses_cpu_session(monkeypatch, tmp_path, encoder):
    env = _install_fake_ort(monkeypatch)
    probe = ort_runtime.OpenVinoProbeResult((("GPU", "Test GPU"),))
    monkeypatch.setattr(ort_runtime, "probe_openvino_status", lambda: probe)
    input_name = "pixel_values" if encoder == "vision" else "input_ids"
    output_names = ["image_embeds" if encoder == "vision" else "text_embeds"]
    feeds = {input_name: np.ones((1, 3)) if encoder == "vision" else np.array([[7, 8]])}
    calls = []

    def run(raw, outputs, inputs):
        provider = raw.get_providers()[0]
        calls.append((provider, outputs, inputs))
        value = np.inf if provider == OPENVINO_EP and inputs is feeds else 1.0
        return [np.full((1, CLIP_DIM), value, dtype=np.float32)]

    monkeypatch.setattr(env.module.InferenceSession, "run", run)
    monkeypatch.setattr(
        env.module.InferenceSession, "get_inputs",
        lambda _: [types.SimpleNamespace(name=input_name, type="tensor(int64)", shape=["batch", "sequence"])],
    )
    clip = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(tmp_path)),
        acceleration=AccelerationConfig(provider="openvino", openvino_device="AUTO:GPU,CPU"),
    )
    session, provider = clip._load_clip_session(tmp_path / "clip.onnx", encoder=encoder)
    assert provider == f"{OPENVINO_EP}(GPU)"
    assert len(env.calls) == 1
    assert calls[0][1] is None  # startup probe

    for _ in range(2):
        np.testing.assert_equal(session.run(output_names, feeds)[0], np.ones((1, CLIP_DIM)))

    assert [provider for provider, _, _ in calls] == [OPENVINO_EP, OPENVINO_EP, CPU_EP, CPU_EP]
    assert all(names is output_names and inputs is feeds for _, names, inputs in calls[1:])
    assert [call["providers"] for call in env.calls] == [[OPENVINO_EP, CPU_EP], [CPU_EP]]
    assert env.calls[0]["path"] == env.calls[1]["path"]
    report = ort_runtime.inference_health()[session.label]
    assert report["provider"] == CPU_EP and report["fellBack"]
    assert report["requestedProvider"] == f"{OPENVINO_EP}(AUTO:GPU,CPU)"
    assert report["fallbackReason"] == "Inference failed: non-finite inference output"
    assert report["runs"] == 3 and report["failures"] == 0

    # Only CUDA and MIGraphX sessions go back to the GPU after a cooldown.
    monkeypatch.setattr(ort_runtime, "_monotonic", lambda: 1e9)
    session.run(output_names, feeds)
    assert len(env.calls) == 2 and session.provider == CPU_EP


@pytest.mark.parametrize("failure", ["nonfinite", "exception"])
def test_openvino_clip_cpu_retry_failure_is_tracked(monkeypatch, failure):
    env = _install_fake_ort(monkeypatch)
    cpu_outputs = iter([np.inf, 42.0])

    def run(raw, *_args):
        if raw.get_providers()[0] == OPENVINO_EP:
            return [np.array([np.nan])]
        value = next(cpu_outputs)
        if value == np.inf and failure == "exception":
            raise RuntimeError("CPU inference failed")
        return [np.array([value])]

    monkeypatch.setattr(env.module.InferenceSession, "run", run)
    session, _ = create_onnx_session(
        "clip.onnx", label="test:clip-cpu-error", openvino_require_finite=True,
    )
    error = ValueError if failure == "nonfinite" else RuntimeError
    message = "non-finite inference output on CPU" if failure == "nonfinite" else "CPU inference failed"
    with pytest.raises(error, match=message):
        session.run(None, {})
    report = ort_runtime.inference_health()[session.label]
    assert report["provider"] == CPU_EP and report["fellBack"]
    assert report["runs"] == report["failures"] == report["consecutiveFailures"] == 1
    assert report["lastError"] == f"{error.__name__}: {message}"
    assert report["lastSuccessAt"] is None
    assert report["fallbackReason"] == "Inference failed: non-finite inference output"

    assert session.run(None, {})[0].item() == 42.0
    assert len(env.calls) == 2
    report = ort_runtime.inference_health()[session.label]
    assert report["runs"] == 2 and report["failures"] == 1 and report["consecutiveFailures"] == 0


def test_openvino_clip_concurrent_nonfinite_runs_share_cpu_session(monkeypatch):
    env = _install_fake_ort(monkeypatch)
    barrier = threading.Barrier(2)
    retry_inputs = []

    def run(raw, _outputs, feeds):
        if raw.get_providers()[0] == OPENVINO_EP:
            barrier.wait(timeout=5)
            return [np.array([np.nan])]
        retry_inputs.append(feeds["image"])
        return [np.array([feeds["image"]])]

    monkeypatch.setattr(env.module.InferenceSession, "run", run)
    session, _ = create_onnx_session(
        "clip.onnx", label="test:clip-concurrent", openvino_require_finite=True,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(session.run, None, {"image": image}) for image in (1, 2)]
        assert [future.result(timeout=5)[0].item() for future in futures] == [1, 2]
    assert len(env.calls) == 2 and sorted(retry_inputs) == [1, 2]
    assert session.provider == CPU_EP and session.runs == 2 and session.failures == 0


def test_openvino_clip_retries_inflight_result_after_ort_switch(monkeypatch):
    env = _install_fake_ort(monkeypatch)
    started = threading.Event()
    switched = threading.Event()
    attempts = []

    def run(raw, _outputs, feeds):
        provider = raw.get_providers()[0]
        image = feeds["image"]
        attempts.append((image, provider))
        if image == 1 and provider == OPENVINO_EP:
            started.set()
            assert switched.wait(timeout=5)
            return [np.array([np.nan])]
        raw.get_providers = lambda: [CPU_EP]
        return [np.array([image])]

    monkeypatch.setattr(env.module.InferenceSession, "run", run)
    session, _ = create_onnx_session("clip.onnx", openvino_require_finite=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(session.run, None, {"image": 1})
        try:
            assert started.wait(timeout=5)
            assert session.run(None, {"image": 2})[0].item() == 2
        finally:
            switched.set()
        assert first.result(timeout=5)[0].item() == 1
    assert attempts == [(1, OPENVINO_EP), (2, OPENVINO_EP), (1, CPU_EP)]
    assert len(env.calls) == 1
    assert session.provider == CPU_EP and session.failures == 0


def test_openvino_clip_device_loss_still_reaches_watchdog(monkeypatch):
    env = _install_fake_ort(monkeypatch)
    reports = []

    def run(*_args):
        raise RuntimeError("CL_OUT_OF_RESOURCES")

    monkeypatch.setattr(env.module.InferenceSession, "run", run)
    monkeypatch.setattr(ort_runtime.GPU_WATCHDOG, "report", lambda *args: reports.append(args))
    session, provider = create_onnx_session(
        "clip.onnx", label="test:clip-device-loss", openvino_require_finite=True,
    )
    with pytest.raises(RuntimeError, match="CL_OUT_OF_RESOURCES"):
        session.run(None, {})
    assert reports == [(session.label, provider, "RuntimeError: CL_OUT_OF_RESOURCES")]
    assert len(env.calls) == 1
    assert session.failures == 1
    assert session.provider == provider and not session.fell_back


def test_clip_embedder_openvino_device_clears_after_runtime_cpu_fallback(monkeypatch, tmp_path):
    from keystone.config import EmbeddingsConfig
    from keystone.embedder import ClipOnnxEmbedder

    env = _install_fake_ort(monkeypatch)
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(tmp_path)),
        acceleration=AccelerationConfig(provider="openvino", openvino_device="GPU"),
    )
    session, provider = create_onnx_session(
        "vision.onnx",
        acceleration=emb.acceleration,
        label="clip:vision-fallback-status",
    )
    assert provider == f"{OPENVINO_EP}(GPU)"
    emb._vision_sess = session
    assert emb.status()["openvinoDevice"] == "GPU"

    def run_on_cpu(*_args):
        session.wrapped.get_providers = lambda: [CPU_EP]
        return [np.ones((1, 768), dtype=np.float32)]

    monkeypatch.setattr(session.wrapped, "run", run_on_cpu)
    session.run(None, {})
    assert emb.status()["provider"] == CPU_EP
    assert emb.status()["openvinoDevice"] is None
    assert len(env.calls) == 1


# ---------------------------------------------------------------------------
# Subsystem wiring: CLIP, YOLOX, Face, LPR, Enhancer, Whisper STT, App status
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "ep", "expected"),
    [
        ("auto", OPENVINO_EP, "OpenVINOExecutionProvider(AUTO:GPU)"),
        ("cuda", CUDA_EP, CUDA_EP),
        ("migraphx", MIGRAPHX_EP, MIGRAPHX_EP),
    ],
)
async def test_clip_embedder_provider_status_and_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, ep: str, expected: str
):
    class _FakeTok:
        @classmethod
        def from_file(cls, _path: str) -> _FakeTok:
            return cls()

        def no_padding(self) -> None:
            pass

        def enable_truncation(self, _n: int) -> None:
            pass

        def encode(self, _text: str) -> Any:
            return types.SimpleNamespace(ids=[1, 2, 3])

    vision_batches: list[int] = []

    def _clip_delegate(path: str) -> Any:
        is_text = Path(path).name.startswith("text_model")

        class _Del:
            def get_inputs(self) -> list[Any]:
                return (
                    [types.SimpleNamespace(name="input_ids", type="tensor(int64)", shape=["batch", "sequence"])]
                    if is_text
                    else [types.SimpleNamespace(name="pixel_values", shape=["batch", 3, 224, 224])]
                )

            def get_outputs(self) -> list[Any]:
                return [types.SimpleNamespace(name="text_embeds" if is_text else "image_embeds")]

            def run(self, _outputs: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
                if is_text:
                    vec = np.ones((1, CLIP_DIM), dtype=np.float32)
                    return [vec]
                n = feeds["pixel_values"].shape[0]
                vision_batches.append(n)
                return [np.ones((n, CLIP_DIM), dtype=np.float32)]

        return _Del()

    _install_fake_ort(
        monkeypatch,
        available_providers=[ep, CPU_EP],
        session_factory=_clip_delegate,
    )
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_FakeTok))

    model_dir = tmp_path / "clip"
    for rel in clip_model_files("fp32"):
        p = model_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    accel = AccelerationConfig(
        provider=mode,
        openvino_device="AUTO:GPU,CPU",
        openvino_cache_dir=str(tmp_path / "ov"),
    )
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), lazy_text_model=True),
        acceleration=accel,
    )
    await emb.prepare()
    st = emb.status()
    assert st["provider"] == expected
    assert st["openvinoDevice"] == ("AUTO:GPU" if ep == OPENVINO_EP else None)
    assert st["textProvider"] == "unloaded"

    vision_batches.clear()
    assert len(await emb.embed_images_batch([_make_jpeg()] * 3)) == 3
    # MIGraphX compiles a program per input shape, so it embeds one image at a time
    assert vision_batches == ([1, 1, 1] if ep == MIGRAPHX_EP else [3])

    await emb.embed_text("red car")
    # Text inputs vary in length, so the text encoder stays off MIGraphX
    assert emb.status()["textProvider"] == (CPU_EP if ep == MIGRAPHX_EP else expected)
    await emb.close()
    assert emb.status()["provider"] == "unloaded"
    assert emb.status()["openvinoDevice"] is None


async def test_yolox_provider_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env = _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CPU_EP])
    yolox_dir = tmp_path / "yolox"
    yolox_dir.mkdir()
    (yolox_dir / "yolox_tiny.onnx").write_bytes(b"stub")
    accel = AccelerationConfig(
        provider="auto", openvino_device="GPU", openvino_cache_dir=str(tmp_path / "ov")
    )
    det = YoloxDetector(
        model_dir=yolox_dir,
        variant="yolox_tiny",
        auto_download=False,
        acceleration=accel,
    )
    await det.prepare()
    assert det.active_provider == "OpenVINOExecutionProvider(GPU)"
    assert env.calls[-1]["providers"] == [OPENVINO_EP, CPU_EP]

    env.available_providers = [MIGRAPHX_EP, CPU_EP]
    det = YoloxDetector(
        model_dir=yolox_dir,
        variant="yolox_tiny",
        auto_download=False,
        acceleration=AccelerationConfig(provider="migraphx"),
    )
    await det.prepare()
    assert det.active_provider == MIGRAPHX_EP
    assert env.calls[-1]["providers"] == [MIGRAPHX_EP, CPU_EP]

    env.available_providers = [CUDA_EP, CPU_EP]
    det = YoloxDetector(
        model_dir=yolox_dir,
        variant="yolox_tiny",
        auto_download=False,
        acceleration=AccelerationConfig(provider="cuda"),
    )
    await det.prepare()
    assert det.active_provider == CUDA_EP
    assert env.calls[-1]["providers"] == [CUDA_EP, CPU_EP]


@pytest.mark.parametrize(
    ("provider", "quantization", "cuda_encoder", "expected"),
    [
        ("auto", "int8", False, OPENVINO_EP),
        ("auto", "fp32", True, OPENVINO_EP),
        ("openvino", "fp32", True, OPENVINO_EP),
        ("cuda", "fp32", False, CPU_EP),
        ("cuda", "fp32", True, CUDA_EP),
        ("cuda", "int8", True, CPU_EP),
        ("cuda", "fp16", True, CPU_EP),
        ("cpu", "fp32", True, CPU_EP),
    ],
)
async def test_whisper_encoder_provider_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider: str,
    quantization: str,
    cuda_encoder: bool,
    expected: str,
):
    class _FakeWhisperTok:
        _vocab = {
            "<|endoftext|>": 50257,
            "<|startoftranscript|>": 50258,
            "<|transcribe|>": 50359,
            "<|translate|>": 50358,
            "<|notimestamps|>": 50363,
            "<|0.00|>": 50364,
            "<|nospeech|>": 50362,
            "<|startofprev|>": 50361,
            "<|startoflm|>": 50360,
        }

        @classmethod
        def from_file(cls, _path: str) -> _FakeWhisperTok:
            return cls()

        def token_to_id(self, text: str) -> int | None:
            return self._vocab.get(text)

    def _stt_delegate(path: str) -> Any:
        is_dec = "decoder" in Path(path).name

        class _Del:
            def get_inputs(self) -> list[Any]:
                if is_dec:
                    return [
                        types.SimpleNamespace(name="input_ids", shape=[1, 1]),
                        types.SimpleNamespace(
                            name="past_key_values.0.decoder.key", shape=[1, 6, 0, 64]
                        ),
                    ]
                return [types.SimpleNamespace(name="input_features", shape=[1, 80, 3000])]

            def get_outputs(self) -> list[Any]:
                return [types.SimpleNamespace(name="logits", shape=[1, 1, 51865])]

            def run(self, _outputs: Any, _feeds: dict[str, Any]) -> list[np.ndarray]:
                return [np.ones((1, 1500, 512), dtype=np.float32)]

        return _Del()

    stt_env = _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, CUDA_EP, CPU_EP],
        session_factory=_stt_delegate,
    )
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_FakeWhisperTok))
    stt_dir = tmp_path / "whisper"
    enc_rel, dec_rel = whisper_model_files(quantization)
    for rel in (enc_rel, dec_rel, "tokenizer.json"):
        p = stt_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")
    (stt_dir / "generation_config.json").write_text(
        json.dumps({"lang_to_id": {"<|en|>": 50259}}), encoding="utf-8"
    )
    stt = WhisperOnnxTranscriber(
        SttConfig(
            enabled=True, model_dir=str(stt_dir), auto_download=False,
            quantization=quantization, cuda_encoder=cuda_encoder,
        ),
        acceleration=AccelerationConfig(provider=provider, openvino_device="GPU"),
    )
    await stt.prepare()
    assert stt.status()["encoderProvider"] == (
        f"{OPENVINO_EP}(GPU)" if expected == OPENVINO_EP else expected
    )
    assert stt.status()["decoderProvider"] == CPU_EP
    assert [call["providers"] for call in stt_env.calls] == [
        [CPU_EP] if expected == CPU_EP else [expected, CPU_EP],
        [CPU_EP],
    ]
    assert ("stt.cuda_encoder requires" in caplog.text) is (
        cuda_encoder and expected != CUDA_EP
    )
    assert "OpenVINO GPU can reject" not in caplog.text
    if expected == CUDA_EP:
        def fail_run(*_args: Any) -> None:
            raise RuntimeError("CUDA encoder inference failed")

        monkeypatch.setattr(stt._encoder.wrapped, "run", fail_run)
        (hidden,) = stt._encoder.run(
            ["last_hidden_state"], {"input_features": np.zeros((1, 80, 3000), dtype=np.float32)}
        )
        assert hidden.shape == (1, 1500, 512)
        assert stt.status()["encoderProvider"] == stt.status()["decoderProvider"] == CPU_EP
        assert stt_env.calls[-1]["providers"] == [CPU_EP]
        assert stt_env.calls[-1]["path"] == str(stt_dir / enc_rel)


@pytest.mark.parametrize(
    ("mode", "ep", "expected"),
    [
        ("auto", OPENVINO_EP, "OpenVINOExecutionProvider(GPU)"),
        ("cuda", CUDA_EP, CUDA_EP),
        ("migraphx", MIGRAPHX_EP, MIGRAPHX_EP),
    ],
)
async def test_face_enhancer_and_lpr_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, ep: str, expected: str
):
    accel = AccelerationConfig(
        provider=mode, openvino_device="GPU", openvino_cache_dir=str(tmp_path / "ov")
    )

    def _face_delegate(path: str) -> Any:
        is_det = "det_" in Path(path).name

        class _Del:
            def get_inputs(self) -> list[Any]:
                return [
                    types.SimpleNamespace(
                        name="input",
                        shape=[1, 3, 640, 640] if is_det else [1, 3, 112, 112],
                    )
                ]

            def get_outputs(self) -> list[Any]:
                n = 9 if is_det else 1
                return [types.SimpleNamespace(name=f"out{i}", shape=[1, 512]) for i in range(n)]

        return _Del()

    _install_fake_ort(
        monkeypatch, available_providers=[ep, CPU_EP], session_factory=_face_delegate
    )
    monkeypatch.setattr(
        "keystone.face.ensure_face_model",
        lambda spec, model_dir, *, auto_download: model_dir / spec.filename,
    )
    face_rec = FaceRecognizer(
        FacesConfig(
            enabled=True,
            model_dir=str(tmp_path / "face_models"),
            gallery_dir=str(tmp_path / "gallery"),
            detector=next(iter(DETECTOR_MODELS)),
            recognizer=next(iter(RECOGNIZER_MODELS)),
        ),
        acceleration=accel,
    )
    await face_rec.prepare()
    assert face_rec.status()["detectorProvider"] == expected
    assert face_rec.status()["recognizerProvider"] == expected

    # FaceEnhancer
    def _enh_delegate(_path: str) -> Any:
        class _Del:
            def get_inputs(self) -> list[Any]:
                return [types.SimpleNamespace(name="input", shape=[1, 3, GFPGAN_SIZE, GFPGAN_SIZE])]

            def get_outputs(self) -> list[Any]:
                return [types.SimpleNamespace(name="out", shape=[1, 3, GFPGAN_SIZE, GFPGAN_SIZE])]

        return _Del()

    _install_fake_ort(
        monkeypatch, available_providers=[ep, CPU_EP], session_factory=_enh_delegate
    )
    monkeypatch.setattr(
        "keystone.enhancer.ensure_enhance_model",
        lambda spec, model_dir, *, auto_download: model_dir / spec.filename,
    )
    enh = FaceEnhancer(
        EnhanceConfig(enabled=True, backend="gfpgan", model_dir=str(tmp_path / "gfpgan")),
        acceleration=accel,
    )
    await enh.prepare()
    assert enh.status()["provider"] == expected
    enh.unload()
    assert enh.status()["provider"] == "unloaded"

    # LicensePlateRecognizer
    _install_fake_ort(monkeypatch, available_providers=[ep, CPU_EP])
    det_spec = PLATE_DETECTORS["yolox_tiny"]
    ocr_spec = PLATE_OCR_MODELS["cct_s_v2"]
    monkeypatch.setattr(
        "keystone.lpr.ensure_lpr_model",
        lambda spec, model_dir, *, auto_download, downloader=None: model_dir / spec.filename,
    )
    monkeypatch.setattr(
        "keystone.lpr._sha256_file",
        lambda p: det_spec.sha256 if p.name == det_spec.filename else ocr_spec.sha256,
    )
    lpr = LicensePlateRecognizer(
        LprConfig(enabled=True, model_dir=str(tmp_path / "lpr")),
        acceleration=accel,
    )
    await lpr.prepare()
    assert lpr.status()["detectorProvider"] == expected
    # OCR batches a varying number of plates, so it stays off MIGraphX
    assert lpr.status()["ocrProvider"] == (CPU_EP if ep == MIGRAPHX_EP else expected)


@pytest.mark.parametrize("enabled", [True, False])
async def test_runtime_status_includes_acceleration_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
):
    monkeypatch.setattr(ort_runtime, "_REGISTRY", {})
    _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CUDA_EP, CPU_EP])
    probe_calls = 0

    def fake_probe():
        nonlocal probe_calls
        probe_calls += 1
        return ort_runtime.OpenVinoProbeResult((("CPU", "Intel CPU"),))

    monkeypatch.setattr(ort_runtime, "probe_openvino_status", fake_probe)
    monkeypatch.setattr("keystone.acceleration.probe_openvino_status", fake_probe)
    monkeypatch.setattr(sys, "platform", "linux")
    node = hw_probe.RenderNode("/dev/dri/renderD129", True, 104, "0x8086", "0x4680")
    monkeypatch.setattr(hw_probe, "probe_render_nodes", lambda: (node,))
    monkeypatch.setattr(hw_probe, "probe_gpu_device_files", lambda: ("/dev/kfd", "/dev/nvidia0"))
    monkeypatch.setattr(hw_probe, "probe_video_decode", lambda *_: ("vaapi", node.path))
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.acceleration.enabled = enabled
    cfg.acceleration.provider = "auto"
    cfg.acceleration.openvino_device = "AUTO:NPU,GPU,CPU"
    cfg.acceleration.openvino_precision = "FP16"
    cfg.acceleration.ffmpeg_hwaccel = "auto"
    cfg.faces.enabled = True
    cfg.lpr.enabled = True
    cfg.enhance.enabled = True
    cfg.stt.enabled = True
    runtime = KeystoneRuntime(cfg)
    session, _ = create_onnx_session("clip.onnx", acceleration=cfg.acceleration, label="clip:vision")
    runtime.embedder._vision_sess = session
    async with TestClient(TestServer(create_status_app(runtime.get_status, list))) as client:
        response = await client.get("/api/status")
        assert response.status == 200
        status = await response.json()
    acc = status["acceleration"]
    assert acc["enabled"] is enabled
    assert acc["cudaAvailable"] is True
    assert acc["hardware"]["gpuDeviceFiles"] == ["/dev/kfd", "/dev/nvidia0"]
    assert acc["hardware"]["renderNodes"] == [{
        "path": node.path, "accessible": True, "gid": 104,
        "vendor": "Intel", "vendorId": "0x8086", "deviceId": "0x4680",
    }]
    if enabled:
        assert probe_calls > 0
        assert acc["openvinoDevices"] == [{"id": "CPU", "name": "Intel CPU"}]
        assert acc["hardware"]["videoDecode"] == {"ready": True, "backend": "vaapi", "device": node.path}
        assert "intel-opencl-icd" in acc["diagnostics"][0]
        assert acc["activeProviders"]["embeddingsVision"] == CPU_EP
        fallback = acc["fallbacks"]["clip:vision"]
        assert fallback["requestedProvider"] == f"{OPENVINO_EP}(AUTO:NPU,GPU,CPU)"
        assert "no accelerator matching" in fallback["reason"]
        assert status["inference"]["clip:vision"]["fellBack"] is True
    else:
        assert probe_calls == 0
        assert acc["openvinoDevices"] == []
        assert acc["hardware"]["videoDecode"] == {"ready": False, "backend": "software", "device": None}
        assert acc["diagnostics"] == []
        assert acc["activeProviders"]["embeddingsVision"] == CPU_EP
        assert acc["fallbacks"] == {}
        assert status["inference"]["clip:vision"]["fellBack"] is False
    assert acc["provider"] == "auto"
    assert acc["openvinoAvailable"] is True
    assert acc["openvinoDevice"] == "AUTO:NPU,GPU,CPU"
    assert acc["cacheDir"] == str(tmp_path.resolve() / "ov_cache")
    assert acc["precision"] == "FP16"
    assert acc["gpuLargeAllocations"] is True
    assert acc["coremlAvailable"] is False
    assert acc["coremlComputeUnits"] == "CPUAndNeuralEngine"
    assert acc["coremlModelFormat"] == "MLProgram"
    assert acc["coremlCacheDir"] == str(tmp_path.resolve() / "coreml_cache")
    assert acc["ffmpegHwaccel"] == "auto"
    assert acc["ffmpegDevice"] == "/dev/dri/renderD128"
    assert set(acc["activeProviders"]) >= {
        "embeddingsVision",
        "embeddingsText",
        "faceDetector",
        "faceRecognizer",
        "lprDetector",
        "lprOcr",
        "faceEnhancer",
        "sttEncoder",
        "sttDecoder",
    }


# ---------------------------------------------------------------------------
# Part 2: AI Port FFmpeg VA-API args & per-camera fallback
# ---------------------------------------------------------------------------


def test_probe_vaapi_device(tmp_path: Path):
    node = tmp_path / "renderD128"
    assert probe_vaapi_device(str(node)) is False
    assert probe_vaapi_device("") is False
    node.write_bytes(b"")
    assert probe_vaapi_device(str(node)) is True


def test_build_analyzer_ffmpeg_args_with_and_without_vaapi():
    sw = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        vaapi_device=None,
    )
    assert "-hwaccel" not in sw
    assert "-hwaccel_device" not in sw
    assert "-hwaccel_flags" not in sw

    hw = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        vaapi_device="/dev/dri/renderD128",
    )
    i_idx = hw.index("-i")
    assert hw[i_idx - 8 : i_idx] == [
        "-hwaccel",
        "vaapi",
        "-hwaccel_device",
        "/dev/dri/renderD128",
        "-hwaccel_output_format",
        "vaapi",
        "-hwaccel_flags",
        "+allow_profile_mismatch",
    ]
    vf = hw[hw.index("-vf") + 1]
    assert "scale_vaapi=w='trunc(min(iw,960)/2)*2':h=-2:format=nv12,hwdownload,format=nv12" in vf
    sw_vf = sw[sw.index("-vf") + 1]
    assert "scale_vaapi" not in sw_vf
    assert "scale=w='trunc(min(iw,960)/2)*2':h=-2" in sw_vf

    vt = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        hwaccel_backend="videotoolbox",
    )
    assert "-hwaccel_flags" not in vt
    vt_i = vt.index("-i")
    assert vt[vt_i - 4 : vt_i] == [
        "-hwaccel",
        "videotoolbox",
        "-hwaccel_output_format",
        "videotoolbox_vld",
    ]
    assert vt[vt.index("-vf") + 1] == (
        "fps=1.0,hwdownload,format=nv12,scale=w='trunc(min(iw,960)/2)*2':h=-2"
    )


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"snapshot_max_width": 1920, "snapshot_fd": 7},
        {"vaapi_device": "/dev/dri/renderD128"},
        {"hwaccel_backend": "videotoolbox"},
    ],
)
def test_analyzer_ffmpeg_caps_decoder_filter_and_encoder_threads(extra):
    args = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        **extra,
    )
    i_idx = args.index("-i")
    before_input = args[:i_idx]
    assert before_input[before_input.index("-threads") + 1] == "2"
    assert before_input[before_input.index("-filter_threads") + 1] == "1"
    assert before_input[before_input.index("-filter_complex_threads") + 1] == "1"
    # Each MJPEG output gets its own encoder thread cap right before its format.
    outputs = args[i_idx:]
    starts = [i for i, a in enumerate(outputs) if a == "-f"]
    assert len(starts) == (2 if "snapshot_fd" in extra else 1)
    for start in starts:
        assert outputs[start - 2 : start] == ["-threads", "1"]


@pytest.mark.parametrize(
    ("width", "height", "threads"),
    [(1280, 720, "2"), (1920, 1080, "2"), (1920, 1088, "2"), (2560, 1440, "4"), (3840, 2160, "4")],
)
def test_analyzer_ffmpeg_gives_streams_above_1080p_more_decoder_threads(width, height, threads):
    args = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        stream_width=width,
        stream_height=height,
    )
    before_input = args[: args.index("-i")]
    assert before_input[before_input.index("-threads") + 1] == threads


@pytest.mark.parametrize(
    "hwaccel", [{"vaapi_device": "/dev/dri/renderD128"}, {"hwaccel_backend": "videotoolbox"}]
)
def test_analyzer_ffmpeg_keeps_two_decoder_threads_with_hardware_decode(hwaccel):
    args = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        stream_width=3840,
        stream_height=2160,
        **hwaccel,
    )
    before_input = args[: args.index("-i")]
    assert before_input[before_input.index("-threads") + 1] == "2"


class _FakeDetector:
    active_provider = "CPUExecutionProvider"

    async def prepare(self) -> None:
        return None

    async def detect(
        self, _image_bytes: bytes, *, confidence_threshold: float | None = None
    ) -> list[Any]:
        return []


class _FakeStdout:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)

    async def read(self, _n: int = 65536) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        return b""


class _FakeProc:
    def __init__(
        self, chunks: list[bytes], returncode: int = 0, stderr: list[bytes] | None = None
    ) -> None:
        self.stdout = _FakeStdout(chunks)
        self.stderr = _FakeStdout(stderr or [])
        self.returncode: int | None = returncode

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    async def wait(self) -> int:
        return self.returncode or 0


@pytest.mark.parametrize(
    "stderr_line",
    [
        b"Failed to initialise VAAPI connection\n",
        b"No such filter: 'scale_vaapi'\n",
    ],
)
async def test_aiport_vaapi_auto_probing_and_zero_frame_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stderr_line: bytes,
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "auto"
    cfg.acceleration.ffmpeg_device = "/dev/dri/renderD128"
    cfg.resolve_defaults()

    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "vaapi_candidates", lambda _mode, _device: ("/dev/dri/renderD129",))
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, dev: dev == "/dev/dri/renderD129")
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_VAAPI", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(device_id="CAM_VAAPI", snapshots=SnapshotRingBuffer())
    svc._cameras["CAM_VAAPI"] = cam

    captured_cmds: list[tuple[str, ...]] = []
    frame = _make_jpeg()

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(args)
        if len(captured_cmds) == 1:
            return _FakeProc([], returncode=1, stderr=[stderr_line])
        # Second attempt (software fallback) produces 1 valid JPEG frame, then stops the loop
        svc._cameras.pop("CAM_VAAPI", None)
        return _FakeProc([frame], returncode=0)

    monkeypatch.setattr("keystone.aiport.asyncio.create_subprocess_exec", fake_exec)
    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)

    assert len(captured_cmds) == 2
    assert "-hwaccel" in captured_cmds[0]
    assert captured_cmds[0][captured_cmds[0].index("-hwaccel") + 1] == "vaapi"
    assert captured_cmds[0].index("-hwaccel") < captured_cmds[0].index("-i")
    assert captured_cmds[0][captured_cmds[0].index("-hwaccel_device") + 1] == "/dev/dri/renderD129"
    assert "scale_vaapi" in captured_cmds[0][captured_cmds[0].index("-filter_complex") + 1]
    assert "-hwaccel" not in captured_cmds[1]
    assert "scale_vaapi" not in captured_cmds[1][captured_cmds[1].index("-filter_complex") + 1]
    assert cam.hwaccel_disabled is True
    assert cam.hwaccel_backend is None
    assert "disabling VA-API" in caplog.text


async def test_aiport_vaapi_stays_disabled_when_probe_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "auto"
    cfg.resolve_defaults()

    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "vaapi_candidates", lambda _mode, device: (device,))
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _dev: False)
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_NO_DRI", stream_url="rtsp://127.0.0.1/s1")
    assert await svc._analyzer_hwaccel(cam) == (None, None)


@pytest.mark.parametrize(
    ("platform", "mode"),
    [("linux", "auto"), ("linux", "vaapi"), ("darwin", "auto"), ("darwin", "videotoolbox")],
)
async def test_aiport_acceleration_disabled_skips_decode_probes(tmp_path, monkeypatch, platform, mode):
    def unexpected_probe(*_args):
        pytest.fail("Probed a hardware decoder while acceleration was disabled")

    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration = AccelerationConfig(enabled=False, ffmpeg_hwaccel=mode)
    monkeypatch.setattr(aiport_mod.sys, "platform", platform)
    monkeypatch.setattr(aiport_mod, "probe_video_decode", unexpected_probe)
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_CPU", stream_url="rtsp://127.0.0.1/s1")
    assert await svc._analyzer_hwaccel(cam) == (None, None)


async def test_aiport_vaapi_preserved_after_successful_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "vaapi"
    cfg.resolve_defaults()
    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _device: True)

    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_OK", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(device_id="CAM_OK", snapshots=SnapshotRingBuffer())
    svc._cameras["CAM_OK"] = cam

    captured_cmds: list[tuple[str, ...]] = []
    frame = _make_jpeg()

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(args)
        if len(captured_cmds) == 1:
            return _FakeProc([frame], returncode=0)
        svc._cameras.pop("CAM_OK", None)
        return _FakeProc([frame], returncode=0)

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("keystone.aiport.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("keystone.aiport.asyncio.sleep", fast_sleep)
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)

    assert len(captured_cmds) == 2
    assert "-hwaccel" in captured_cmds[0]
    assert "-hwaccel" in captured_cmds[1]
    assert cam.hwaccel_disabled is False
    assert cam.frames_analyzed == 1


async def test_aiport_vaapi_exception_with_zero_frames_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "vaapi"
    cfg.resolve_defaults()
    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _device: True)

    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_EXC", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(device_id="CAM_EXC", snapshots=SnapshotRingBuffer())
    svc._cameras["CAM_EXC"] = cam

    captured_cmds: list[tuple[str, ...]] = []
    frame = _make_jpeg()

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(args)
        if len(captured_cmds) == 1:
            raise OSError("vaapi init failed")
        svc._cameras.pop("CAM_EXC", None)
        return _FakeProc([frame], returncode=0)

    monkeypatch.setattr("keystone.aiport.asyncio.create_subprocess_exec", fake_exec)
    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)

    assert len(captured_cmds) == 2
    assert "-hwaccel" in captured_cmds[0]
    assert "-hwaccel" not in captured_cmds[1]
    assert cam.hwaccel_disabled is True
    assert "disabling VA-API" in caplog.text


@pytest.mark.parametrize("provider", [OPENVINO_EP, COREML_EP])
@pytest.mark.parametrize("failure_mode", ["non_finite", "exception"])
def test_clip_embedder_falls_back_to_cpu_when_hardware_outputs_non_finite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider: str,
    failure_mode: str,
) -> None:
    import numpy as np

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name
            self.type = "tensor(int64)"
            self.shape = ["batch", "sequence"]

    class _FakeSess:
        def __init__(self, name: str, finite: bool) -> None:
            self._name = name
            self._finite = finite

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput(self._name)]

        def run(self, _out: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            if not self._finite and failure_mode == "exception":
                raise RuntimeError("device sanity check crashed")
            val = 1.0 if self._finite else float("nan")
            return [np.full((1, 768), val, dtype=np.float32)]

    calls: list[tuple[str, bool]] = []
    failed_refs: dict[str, tuple[weakref.ReferenceType[Any], weakref.ReferenceType[Any]]] = {}
    released_before_cpu: dict[str, tuple[bool, bool]] = {}

    def fake_create(
        _path: Any,
        *,
        threads: int = 1,
        acceleration: Any = None,
        allow_openvino: bool = True,
        allow_cuda: bool = False,
        allow_migraphx: bool = False,
        openvino_require_finite: bool = False,
        label: str = "",
        graph_cache_dir: Path | None = None,
        allow_spinning: bool = True,
        npu_graph: Any = None,
    ) -> tuple[ort_runtime.GuardedSession, str]:
        assert graph_cache_dir is None and allow_spinning
        calls.append((label, allow_openvino))
        if not allow_openvino and label in failed_refs:
            guarded_ref, raw_ref = failed_refs[label]
            released_before_cpu[label] = (guarded_ref() is None, raw_ref() is None)
        in_name = "pixel_values" if "vision" in label else "input_ids"
        active = provider if allow_openvino else CPU_EP
        session = _FakeSess(in_name, finite=not allow_openvino)
        if active == OPENVINO_EP:
            assert openvino_require_finite

            def unexpected_runtime_fallback():
                pytest.fail("Startup should use the CLIP probe fallback")

            guarded = ort_runtime.GuardedSession(
                session, label=label, provider=active, openvino_require_finite=True,
                cpu_fallback=unexpected_runtime_fallback,
            )
        else:
            guarded = ort_runtime.guard_session(session, label=label, provider=active)
        if allow_openvino:
            failed_refs[label] = (weakref.ref(guarded), weakref.ref(session))
        return guarded, active

    class _FakeTokenizer:
        def no_padding(self) -> None:
            pass

        def enable_truncation(self, _n: int) -> None:
            pass

    model_dir = tmp_path / "clip"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}")
    (model_dir / "onnx" / "vision_model_int8.onnx").write_bytes(b"v")
    (model_dir / "onnx" / "text_model_int8.onnx").write_bytes(b"t")

    monkeypatch.setattr("keystone.embedder.create_onnx_session", fake_create)
    monkeypatch.setattr("tokenizers.Tokenizer.from_file", staticmethod(lambda _p: _FakeTokenizer()))

    from keystone.config import EmbeddingsConfig
    from keystone.embedder import ClipOnnxEmbedder

    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(
            model_dir=str(model_dir),
            quantization="int8",
            lazy_text_model=False,
            auto_download=False,
        ),
        acceleration=AccelerationConfig(provider="openvino", openvino_device="GPU"),
    )
    with caplog.at_level(logging.WARNING):
        emb._ensure_and_load_sync()

    assert calls == [
        ("clip:vision", True),
        ("clip:vision", False),
        ("clip:text", True),
        ("clip:text", False),
    ]
    assert released_before_cpu == {
        "clip:vision": (True, True),
        "clip:text": (True, True),
    }
    assert emb.active_provider == "CPUExecutionProvider"
    assert emb.text_active_provider == "CPUExecutionProvider"
    assert emb._openvino_device is None
    assert emb._vision_sess.fell_back and emb._text_sess.fell_back
    expected_reason = (
        "CLIP sanity check produced non-finite output."
        if failure_mode == "non_finite"
        else "CLIP sanity check failed: device sanity check crashed"
    )
    assert emb._vision_sess.fallback_reason == expected_reason
    assert emb._vision_sess.requested_provider == provider
    assert (
        "produced non-finite output" if failure_mode == "non_finite" else "sanity check failed"
    ) in caplog.text


@pytest.mark.parametrize(
    ("system", "machine", "mode", "allowed", "expected"),
    [
        ("darwin", "arm64", "auto", True, COREML_EP),
        ("darwin", "x86_64", "auto", True, CPU_EP),
        ("darwin", "arm64", "coreml", True, COREML_EP),
        ("darwin", "arm64", "coreml", False, CPU_EP),
        ("darwin", "arm64", "cpu", True, CPU_EP),
        ("linux", "arm64", "coreml", True, CPU_EP),
    ],
)
def test_coreml_provider_selection(monkeypatch, system, machine, mode, allowed, expected):
    env = _FakeOrtEnv(available_providers=[COREML_EP, CPU_EP])
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    monkeypatch.setattr(ort_runtime.sys, "platform", system)
    monkeypatch.setattr(ort_runtime.platform, "machine", lambda: machine)
    session, provider = create_onnx_session(
        "model.onnx", acceleration=AccelerationConfig(provider=mode), allow_coreml=allowed
    )
    assert provider == expected
    assert coreml_available() is (system == "darwin")
    assert session.get_providers()[0] == expected
    assert bool(env.calls[0].get("fallbackDisabled")) is (expected == COREML_EP)


def test_cuda_selection_and_provider_options(monkeypatch):
    env = _install_fake_ort(monkeypatch, available_providers=[CUDA_EP, CPU_EP])
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "cuda")
    monkeypatch.setenv("KEYSTONE_ACCEL_CPU_MODELS", "clip:text")
    acc = load_config().acceleration

    session, provider = create_onnx_session(
        "vision.onnx", acceleration=acc, allow_cuda=True, label="clip:vision"
    )
    assert provider == CUDA_EP
    assert session.get_providers() == [CUDA_EP, CPU_EP]
    call = env.calls[-1]
    assert call["providers"] == [CUDA_EP, CPU_EP]
    assert call["provider_options"] == [
        {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        },
        {},
    ]
    assert call["fallbackDisabled"] is True

    _, override = create_onnx_session(
        "text.onnx", acceleration=acc, allow_cuda=True, label="clip:text"
    )
    _, default = create_onnx_session("decoder.onnx", acceleration=acc)
    assert override == default == CPU_EP
    for mode in ("auto", "cpu"):
        _, provider = create_onnx_session(
            "vision.onnx", acceleration=AccelerationConfig(provider=mode), allow_cuda=True
        )
        assert provider == CPU_EP
    assert all(call["providers"] == [CPU_EP] for call in env.calls[1:])


def test_migraphx_selection_options_and_cache(monkeypatch, tmp_path):
    env = _install_fake_ort(monkeypatch, available_providers=[MIGRAPHX_EP, CPU_EP])
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "migraphx")
    acc = load_config().acceleration
    assert acc.migraphx_precision == "FP32"
    assert acc.migraphx_cache_dir == str(tmp_path.resolve() / "migraphx_cache")

    session, provider = create_onnx_session(
        "vision.onnx", acceleration=acc, allow_migraphx=True, label="clip:vision"
    )
    assert provider == MIGRAPHX_EP
    assert session.get_providers() == [MIGRAPHX_EP, CPU_EP]
    call = env.calls[-1]
    assert call["providers"] == [MIGRAPHX_EP, CPU_EP]
    fp32_cache = tmp_path.resolve() / "migraphx_cache" / "fp32"
    assert call["provider_options"] == [
        {"migraphx_fp16_enable": "0", "migraphx_model_cache_dir": str(fp32_cache)},
        {},
    ]
    assert call["fallbackDisabled"] is True
    assert fp32_cache.is_dir()

    # Compiled programs don't record their precision, so each one gets its own cache.
    monkeypatch.setenv("KEYSTONE_ACCEL_MIGRAPHX_PRECISION", "fp16")
    monkeypatch.setenv("KEYSTONE_ACCEL_MIGRAPHX_CACHE_DIR", str(tmp_path / "override"))
    acc = load_config().acceleration
    assert acc.migraphx_precision == "FP16"
    create_onnx_session("vision.onnx", acceleration=acc, allow_migraphx=True)
    assert env.calls[-1]["provider_options"][0] == {
        "migraphx_fp16_enable": "1",
        "migraphx_model_cache_dir": str(tmp_path.resolve() / "override" / "fp16"),
    }

    # Opt-in per model, and only when selected explicitly
    _, default = create_onnx_session("decoder.onnx", acceleration=acc)
    assert default == CPU_EP
    for mode in ("auto", "cpu", "cuda"):
        _, provider = create_onnx_session(
            "vision.onnx", acceleration=AccelerationConfig(provider=mode), allow_migraphx=True
        )
        assert provider == CPU_EP


def test_migraphx_runs_on_one_session_never_overlap(monkeypatch):
    running: dict[str, int] = {}
    overlaps: dict[str, int] = {}
    guard = threading.Lock()

    def factory(path):
        running[path] = overlaps[path] = 0

        def run(_outputs, _feeds):
            with guard:
                running[path] += 1
                overlaps[path] += running[path] > 1
            time.sleep(0.005)
            with guard:
                running[path] -= 1
            return [np.zeros((1, 4), dtype=np.float32)]

        return types.SimpleNamespace(run=run)

    _install_fake_ort(monkeypatch, available_providers=[MIGRAPHX_EP, CPU_EP], session_factory=factory)
    acc = AccelerationConfig(provider="migraphx")
    sessions = [
        create_onnx_session(f"{name}.onnx", acceleration=acc, allow_migraphx=True)[0]
        for name in ("a", "b")
    ]
    threads = [
        threading.Thread(target=lambda s=s: [s.run(None, {}) for _ in range(5)])
        for s in sessions
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert overlaps == {"a.onnx": 0, "b.onnx": 0}
    assert all(s.runs == 10 and s.provider == MIGRAPHX_EP for s in sessions)


def test_coreml_cache_and_configuration(monkeypatch, tmp_path):
    env = _FakeOrtEnv(available_providers=[COREML_EP, CPU_EP])
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin")
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "coreml")
    monkeypatch.setenv("KEYSTONE_ACCEL_COREML_COMPUTE_UNITS", "cpuandgpu")
    monkeypatch.setenv("KEYSTONE_ACCEL_COREML_MODEL_FORMAT", "neuralnetwork")
    cfg = load_config()
    acc = cfg.acceleration
    assert acc.coreml_cache_dir == str(tmp_path.resolve() / "coreml_cache")
    monkeypatch.setenv("KEYSTONE_ACCEL_COREML_CACHE_DIR", str(tmp_path / "override"))
    cfg = load_config()
    acc = cfg.acceleration

    model = tmp_path / "model.onnx"
    model.write_bytes(b"weights")
    for _ in range(2):
        create_onnx_session(model, acceleration=acc, allow_coreml=True)
    first = env.calls[0]["provider_options"][0]
    assert first == env.calls[1]["provider_options"][0]
    assert first["MLComputeUnits"] == "CPUAndGPU"
    assert first["ModelFormat"] == "NeuralNetwork"
    cache = Path(first["ModelCacheDirectory"])
    assert cache.parent == tmp_path.resolve() / "override"
    assert cache.is_dir()
    model.write_bytes(b"new weights")
    create_onnx_session(model, acceleration=acc, allow_coreml=True)
    assert env.calls[-1]["provider_options"][0]["ModelCacheDirectory"] != str(cache)


@pytest.mark.parametrize(
    "setting", ["COREML_COMPUTE_UNITS", "COREML_MODEL_FORMAT", "MIGRAPHX_PRECISION"]
)
def test_invalid_coreml_configuration(monkeypatch, setting):
    monkeypatch.setenv(f"KEYSTONE_ACCEL_{setting}", "bogus")
    with pytest.raises(ValueError, match=setting.lower()):
        load_config()


def test_cpu_model_override_does_not_disable_other_coreml_models(monkeypatch):
    _install_fake_ort(monkeypatch, available_providers=[COREML_EP, CPU_EP])
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin")
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "coreml")
    monkeypatch.setenv("KEYSTONE_ACCEL_CPU_MODELS", "face:w600k_r50 , aiport:yolox_tiny")
    acc = load_config().acceleration
    for model, expected in [("face:w600k_r50", CPU_EP), ("face:scrfd_2.5g", COREML_EP)]:
        _, provider = create_onnx_session("model.onnx", acceleration=acc, allow_coreml=True, label=model)
        assert provider == expected


@pytest.mark.parametrize("mode", ["coreai", "cpu", "disabled", "startup_failure", "runtime_failure", "laion"])
async def test_clip_coreai_opt_in_and_cpu_fallback(monkeypatch, tmp_path, caplog, mode):
    class Cpu:
        def get_inputs(self):
            return [types.SimpleNamespace(name="image" if mode == "laion" else "pixel_values",
                                          shape=["batch", 3, 224, 224])]

        def get_outputs(self):
            return [types.SimpleNamespace(name="embedding" if mode == "laion" else "image_embeds")]

        def run(self, _outputs, inputs):
            return [np.ones((len(next(iter(inputs.values()))), CLIP_DIM), dtype=np.float32)]

    class CoreAI:
        def __init__(self, model, python):
            if mode in {"cpu", "disabled", "laion"}:
                pytest.fail("Launched Core AI with incompatible settings")
            assert model == tmp_path / "image_encoder.aimodel"
            assert python == "/opt/coreai/bin/python"
            if mode == "startup_failure":
                raise FileNotFoundError(model)

        def run(self, _outputs, inputs):
            if mode == "runtime_failure":
                raise EOFError("Core AI worker exited")
            return [np.eye(len(inputs["pixel_values"]), CLIP_DIM, dtype=np.float32)]

        def close(self):
            pass

    env = _install_fake_ort(monkeypatch, available_providers=[CPU_EP], session_factory=lambda _: Cpu())
    monkeypatch.setattr("keystone.embedder.CoreAIVisionSession", CoreAI)
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(
            model="laion-vit-l-14" if mode == "laion" else "openai-vit-l-14",
            model_dir=str(tmp_path),
            coreai_vision_model=str(tmp_path / "image_encoder.aimodel"),
            coreai_python="/opt/coreai/bin/python",
        ),
        acceleration=AccelerationConfig(
            enabled=mode != "disabled", provider="cpu" if mode == "cpu" else "auto"
        ),
    )
    emb._vision_sess = emb._load_vision_session()
    emb._ready = True
    initial = COREAI_PROVIDER if mode in {"coreai", "runtime_failure"} else CPU_EP
    assert emb.active_provider == initial
    if mode == "laion":
        assert "Core AI CLIP does not support laion-vit-l-14; using ONNX vision" in caplog.text
    try:
        vectors = await emb.embed_images_batch([_make_jpeg(), b"invalid JPEG", _make_jpeg()])
        assert vectors[1] is None
        assert len(vectors[0]) == len(vectors[2]) == CLIP_DIM
        assert emb.status()["provider"] == (COREAI_PROVIDER if mode == "coreai" else CPU_EP)
        assert len(env.calls) == (0 if mode == "coreai" else 1)
        if mode == "coreai":
            assert vectors[0][:2] == [1.0, 0.0]
            assert vectors[2][:2] == [0.0, 1.0]
        text_session, provider = emb._load_clip_session(tmp_path / "text.onnx", encoder="text")
        assert provider == CPU_EP
        assert text_session.get_providers() == [CPU_EP]
    finally:
        await emb.close()
    assert emb.active_provider == "unloaded"


@pytest.mark.parametrize(
    ("mode", "ep"), [("coreml", COREML_EP), ("cuda", CUDA_EP), ("migraphx", MIGRAPHX_EP)]
)
@pytest.mark.parametrize("failure", ["missing", "init", "silent", "run", "nan"])
def test_accelerated_provider_fallback(monkeypatch, mode, ep, failure):
    def factory(_path):
        accelerated = ep in env.calls[-1]["providers"]

        def run(_outputs, _feeds):
            if accelerated and failure == "run":
                raise RuntimeError(f"{ep} prediction failed")
            result = float("nan") if accelerated and failure == "nan" else 42.0
            return [np.array([result], dtype=np.float32)]

        return types.SimpleNamespace(run=run)

    env = _FakeOrtEnv(
        available_providers=[CPU_EP] if failure == "missing" else [ep, CPU_EP],
        fail_provider=ep if failure == "init" else None,
        silent_cpu_fallback=failure == "silent",
        session_factory=factory,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin" if mode == "coreml" else "linux")
    label = f"test:{mode}"
    session, initial = create_onnx_session(
        "fixture.onnx",
        acceleration=AccelerationConfig(provider=mode),
        allow_coreml=mode == "coreml",
        allow_cuda=mode == "cuda",
        allow_migraphx=mode == "migraphx",
        label=label,
    )
    assert initial == (ep if failure in {"run", "nan"} else CPU_EP)
    for _ in range(2):
        assert session.run(None, {})[0].item() == 42.0
    assert session.provider == CPU_EP
    assert len(env.calls) == (1 if failure in {"missing", "silent"} else 2)
    report = ort_runtime.inference_health()[label]
    assert report["provider"] == CPU_EP
    assert session.fell_back and report["fellBack"]
    assert report["requestedProvider"] == ep
    assert report["fallbackReason"]
    assert report["failures"] == 0

    # Past the cooldown, only a CUDA or MIGraphX session that failed during inference
    # tries the GPU again (and falls back again here, since every GPU run fails).
    calls = len(env.calls)
    monkeypatch.setattr(ort_runtime, "_monotonic", lambda: 1e9)
    monkeypatch.setattr(ort_runtime, "_start_background", lambda target, name: target())
    assert session.run(None, {})[0].item() == 42.0
    retried = mode != "coreml" and failure in {"run", "nan"}
    assert len(env.calls) == calls + (1 if retried else 0)
    assert session.provider == CPU_EP and session.fell_back


def _flaky_gpu_session(monkeypatch, mode="cuda", verify=None):
    """A CUDA or MIGraphX session whose GPU runs fail while ``state.full`` is set.

    GPU runs return 1.0 and CPU runs 2.0. ``state.now`` drives the retry clock, and
    ``_settle(state)`` waits for the background GPU retries.
    """
    ep = {"cuda": CUDA_EP, "migraphx": MIGRAPHX_EP}[mode]
    state = types.SimpleNamespace(full=False, now=1000.0, block=None, run_gate=None, threads=[])

    def factory(_path):
        accelerated = ep in env.calls[-1]["providers"]
        if accelerated and state.block is not None:
            entered, release = state.block
            entered.set()
            assert release.wait(5)

        def run(_outputs, _feeds):
            if accelerated and state.run_gate is not None:
                entered, release = state.run_gate
                entered.set()
                assert release.wait(5)
            if accelerated and state.full:
                raise RuntimeError("Failed to allocate memory for requested buffer")
            return [np.array([1.0 if accelerated else 2.0], dtype=np.float32)]

        return types.SimpleNamespace(run=run)

    def start(target, name):
        thread = threading.Thread(target=target, name=name, daemon=True)
        state.threads.append(thread)
        thread.start()

    env = _install_fake_ort(monkeypatch, available_providers=[ep, CPU_EP], session_factory=factory)
    monkeypatch.setattr(ort_runtime, "_REGISTRY", {})
    monkeypatch.setattr(ort_runtime, "_monotonic", lambda: state.now)
    monkeypatch.setattr(ort_runtime, "_start_background", start)
    session, provider = create_onnx_session(
        "fixture.onnx",
        acceleration=AccelerationConfig(provider=mode),
        allow_cuda=mode == "cuda",
        allow_migraphx=mode == "migraphx",
        label=f"test:{mode}",
        verify=verify,
    )
    assert provider == ep
    return session, env, state, ep


def _settle(state):
    for thread in state.threads:
        thread.join(5)
        assert not thread.is_alive()


def _gpu_calls(env, ep):
    return sum(ep in call["providers"] for call in env.calls)


def _cpu_calls(env):
    return sum(call["providers"] == [CPU_EP] for call in env.calls)


@pytest.mark.parametrize("mode", ["cuda", "migraphx"])
def test_gpu_session_returns_to_gpu_after_cooldown(monkeypatch, caplog, mode):
    session, env, state, ep = _flaky_gpu_session(monkeypatch, mode)
    state.full = True
    assert session.run(None, {})[0].item() == 2.0
    assert session.provider == CPU_EP and session.fell_back
    state.full = False

    state.now += 299
    assert session.run(None, {})[0].item() == 2.0
    _settle(state)
    assert _gpu_calls(env, ep) == 1

    state.now += 1
    with caplog.at_level(logging.INFO, logger="keystone.ort_runtime"):
        session.run(None, {})  # starts the retry in the background
        _settle(state)
        assert session.run(None, {})[0].item() == 1.0
    assert f"test:{mode} is back on {ep}" in caplog.text
    assert _gpu_calls(env, ep) == 2
    assert env.calls[-1]["provider_options"] == env.calls[0]["provider_options"]
    assert env.calls[-1]["fallbackDisabled"] is True
    assert session.provider == ep and not session.fell_back
    report = ort_runtime.inference_health()[f"test:{mode}"]
    assert report["provider"] == ep and not report["fellBack"]
    assert report["fallbackReason"] is None

    # The recovered session falls back again on the next failure, to the same CPU session.
    state.full = True
    assert session.run(None, {})[0].item() == 2.0
    assert session.provider == CPU_EP and session.fell_back
    assert ort_runtime.inference_health()[f"test:{mode}"]["fellBack"]
    assert _cpu_calls(env) == 1


def test_gpu_retry_reverifies_the_model_before_rebuilding(monkeypatch, caplog):
    model = types.SimpleNamespace(trusted=True, checks=0)

    def verify():
        model.checks += 1
        if not model.trusted:
            raise RuntimeError("SHA-256 mismatch")

    session, env, state, ep = _flaky_gpu_session(monkeypatch, verify=verify)
    state.full = True
    assert session.run(None, {})[0].item() == 2.0
    state.full = False
    assert model.checks == 0

    # A file swapped after startup keeps the session on CPU instead of being loaded.
    model.trusted = False
    state.now += 300
    with caplog.at_level(logging.WARNING, logger="keystone.ort_runtime"):
        assert session.run(None, {})[0].item() == 2.0
        _settle(state)
    assert model.checks == 1 and _gpu_calls(env, ep) == 1
    assert session.provider == CPU_EP and session.fell_back
    assert "SHA-256 mismatch" in caplog.text

    model.trusted = True
    state.now += 600
    session.run(None, {})
    _settle(state)
    assert session.run(None, {})[0].item() == 1.0
    assert model.checks == 2 and session.provider == ep


@pytest.mark.parametrize("failure", ["init", "silent"])
def test_failed_gpu_retry_stays_on_cpu_and_backs_off(monkeypatch, failure):
    session, env, state, ep = _flaky_gpu_session(monkeypatch)
    state.full = True
    assert session.run(None, {})[0].item() == 2.0
    if failure == "init":
        env.fail_provider = ep
    else:
        env.silent_cpu_fallback = True

    attempts = _gpu_calls(env, ep)
    for delay in (300, 600, 1200, 2400, 3600, 3600):
        state.now += delay - 1
        assert session.run(None, {})[0].item() == 2.0
        _settle(state)
        assert _gpu_calls(env, ep) == attempts
        state.now += 1
        assert session.run(None, {})[0].item() == 2.0
        _settle(state)
        attempts += 1
        assert _gpu_calls(env, ep) == attempts
        assert session.provider == CPU_EP and session.fell_back
    assert session.failures == 0


def test_gpu_retry_backoff_grows_on_repeated_fallback_and_resets_after_an_hour(monkeypatch):
    session, env, state, ep = _flaky_gpu_session(monkeypatch)

    def fail_then_recover(after):
        state.full = True
        session.run(None, {})
        state.full = False
        state.now += after - 1
        session.run(None, {})
        _settle(state)
        assert session.run(None, {})[0].item() == 2.0
        state.now += 1
        session.run(None, {})
        _settle(state)
        assert session.run(None, {})[0].item() == 1.0

    fail_then_recover(300)
    fail_then_recover(600)  # failed again right after recovering
    state.now += 3600
    fail_then_recover(300)  # the GPU held for an hour


def test_gpu_retry_waits_while_watchdog_suspended(monkeypatch):
    session, env, state, ep = _flaky_gpu_session(monkeypatch)
    state.full = True
    session.run(None, {})
    state.full = False
    monkeypatch.setattr(ort_runtime.GPU_WATCHDOG, "suspended", True)
    state.now += 10_000
    assert session.run(None, {})[0].item() == 2.0
    _settle(state)
    assert _gpu_calls(env, ep) == 1
    monkeypatch.setattr(ort_runtime.GPU_WATCHDOG, "suspended", False)
    session.run(None, {})
    _settle(state)
    assert session.run(None, {})[0].item() == 1.0


def test_gpu_retry_builds_in_background_while_runs_use_cpu(monkeypatch):
    session, env, state, ep = _flaky_gpu_session(monkeypatch)
    state.full = True
    session.run(None, {})
    state.full = False
    state.now += 300
    entered, release = threading.Event(), threading.Event()
    state.block = (entered, release)
    try:
        # Neither run waits for the session being built, and only one build starts.
        assert session.run(None, {})[0].item() == 2.0
        assert entered.wait(5)
        assert session.run(None, {})[0].item() == 2.0
        assert _gpu_calls(env, ep) == 2 and len(state.threads) == 1
    finally:
        release.set()
        _settle(state)
    assert session.provider == ep
    assert session.run(None, {})[0].item() == 1.0


def test_gpu_retry_flag_clears_when_the_build_is_interrupted(monkeypatch):
    session, env, state, ep = _flaky_gpu_session(monkeypatch)
    state.full = True
    session.run(None, {})
    state.full = False
    state.now += 300
    calls = {"n": 0}

    def interrupted():
        calls["n"] += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(session, "_gpu_factory", interrupted)
    monkeypatch.setattr(ort_runtime, "_start_background", lambda target, name: target())
    with pytest.raises(KeyboardInterrupt):
        session.run(None, {})
    state.now += 600
    with pytest.raises(KeyboardInterrupt):
        session.run(None, {})
    assert calls["n"] == 2


def test_fallback_releases_the_gpu_session(monkeypatch):
    session, env, state, ep = _flaky_gpu_session(monkeypatch)
    gpu = weakref.ref(session.wrapped)
    state.full = True
    assert session.run(None, {})[0].item() == 2.0
    gc.collect()
    assert gpu() is None


def test_stale_gpu_failure_after_recovery_runs_on_cpu(monkeypatch):
    session, env, state, ep = _flaky_gpu_session(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    state.run_gate = (entered, release)
    results = []
    stale = threading.Thread(target=lambda: results.append(session.run(None, {})[0].item()))
    stale.start()
    try:
        assert entered.wait(5)
        state.run_gate = None
        # Meanwhile the model falls back and recovers on a new GPU session.
        state.full = True
        assert session.run(None, {})[0].item() == 2.0
        state.full = False
        state.now += 300
        session.run(None, {})
        _settle(state)
        assert session.run(None, {})[0].item() == 1.0
        # The run still on the first GPU session now fails and must finish on CPU.
        state.full = True
    finally:
        release.set()
        stale.join(5)
    assert results == [2.0]
    assert session.provider == ep
    assert _cpu_calls(env) == 1


@pytest.mark.parametrize(
    ("model", "input_name", "output_name"),
    [("openai", "pixel_values", "image_embeds"), ("laion", "image", "embedding")],
)
def test_clip_vision_keeps_batch_of_one_while_migraphx_is_on_cpu(
    monkeypatch, tmp_path, model, input_name, output_name,
):
    session, env, state, ep = _flaky_gpu_session(monkeypatch, "migraphx")
    state.full = True
    session.run(None, {})
    assert session.provider == CPU_EP
    batches = []
    cpu = session.wrapped
    monkeypatch.setattr(
        cpu, "get_inputs",
        lambda: [types.SimpleNamespace(name=input_name, shape=["batch", 3, 224, 224])],
    )
    monkeypatch.setattr(cpu, "get_outputs", lambda: [types.SimpleNamespace(name=output_name)])

    def run(outputs, feeds):
        assert outputs == [output_name]
        batches.append(len(feeds[input_name]))
        return [np.ones((len(feeds[input_name]), CLIP_DIM), dtype=np.float32)]

    monkeypatch.setattr(cpu, "run", run)
    emb = ClipOnnxEmbedder(EmbeddingsConfig(model=model, model_dir=str(tmp_path)))
    emb._vision_sess = session
    # The session can return to MIGraphX between choosing the batch size and running it,
    # and a new input shape there means a slow compile.
    assert emb._run_vision(np.zeros((3, 3, 224, 224), dtype=np.float32)).shape == (3, CLIP_DIM)
    assert batches == [1, 1, 1]


def test_videotoolbox_probe_caches_ffmpeg_capabilities(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assert kwargs["timeout"] == 5
        return types.SimpleNamespace(stdout="Hardware acceleration methods:\nvideotoolbox\n")

    probe_videotoolbox.cache_clear()
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin")
    monkeypatch.setattr(hw_probe.subprocess, "run", run)
    try:
        assert probe_videotoolbox("/usr/bin/ffmpeg")
        assert probe_videotoolbox("/usr/bin/ffmpeg")
        assert calls == [["/usr/bin/ffmpeg", "-hide_banner", "-hwaccels"]]
        monkeypatch.setattr(ort_runtime.sys, "platform", "linux")
        assert not probe_videotoolbox("/opt/ffmpeg")
        assert len(calls) == 1
    finally:
        probe_videotoolbox.cache_clear()
