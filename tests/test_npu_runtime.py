"""Tests for models compiled ahead of time for Hailo and DEEPX NPUs."""

from __future__ import annotations

import json
import socket
import sys
import threading
import types
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import keystone.npu_runtime as npu
from keystone.config import AccelerationConfig, Config, EmbeddingsConfig
from keystone.embedder import (
    CLIP_IMAGE_SIZE,
    LAION_CLIP_MODEL,
    OPENAI_CLIP_MODEL,
    ClipOnnxEmbedder,
    _clip_normalization,
    preprocess_clip_image,
)
from keystone.npu_runtime import (
    DEEPX_PROVIDER,
    HAILO_PROVIDER,
    NpuGraph,
    NpuSession,
    hailo_outputs_to_onnx,
)
from keystone.npu_server import ModelStore, make_server
from keystone.ort_runtime import CPU_EP, create_onnx_session

YOLOX = NpuGraph("yolox", 64)


class FakeEngine:
    """Stands in for DX-RT: returns the mean pixel, or raises when ``fail`` is set."""

    fail = False
    seen: list[np.ndarray] = []

    def __init__(self, path: str) -> None:
        self.path = path

    def run(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        if FakeEngine.fail:
            raise RuntimeError("device lost")
        FakeEngine.seen.append(inputs[0])
        return [np.full((1, 2, 6), inputs[0].mean(), np.float32)]


@pytest.fixture
def dxnn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setitem(sys.modules, "dx_engine", types.SimpleNamespace(InferenceEngine=FakeEngine))
    monkeypatch.setattr(FakeEngine, "fail", False)
    monkeypatch.setattr(FakeEngine, "seen", [])
    path = tmp_path / "model.dxnn"
    path.write_bytes(b"compiled")
    return path


@pytest.fixture
def cpu_session(monkeypatch: pytest.MonkeyPatch) -> Any:
    session = types.SimpleNamespace(
        run=lambda *args, **kwargs: [np.zeros((1, 2, 6), np.float32)], get_providers=lambda: [CPU_EP]
    )
    monkeypatch.setattr("keystone.ort_runtime._cached_session", lambda *args, **kwargs: session)
    return session


@pytest.mark.parametrize("model", [OPENAI_CLIP_MODEL, LAION_CLIP_MODEL])
def test_pixels_undo_clip_normalization(model: str) -> None:
    pixels = np.random.default_rng(0).integers(0, 256, (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE, 3), dtype=np.uint8)
    mean, std = _clip_normalization(model)
    graph = NpuGraph("embedding", CLIP_IMAGE_SIZE, mean=mean * 255, std=std * 255)
    restored = graph.pixels(preprocess_clip_image(Image.fromarray(pixels), model=model))
    assert restored.dtype == np.uint8
    np.testing.assert_array_equal(restored, pixels)


def _head_maps(size: int, classes: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Hailo-style HWC maps in shuffled order, and the ONNX tensor they came from."""
    rng = np.random.default_rng(1)
    maps, rows = [], []
    for stride in (8, 16, 32):
        n = size // stride
        box, obj, cls = (rng.random((n, n, c), np.float32) for c in (4, 1, classes))
        maps += [cls, box, obj]
        rows.append(np.concatenate([box, obj, cls], axis=-1).reshape(-1, 5 + classes))
    return maps[::-1], np.concatenate(rows)[None]


def test_hailo_yolox_maps_match_onnx_layout() -> None:
    maps, expected = _head_maps(64, 80)
    (out,) = hailo_outputs_to_onnx(YOLOX, maps)
    np.testing.assert_array_equal(out, expected)


def test_hailo_yolox_applies_grids_when_the_onnx_graph_does() -> None:
    maps, raw = _head_maps(64, 1)
    (out,) = hailo_outputs_to_onnx(NpuGraph("yolox", 64, decoded=True), maps)
    # Second cell of the first row at stride 8
    np.testing.assert_allclose(out[0, 1, :2], (raw[0, 1, :2] + [1, 0]) * 8, rtol=1e-6)
    np.testing.assert_allclose(out[0, 1, 2:4], np.exp(raw[0, 1, 2:4]) * 8, rtol=1e-6)


def test_hailo_scrfd_maps_match_onnx_order() -> None:
    maps = [
        np.full((64 // stride, 64 // stride, channels), stride + channels, np.float32)
        for stride in (32, 8, 16) for channels in (20, 2, 8)
    ]
    outs = hailo_outputs_to_onnx(NpuGraph("scrfd", 64), maps)
    assert [o.shape for o in outs] == [
        (1, 2 * (64 // stride) ** 2, width) for width in (1, 4, 10) for stride in (8, 16, 32)
    ]
    np.testing.assert_allclose(outs[0], 1 / (1 + np.exp(-10.0)), rtol=1e-6)  # scores get the sigmoid
    assert outs[3][0, 0, 0] == 8 + 8 and outs[8][0, 0, 0] == 32 + 20


def test_session_runs_a_batch_one_image_at_a_time(dxnn: Path) -> None:
    session = NpuSession(dxnn, YOLOX)
    batch = np.stack([np.full((3, 64, 64), value, np.float32) for value in (10, 20)])
    (out,) = session.run(None, {session.get_inputs()[0].name: batch})
    assert out[:, 0, 0].tolist() == [10, 20]
    assert [seen.shape for seen in FakeEngine.seen] == [(1, 64, 64, 3)] * 2
    assert session.get_providers() == [DEEPX_PROVIDER]


def test_create_onnx_session_uses_the_npu_and_falls_back_to_cpu(dxnn: Path, cpu_session: Any) -> None:
    acceleration = AccelerationConfig(npu_models={"aiport:test": str(dxnn)})
    session, provider = create_onnx_session(
        "unused.onnx", acceleration=acceleration, label="aiport:test", npu_graph=YOLOX
    )
    image = {"input": np.full((1, 3, 64, 64), 7, np.float32)}
    assert provider == session.provider == DEEPX_PROVIDER
    assert session.run(None, image)[0][0, 0, 0] == 7
    FakeEngine.fail = True
    assert session.run(None, image)[0][0, 0, 0] == 0
    assert session.provider == CPU_EP and "device lost" in session.fallback_reason
    assert session.gpu_retry_provider == DEEPX_PROVIDER


@pytest.mark.parametrize(
    "acceleration",
    [
        AccelerationConfig(npu_models={"aiport:test": "/missing.dxnn"}, openvino_device="CPU"),
        AccelerationConfig(npu_models={"aiport:other": "/missing.dxnn"}, openvino_device="CPU"),
    ],
)
def test_missing_or_unlisted_artifact_runs_on_cpu(acceleration: AccelerationConfig, cpu_session: Any) -> None:
    session, provider = create_onnx_session(
        "unused.onnx", acceleration=acceleration, label="aiport:test", npu_graph=YOLOX, allow_openvino=False
    )
    assert provider == CPU_EP
    assert ("missing" in (session.fallback_reason or "")) == ("aiport:test" in acceleration.npu_models)


def test_cpu_models_keep_a_model_off_the_npu(dxnn: Path, cpu_session: Any) -> None:
    acceleration = AccelerationConfig(npu_models={"aiport:test": str(dxnn)}, cpu_models=["aiport:test"])
    _, provider = create_onnx_session("unused.onnx", acceleration=acceleration, label="aiport:test", npu_graph=YOLOX)
    assert provider == CPU_EP


def test_clip_text_encoder_never_uses_the_npu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graphs = {}

    def fake_create(path: Path, *, label: str, npu_graph: NpuGraph | None = None, **kwargs: Any) -> tuple[Any, str]:
        graphs[label] = npu_graph
        return types.SimpleNamespace(), CPU_EP

    monkeypatch.setattr("keystone.embedder.create_onnx_session", fake_create)
    embedder = ClipOnnxEmbedder(EmbeddingsConfig(model=LAION_CLIP_MODEL, model_dir=str(tmp_path)))
    for encoder in ("vision", "text"):
        embedder._load_clip_session(tmp_path / "model.onnx", encoder=encoder)
    assert graphs["clip:text"] is None
    assert graphs["clip:vision"] == NpuGraph("embedding", CLIP_IMAGE_SIZE, mean=127.5, std=127.5)


def test_config_validates_npu_models() -> None:
    config = Config(acceleration=AccelerationConfig(npu_models={" clip:vision ": " /m/clip.hef "}))
    config.validate_acceleration()
    assert config.acceleration.npu_models == {"clip:vision": "/m/clip.hef"}
    assert npu.npu_provider("/m/clip.HEF") == HAILO_PROVIDER
    for invalid in ({"clip:vision": "/m/clip.onnx"}, {"clip:vision": 3}, ["clip:vision"]):
        with pytest.raises(ValueError):
            Config(acceleration=AccelerationConfig(npu_models=invalid)).validate_acceleration()  # type: ignore[arg-type]


@pytest.fixture
def npu_server(dxnn: Path) -> Iterator[str]:
    server = make_server("127.0.0.1", 0, ModelStore(dxnn.parent), "secret")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1/models/{dxnn.name}"
    server.shutdown()
    server.server_close()


def test_remote_session_matches_a_local_one(npu_server: str, dxnn: Path) -> None:
    batch = np.random.default_rng(2).integers(0, 256, (2, 3, 64, 64)).astype(np.float32)
    remote, local = NpuSession(npu_server, YOLOX, token="secret"), NpuSession(dxnn, YOLOX)
    for _ in range(2):  # the second run reuses the connection
        (out,), (expected,) = remote.run(None, {"input": batch}), local.run(None, {"input": batch})
        np.testing.assert_array_equal(out, expected)
    remote._model._connection.sock.shutdown(socket.SHUT_RDWR)  # as after a server restart
    assert remote.run(None, {"input": batch})[0].shape == (2, 2, 6)


def test_remote_errors_name_the_cause(npu_server: str) -> None:
    image = {"input": np.zeros((1, 3, 64, 64), np.float32)}
    with pytest.raises(RuntimeError, match="401"):
        NpuSession(npu_server, YOLOX).run(None, image)
    with pytest.raises(RuntimeError, match="404: unknown model"):
        NpuSession(npu_server.replace("model.dxnn", "other.dxnn"), YOLOX, token="secret").run(None, image)
    FakeEngine.fail = True
    session = NpuSession(npu_server, YOLOX, token="secret")
    with pytest.raises(RuntimeError, match="500: RuntimeError: device lost"):
        session.run(None, image)
    FakeEngine.fail = False
    assert session.run(None, image)[0].shape == (1, 2, 6)
    request = urllib.request.Request(
        npu_server.rpartition("/")[0], headers={"Authorization": "Bearer secret"}
    )
    with urllib.request.urlopen(request) as response:
        (status,) = json.load(response)["models"]
    assert (status["name"], status["provider"], status["loaded"]) == ("model.dxnn", DEEPX_PROVIDER, True)
    assert (status["runs"], status["failures"], status["last_error"]) == (2, 1, "RuntimeError: device lost")


def test_unreachable_server_runs_on_cpu_and_retries(cpu_session: Any) -> None:
    acceleration = AccelerationConfig(npu_models={"aiport:test": "http://127.0.0.1:9/v1/models/model.hef"})
    session, provider = create_onnx_session(
        "unused.onnx", acceleration=acceleration, label="aiport:test", npu_graph=YOLOX
    )
    assert provider == HAILO_PROVIDER  # not contacted yet
    assert session.run(None, {"input": np.zeros((1, 3, 64, 64), np.float32)})[0].shape == (1, 2, 6)
    assert session.provider == CPU_EP
    with pytest.raises(OSError):
        session._gpu_factory()  # the retry stays on CPU until the server answers
