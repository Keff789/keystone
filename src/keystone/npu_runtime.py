"""Run vision models on an NPU from artifacts compiled ahead of time.

NPUs have no ONNX Runtime execution provider, so ``acceleration.npu_models`` maps a model label
to a compiled file: ``.hef`` runs on HailoRT, ``.dxnn`` on DEEPX DX-RT. An ``http://`` URL runs the
model on another computer with ``python -m keystone.npu_server``. The sessions here take the same
float NCHW tensors and return the same outputs as the ONNX graph they replace.

Artifacts must accept raw uint8 NHWC pixels, with the normalization compiled in.
"""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import numpy as np

HAILO_PROVIDER = "HailoRT"
DEEPX_PROVIDER = "DEEPX"
NPU_PROVIDERS = {".hef": HAILO_PROVIDER, ".dxnn": DEEPX_PROVIDER}

_HAILO_TIMEOUT_MS = 10_000
_REMOTE_TIMEOUT_S = 10.0
_STRIDES = (8, 16, 32)


@dataclass(frozen=True)
class NpuGraph:
    """The ONNX graph a compiled artifact stands in for, and how its input was normalized."""

    family: str  # "yolox" | "scrfd" | "embedding"
    size: int
    mean: Any = 0.0  # scalar or one value per channel, in 0..255 pixel units
    std: Any = 1.0
    decoded: bool = False  # YOLOX: the ONNX graph already applies grids and strides

    def pixels(self, image: np.ndarray) -> np.ndarray:
        """Turn one normalized CHW tensor back into the uint8 HWC pixels it was made from."""
        hwc = image.transpose(1, 2, 0) * np.asarray(self.std, np.float32) + np.asarray(self.mean, np.float32)
        return np.ascontiguousarray(np.clip(np.rint(hwc), 0, 255).astype(np.uint8))

    @property
    def output_names(self) -> list[str]:
        if self.family == "scrfd":
            return [f"{head}_{stride}" for head in ("score", "bbox", "kps") for stride in _STRIDES]
        return ["output"]


def npu_provider(path: str | Path) -> str:
    """The runtime for a compiled artifact, from its file extension."""
    suffix = Path(path).suffix.lower()
    if suffix not in NPU_PROVIDERS:
        raise ValueError(f"Unsupported NPU model {str(path)!r}; expected {' or '.join(NPU_PROVIDERS)}")
    return NPU_PROVIDERS[suffix]


def hailo_outputs_to_onnx(graph: NpuGraph, outputs: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Rebuild the ONNX outputs. Hailo ends the graph at the last convolutions, as HWC maps."""
    if graph.family == "embedding":
        return [out.reshape(1, -1) for out in outputs]
    maps = [out.reshape(out.shape[-3:]) for out in outputs]
    if graph.family == "scrfd":
        by_shape = {(m.shape[2], m.shape[0]): m for m in maps}
        result = []
        for channels, width in ((2, 1), (8, 4), (20, 10)):  # score, box and landmarks for 2 anchors
            for stride in _STRIDES:
                out = by_shape[channels, graph.size // stride].reshape(1, -1, width)
                result.append(1 / (1 + np.exp(-out)) if channels == 2 else out)
        return result
    rows = []
    for stride in _STRIDES:
        n = graph.size // stride
        parts = sorted((m for m in maps if m.shape[0] == n), key=lambda m: m.shape[2])
        box_map = next(m for m in parts if m.shape[2] == 4)
        # Objectness has one channel, so it sorts first. With one class the two are interchangeable:
        # callers only use their product.
        objectness, classes = (m for m in parts if m is not box_map)
        box = box_map.reshape(-1, 4)
        if graph.decoded:
            gy, gx = np.mgrid[:n, :n]
            grid = np.stack([gx.ravel(), gy.ravel()], axis=-1)
            box = np.concatenate([(box[:, :2] + grid) * stride, np.exp(box[:, 2:]) * stride], axis=-1)
        rows.append(np.concatenate(
            [box, objectness.reshape(-1, 1), classes.reshape(-1, classes.shape[2])], axis=-1
        ))
    return [np.concatenate(rows)[None].astype(np.float32)]


class _HailoModel:
    """One HEF. All models share a virtual device, so HailoRT schedules them on the same chip."""

    _vdevice: Any = None
    _vdevice_lock = threading.Lock()

    def __init__(self, path: Path) -> None:
        import hailo_platform as hailo

        with _HailoModel._vdevice_lock:
            if _HailoModel._vdevice is None:
                _HailoModel._vdevice = hailo.VDevice()
        model = _HailoModel._vdevice.create_infer_model(str(path))
        model.input().set_format_type(hailo.FormatType.UINT8)
        for output in model.outputs:
            output.set_format_type(hailo.FormatType.FLOAT32)
        self._configured = model.configure()
        self._runner = self._configured.__enter__()
        self._bindings = self._runner.create_bindings()
        self._buffers = [np.empty(output.shape, np.float32) for output in model.outputs]
        for output, buffer in zip(model.outputs, self._buffers, strict=True):
            self._bindings.output(output.name).set_buffer(buffer)

    def infer(self, pixels: np.ndarray) -> list[np.ndarray]:
        self._bindings.input().set_buffer(pixels)
        self._runner.run([self._bindings], _HAILO_TIMEOUT_MS)
        return [buffer.copy() for buffer in self._buffers]


class _DeepxModel:
    """One DXNN. DX-RT runs the part of the graph the NPU can't, so outputs match the ONNX graph."""

    def __init__(self, path: Path) -> None:
        from dx_engine import InferenceEngine

        self._engine = InferenceEngine(str(path))

    def infer(self, pixels: np.ndarray) -> list[np.ndarray]:
        return [np.array(output, dtype=np.float32) for output in self._engine.run([pixels[None]])]


def load_npu_model(path: Path) -> _HailoModel | _DeepxModel:
    """Load a compiled file onto the NPU in this computer."""
    if not path.is_file():
        raise FileNotFoundError(f"NPU model missing: {path}")
    return (_HailoModel if npu_provider(path) == HAILO_PROVIDER else _DeepxModel)(path)


def pack_arrays(arrays: Sequence[np.ndarray]) -> tuple[str, bytes]:
    """Float32 arrays as a JSON shape list and their concatenated bytes."""
    return json.dumps([a.shape for a in arrays]), b"".join(a.astype("<f4").tobytes() for a in arrays)


def unpack_arrays(shapes: str, data: bytes) -> list[np.ndarray]:
    flat, arrays = np.frombuffer(data, "<f4"), []
    for shape in json.loads(shapes):
        size = int(np.prod(shape))
        arrays.append(flat[:size].reshape(shape))
        flat = flat[size:]
    if flat.size:
        raise ValueError("NPU server sent more data than its shapes describe")
    return arrays


class _RemoteModel:
    """A model on an ``npu_server``, over one persistent connection.

    Connects on the first run, so an NPU computer that is still starting doesn't stop Keystone.
    """

    def __init__(self, url: str, token: str = "") -> None:
        parts = urlsplit(url)
        if not parts.hostname:
            raise ValueError(f"NPU server URL has no host: {url}")
        self._path = parts.path
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._connection = http.client.HTTPConnection(
            parts.hostname, parts.port or 80, timeout=_REMOTE_TIMEOUT_S
        )

    def _request(self, method: str, body: bytes | None = None) -> http.client.HTTPResponse:
        self._connection.request(method, self._path, body, self._headers)
        return self._connection.getresponse()

    def infer(self, pixels: np.ndarray) -> list[np.ndarray]:
        try:
            try:
                response = self._request("POST", pixels.tobytes())
            except (ConnectionError, http.client.BadStatusLine):  # the server closed an idle connection
                self._connection.close()
                response = self._request("POST", pixels.tobytes())
            data = response.read()
        except Exception:
            self._connection.close()  # a late reply must not answer the next request
            raise
        if response.status != 200:
            raise RuntimeError(f"NPU server returned {response.status}: {data[:200].decode(errors='replace')}")
        return unpack_arrays(response.headers["X-Shapes"], data)


class NpuSession:
    """The subset of ``onnxruntime.InferenceSession`` that Keystone's vision models use."""

    def __init__(self, source: str | Path, graph: NpuGraph, *, token: str = "") -> None:
        self._graph = graph
        self._provider = npu_provider(source)
        self._lock = threading.Lock()  # one set of device buffers, or one connection, per model
        remote = str(source).startswith("http://")
        self._model = _RemoteModel(str(source), token) if remote else load_npu_model(Path(source))

    def warm_up(self) -> NpuSession:
        """Run a blank image; raises when the NPU or its server isn't available."""
        size = self._graph.size
        self.run(None, {"input": np.zeros((1, 3, size, size), np.float32)})
        return self

    def get_providers(self) -> list[str]:
        return [self._provider]

    def get_inputs(self) -> list[Any]:
        size = self._graph.size
        return [SimpleNamespace(name="input", shape=[1, 3, size, size], type="tensor(float)")]

    def get_outputs(self) -> list[Any]:
        return [SimpleNamespace(name=name) for name in self._graph.output_names]

    def run(self, output_names: Sequence[str] | None, input_feed: dict[str, Any], run_options: Any = None) -> list[Any]:
        (batch,) = input_feed.values()
        per_image = []
        for image in np.asarray(batch):
            pixels = self._graph.pixels(image)
            with self._lock:
                outputs = self._model.infer(pixels)
            if self._provider == HAILO_PROVIDER:
                outputs = hailo_outputs_to_onnx(self._graph, outputs)
            per_image.append(outputs)
        outputs = [np.concatenate(parts) for parts in zip(*per_image, strict=True)]
        if output_names is None:
            return outputs
        names = self._graph.output_names
        return [outputs[names.index(name)] for name in output_names]
