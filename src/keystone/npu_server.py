"""Serve compiled NPU models to a Keystone that runs on another computer.

    python -m keystone.npu_server --models /srv/npu-models --host 192.0.2.20

- ``POST /v1/models/<file>`` takes the raw uint8 HWC pixels of one square image and returns the
  model's float32 outputs, with their shapes as JSON in ``X-Shapes``.
- ``GET /v1/models`` lists the models with their runtime, run counts and last error.
- ``GET /healthz`` answers without a token.

Set ``KEYSTONE_NPU_TOKEN`` to require a bearer token for ``/v1``. The server needs only numpy and the
NPU's own Python package. HailoRT 4 (Hailo-8) and HailoRT 5 (Hailo-10H) can't share a process: run
one server for each, with separate ``--models`` folders.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .npu_runtime import NPU_PROVIDERS, load_npu_model, npu_provider, pack_arrays

LOG = logging.getLogger(__name__)

MAX_BODY_BYTES = 1280 * 1280 * 3
IDLE_CONNECTION_S = 600
MODELS_PATH = "/v1/models"


@dataclass
class ServedModel:
    path: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    model: Any = None
    runs: int = 0
    failures: int = 0
    last_ms: float | None = None
    last_error: str | None = None

    def infer(self, pixels: np.ndarray) -> list[np.ndarray]:
        with self.lock:
            self.runs += 1
            try:
                if self.model is None:
                    self.model = load_npu_model(self.path)
                    LOG.info("Loaded %s", self.path.name)
                started = time.perf_counter()
                outputs = self.model.infer(pixels)
            except Exception as exc:
                self.failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise
            self.last_ms = round((time.perf_counter() - started) * 1000, 1)
            return outputs

    def status(self) -> dict[str, Any]:
        return {
            "name": self.path.name, "provider": npu_provider(self.path), "loaded": self.model is not None,
            "runs": self.runs, "failures": self.failures, "last_ms": self.last_ms, "last_error": self.last_error,
        }


class ModelStore:
    """The compiled models in one folder, loaded on first use and then kept."""

    def __init__(self, folder: Path) -> None:
        self.models = {
            path.name: ServedModel(path)
            for path in sorted(folder.iterdir()) if path.suffix.lower() in NPU_PROVIDERS
        }

    def infer(self, name: str, body: bytes) -> list[np.ndarray]:
        side = round((len(body) / 3) ** 0.5)
        if not body or side * side * 3 != len(body):
            raise ValueError("the body must be a square uint8 RGB or BGR image")
        return self.models[name].infer(np.frombuffer(body, np.uint8).reshape(side, side, 3).copy())


def make_server(host: str, port: int, store: ModelStore, token: str = "") -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = IDLE_CONNECTION_S
        disable_nagle_algorithm = True

        def _reply(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            if status != 200:
                self.send_header("Connection", "close")  # an unread body would corrupt the next request
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            supplied = self.headers.get("Authorization", "").encode()
            if token and not hmac.compare_digest(supplied, f"Bearer {token}".encode()):
                self._reply(401, b"wrong or missing token")
                return False
            return True

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._reply(200, b"ok")
            elif self.path != MODELS_PATH:
                self._reply(404, b"not found")
            elif self._authorized():
                models = [model.status() for model in store.models.values()]
                self._reply(200, json.dumps({"models": models}).encode(), {"Content-Type": "application/json"})

        def do_POST(self) -> None:
            if not self._authorized():
                return None
            folder, _, name = self.path.rpartition("/")
            if folder != MODELS_PATH or name not in store.models:
                return self._reply(404, b"unknown model")
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or int(length) > MAX_BODY_BYTES:
                return self._reply(413, b"missing or too large Content-Length")
            body = self.rfile.read(int(length))
            try:
                shapes, data = pack_arrays(store.infer(name, body))
            except ValueError as exc:
                return self._reply(400, str(exc).encode())
            except Exception as exc:
                LOG.exception("%s failed", name)
                return self._reply(500, f"{type(exc).__name__}: {exc}".encode())
            self._reply(200, data, {"X-Shapes": shapes, "Content-Type": "application/octet-stream"})

        def log_message(self, format: str, *args: Any) -> None:
            LOG.debug(format, *args)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve compiled NPU models to Keystone.")
    parser.add_argument("--models", type=Path, required=True, help="folder with .hef or .dxnn files")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    token = os.environ.get("KEYSTONE_NPU_TOKEN", "")
    store = ModelStore(args.models)
    LOG.info("Serving %s on %s:%d (token %s)", ", ".join(store.models) or "no models", args.host, args.port,
             "required" if token else "not required")
    make_server(args.host, args.port, store, token).serve_forever()


if __name__ == "__main__":
    main()
