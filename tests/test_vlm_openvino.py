"""Tests for the built-in OpenVINO caption provider (vision.provider: openvino), without a GPU."""

from __future__ import annotations

import asyncio
import enum
import hashlib
import json
import logging
import re
import sys
import threading
import time
import types
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from keystone import embedder, vlm_openvino
from keystone.config import AccelerationConfig, Config, VisionConfig, load_config
from keystone.ort_runtime import inference_health
from keystone.vlm import VisionClient
from keystone.vlm_openvino import (
    CATALOG,
    DEFAULT_OPENVINO_MODEL,
    OpenVinoCaptioner,
    device_candidates,
    ensure_openvino_model,
    normalize_openvino_model,
)

ANSWER = json.dumps({"description": "A person walks a dog along the sidewalk.", "subjects": ["person", "animal"],
                     "tags": ["dog walking"]})


def _jpeg(size: tuple[int, int] = (320, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (60, 90, 60)).save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fake OpenVINO runtime: the real one needs an Intel GPU or a large CPU download
# ---------------------------------------------------------------------------


class _Status(enum.Enum):
    RUNNING = 0
    STOP = 1
    CANCEL = 2


class _GenerationConfig:
    max_new_tokens = 0
    do_sample = True
    structured_output_config: Any = None


class _StructuredOutputConfig:
    def __init__(self, json_schema: str) -> None:
        self.json_schema = json_schema


class _Result:
    def __init__(self, text: str) -> None:
        self.texts = [text]


class FakePipeline:
    """Records calls; streams a few tokens so cancellation can be observed."""

    def __init__(self, path: str, device: str, props: dict[str, Any], *, text: str = ANSWER, tokens: int = 3,
                 token_delay: float = 0.0, fail: Exception | None = None) -> None:
        self.path, self.device, self.props = path, device, props
        self.text, self.tokens, self.token_delay, self.fail = text, tokens, token_delay, fail
        self.calls: list[dict[str, Any]] = []
        self.cancelled = False
        self.chat_open = False

    def start_chat(self, system: str) -> None:
        self.chat_open = True

    def finish_chat(self) -> None:
        self.chat_open = False

    def generate(self, user: str, images: list[Any], generation_config: Any, streamer: Any) -> _Result:
        import time

        self.calls.append({"user": user, "images": images, "config": generation_config})
        if self.fail is not None:
            raise self.fail
        for _ in range(self.tokens):
            if streamer("tok") == _Status.CANCEL.value:
                self.cancelled = True
                return _Result('{"description": "partial')
            time.sleep(self.token_delay)
        return _Result(self.text)


@pytest.fixture
def fake_openvino(monkeypatch: pytest.MonkeyPatch) -> None:
    genai = types.ModuleType("openvino_genai")
    genai.GenerationConfig = _GenerationConfig
    genai.StructuredOutputConfig = _StructuredOutputConfig
    genai.StreamingStatus = _Status
    ov = types.ModuleType("openvino")
    ov.Tensor = lambda array: array
    monkeypatch.setitem(sys.modules, "openvino_genai", genai)
    monkeypatch.setitem(sys.modules, "openvino", ov)
    monkeypatch.setattr(vlm_openvino, "device_candidates", lambda requested: (["GPU", "CPU"], None))


def _local_model(tmp_path: Path) -> str:
    folder = tmp_path / f"exported-{tmp_path.name}"  # its own vlm:<name> health label per test
    folder.mkdir()
    (folder / "openvino_language_model.xml").write_text("<net/>")
    return str(folder)


def _captioner(tmp_path: Path, factory, **vision: Any) -> OpenVinoCaptioner:
    cfg = VisionConfig(provider="openvino", model=vision.pop("model", _local_model(tmp_path)), **vision)
    cap = OpenVinoCaptioner(cfg, AccelerationConfig(openvino_cache_dir=str(tmp_path / "ov_cache")))
    cap.pipeline_factory = factory
    return cap


# ---------------------------------------------------------------------------
# Catalog and model names
# ---------------------------------------------------------------------------


def test_catalog_pins_three_models_with_hashes():
    assert set(CATALOG) == {"qwen3-vl-2b", "qwen3-vl-4b", "qwen3-vl-8b"}
    assert DEFAULT_OPENVINO_MODEL in CATALOG
    for key, spec in CATALOG.items():
        assert spec["repo"].startswith("OpenVINO/Qwen3-VL-"), key
        assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]), key
        assert "openvino_language_model.xml" in spec["files"], key
        assert "openvino_vision_embeddings_model.xml" in spec["files"], key
        assert spec["size"] == sum(f["size"] for f in spec["files"].values())
        for rel, meta in spec["files"].items():
            assert re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]), rel
            assert ".." not in rel and not rel.startswith("/")
    sizes = [CATALOG[k]["size"] for k in ("qwen3-vl-2b", "qwen3-vl-4b", "qwen3-vl-8b")]
    assert sizes == sorted(sizes)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", DEFAULT_OPENVINO_MODEL),
        ("qwen3.5:9b", DEFAULT_OPENVINO_MODEL),  # the stock Ollama model left in the config
        ("qwen3-vl-8b", "qwen3-vl-8b"),
        ("2B", "qwen3-vl-2b"),
        ("OpenVINO/Qwen3-VL-4B-Instruct-int4-ov", "qwen3-vl-4b"),
    ],
)
def test_normalize_openvino_model(value: str, expected: str):
    assert normalize_openvino_model(value, ollama_default="qwen3.5:9b") == expected


def test_normalize_openvino_model_paths_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert normalize_openvino_model("/models/my-vlm") == str(Path("/models/my-vlm").resolve())
    # Config is resolved twice at startup, so a relative export folder must normalise to itself.
    monkeypatch.chdir(tmp_path)
    once = normalize_openvino_model("./export")
    assert once == str(tmp_path.resolve() / "export") and normalize_openvino_model(once) == once
    with pytest.raises(ValueError, match="qwen3-vl-2b, qwen3-vl-4b, qwen3-vl-8b"):
        normalize_openvino_model("llava:7b")


def test_openvino_provider_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\ndevice:\n  advertise_ip: 127.0.0.1\n"
        "vision:\n  provider: OpenVINO\n  max_concurrency: 3\n",
        encoding="utf-8",
    )
    vision = load_config(yml).vision
    assert vision.provider == "openvino"
    assert vision.model == DEFAULT_OPENVINO_MODEL
    assert vision.max_concurrency == 1
    assert vision.frame_layout == "strip"  # the default "separate" becomes one labelled strip
    assert vision.model_dir == str(tmp_path / "models" / "vision")
    assert vision.auto_download is True

    monkeypatch.setenv("KEYSTONE_VISION_MODEL", "8b")
    monkeypatch.setenv("KEYSTONE_VISION_DEVICE", "CPU")
    monkeypatch.setenv("KEYSTONE_VISION_AUTO_DOWNLOAD", "false")
    vision = load_config(yml).vision
    assert (vision.model, vision.device, vision.auto_download) == ("qwen3-vl-8b", "CPU", False)

    monkeypatch.setenv("KEYSTONE_VISION_MODEL", "llava:7b")
    with pytest.raises(ValueError, match="not a built-in OpenVINO caption model"):
        load_config(yml)


def test_other_providers_keep_their_model(tmp_path: Path):
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    assert (cfg.vision.provider, cfg.vision.model) == ("ollama", "qwen3.5:9b")
    assert VisionClient(cfg.vision).local is None


# ---------------------------------------------------------------------------
# Download and verification
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_model(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    contents = {"openvino_language_model.xml": b"<net/>", "sub/weights.bin": b"\x00" * 1000}
    spec = {
        "repo": "OpenVINO/Tiny", "revision": "a" * 40, "label": "Tiny",
        "size": sum(len(v) for v in contents.values()),
        "files": {k: {"size": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in contents.items()},
    }
    monkeypatch.setitem(CATALOG, "tiny", spec)
    return contents


def test_ensure_model_downloads_verifies_and_skips_next_time(tmp_path: Path, tiny_model: dict[str, bytes]):
    fetched: list[str] = []
    progress: list[tuple[int, int]] = []

    def downloader(url: str, dest: Path, sha: str, advance) -> None:
        rel = url.split(f"/resolve/{'a' * 40}/", 1)[1]
        fetched.append(rel)
        dest.write_bytes(tiny_model[rel])
        advance(len(tiny_model[rel]))

    folder = ensure_openvino_model("tiny", tmp_path, downloader=downloader,
                                   on_progress=lambda d, t: progress.append((d, t)))
    assert sorted(fetched) == sorted(tiny_model)
    assert (folder / "sub" / "weights.bin").read_bytes() == tiny_model["sub/weights.bin"]
    assert progress[-1] == (1006, 1006)
    assert (folder / ".keystone-verified").read_text().strip() == "a" * 40

    fetched.clear()
    ensure_openvino_model("tiny", tmp_path, downloader=downloader)
    assert fetched == []  # verified marker + sizes: nothing re-downloaded or re-hashed

    (folder / "sub" / "weights.bin").write_bytes(b"\x01" * 1000)  # same size, different content
    (folder / ".keystone-verified").unlink()
    ensure_openvino_model("tiny", tmp_path, downloader=downloader)
    assert fetched == ["sub/weights.bin"]


def test_close_stops_a_model_download_in_progress(
    tmp_path: Path, tiny_model: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(vlm_openvino, "device_candidates", lambda requested: (["CPU"], None))
    cap = OpenVinoCaptioner(VisionConfig(provider="openvino", model="tiny", model_dir=str(tmp_path)))
    cap.pipeline_factory = lambda *args: pytest.fail("no pipeline after shutdown")
    fetched: list[str] = []

    def downloader(url: str, dest: Path, sha: str, advance) -> None:
        fetched.append(url)
        advance(1)
        cap.close()  # shutdown arrives mid-download
        advance(1)

    cap.downloader = downloader
    cap._load_sync()
    assert len(fetched) == 1  # the next file was never started
    assert cap.state == "idle" and cap.last_error is None  # a shutdown, not a failure
    assert not (tmp_path / "tiny" / ".keystone-verified").exists()


def test_ensure_model_rejects_a_bad_hash_and_respects_auto_download(tmp_path: Path, tiny_model: dict[str, bytes]):
    def evil(url: str, dest: Path, sha: str, advance) -> None:
        data = b"tampered"
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_openvino_model("tiny", tmp_path, downloader=evil)
    assert not (tmp_path / "tiny" / ".keystone-verified").exists()
    with pytest.raises(RuntimeError, match="auto_download is off"):
        ensure_openvino_model("tiny", tmp_path / "empty", auto_download=False)


def test_download_file_removes_partial_file_on_hash_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class _Resp(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(embedder.urllib.request, "urlopen", lambda req, timeout: _Resp(b"payload"))
    dest = tmp_path / "f.bin"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        embedder._download_file("https://example.invalid/f.bin", dest, "0" * 64, lambda n: None)
    assert not dest.exists() and not (tmp_path / "f.bin.part").exists()
    good = hashlib.sha256(b"payload").hexdigest()
    seen: list[int] = []
    embedder._download_file("https://example.invalid/f.bin", dest, good, seen.append)
    assert dest.read_bytes() == b"payload" and sum(seen) == len(b"payload")


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------


def test_device_candidates_follow_acceleration_and_fall_back_to_cpu(monkeypatch: pytest.MonkeyPatch):
    from keystone import ort_runtime

    monkeypatch.setattr(ort_runtime, "probe_openvino_status", lambda: ort_runtime.OpenVinoProbeResult(devices=None))
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: ("AUTO:GPU,CPU", None))
    assert device_candidates("AUTO:GPU,CPU") == (["GPU", "CPU"], None)
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: ("GPU.1", None))
    assert device_candidates("GPU.1") == (["GPU.1", "CPU"], None)
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: ("CPU", "no GPU found"))
    assert device_candidates("GPU") == (["CPU"], "no GPU found")
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: (None, "no accelerator matching GPU"))
    assert device_candidates("GPU") == (["CPU"], "no accelerator matching GPU")
    # Bare AUTO means an accelerator, else CPU; ORT-style precision suffixes are not device names.
    seen: list[str] = []
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: seen.append(d) or (d, None))
    assert device_candidates("AUTO") == (["GPU", "NPU", "CPU"], None) and seen == ["AUTO:GPU,NPU,CPU"]
    assert device_candidates("GPU_FP16") == (["GPU", "CPU"], None)
    assert device_candidates("AUTO:GPU.1_FP16,CPU") == (["GPU.1", "CPU"], None)
    monkeypatch.setattr(ort_runtime.GPU_WATCHDOG, "suspended", True)
    assert device_candidates("GPU")[0] == ["CPU"]


@pytest.mark.parametrize(
    ("accel", "device", "expected"),
    [
        ({}, "", "AUTO:GPU,CPU"),
        ({}, "GPU.1", "GPU.1"),
        ({"enabled": False}, "", "CPU"),
        ({"enabled": False}, "GPU", "CPU"),  # CPU mode wins over vision.device, like every other model
        ({"cpu_models": ["vlm:qwen3-vl-4b"]}, "GPU", "CPU"),
        ({"cpu_models": ["vlm:qwen3-vl-8b"]}, "", "AUTO:GPU,CPU"),
        ({"provider": "cpu"}, "GPU", "CPU"),
    ],
)
def test_cpu_mode_and_cpu_models_keep_captions_on_cpu(accel: dict[str, Any], device: str, expected: str):
    vision = VisionConfig(provider="openvino", model="qwen3-vl-4b", device=device)
    assert OpenVinoCaptioner(vision, AccelerationConfig(**accel)).requested_device == expected


# ---------------------------------------------------------------------------
# Loading, generation, cancellation
# ---------------------------------------------------------------------------


def test_crashed_openvino_probe_stops_before_downloading_or_loading(
    tmp_path: Path, tiny_model: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
):
    from keystone import ort_runtime

    crashed = ort_runtime.OpenVinoProbeResult(devices=None, error="OpenVINO device probe crashed (SIGSEGV)", crashed=True)
    monkeypatch.setattr(ort_runtime, "probe_openvino_status", lambda: crashed)
    with pytest.raises(RuntimeError, match="SIGSEGV.*in-process"):
        device_candidates("CPU")
    cap = OpenVinoCaptioner(VisionConfig(provider="openvino", model="tiny", model_dir=str(tmp_path)))
    cap.pipeline_factory = lambda *args: pytest.fail("OpenVINO must not load in-process")
    cap.downloader = lambda *args: pytest.fail("nothing to download for a model that can't load")
    cap._load_sync()
    assert cap.state == "failed" and "SIGSEGV" in (cap.last_error or "")


def test_missing_openvino_genai_fails_before_downloading(
    tmp_path: Path, tiny_model: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
):
    real_find_spec = vlm_openvino.importlib.util.find_spec
    monkeypatch.setattr(
        vlm_openvino.importlib.util, "find_spec",
        lambda name, *a: None if name == "openvino_genai" else real_find_spec(name, *a),
    )
    cap = OpenVinoCaptioner(VisionConfig(provider="openvino", model="tiny", model_dir=str(tmp_path)))
    cap.downloader = lambda *args: pytest.fail("no download without openvino-genai")
    cap._load_sync()
    assert cap.state == "failed" and "needs the openvino-genai package" in (cap.last_error or "")


@pytest.mark.parametrize("stage", ["compile", "warm-up"])
def test_shutdown_during_load_publishes_no_session(tmp_path: Path, fake_openvino, stage: str):
    cap: OpenVinoCaptioner

    class ShutdownDuringWarmUp(FakePipeline):
        def generate(self, user, images, generation_config, streamer):
            cap.begin_shutdown()
            return super().generate(user, images, generation_config, streamer)

    def factory(path, device, props):
        if stage == "compile":
            cap.close()  # app.stop() arrives while the GPU compiles
            return FakePipeline(path, device, props)
        return ShutdownDuringWarmUp(path, device, props, tokens=5)

    cap = _captioner(tmp_path, factory)
    cap._load_sync()
    assert cap.state == "idle" and cap.last_error is None
    assert cap._session is None and cap.active_provider == "unloaded"


async def test_gpu_failures_keep_structured_output_and_fall_back_to_cpu(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []
    lost = RuntimeError("CL_OUT_OF_RESOURCES")

    def factory(path, device, props):
        pipes.append(FakePipeline(path, device, props, fail=lost if device == "GPU" else None))
        return pipes[-1]

    cap = _captioner(tmp_path, factory)
    try:
        await cap.prepare()
        assert cap.device == "CPU" and "CL_OUT_OF_RESOURCES" in (cap.fallback_reason or "")
        assert len(pipes[0].calls) == 1  # a lost device is not retried without the schema
        assert cap.structured is True
        text = await cap.generate("sys", "user", [_jpeg()], schema={"type": "object"})
        assert json.loads(text)["description"]
        assert pipes[1].calls[-1]["config"].structured_output_config is not None
    finally:
        cap.close()


async def test_schema_less_retry_that_also_fails_keeps_structured_output(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []
    cap = _captioner(tmp_path, lambda p, d, props: pipes.append(FakePipeline(p, d, props)) or pipes[-1])
    try:
        await cap.prepare()
        pipes[0].fail = RuntimeError("decoder exploded")
        with pytest.raises(RuntimeError, match="decoder exploded"):
            await cap.generate("sys", "user", [_jpeg()], schema={"type": "object"})
        assert len(pipes[0].calls) == 3  # warm-up, the caption, its schema-less retry
        assert cap.structured is True
    finally:
        cap.close()


async def test_loads_on_gpu_with_low_priority_and_compile_cache(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []
    cap = _captioner(tmp_path, lambda p, d, props: pipes.append(FakePipeline(p, d, props)) or pipes[-1])
    try:
        await cap.prepare()
        assert cap.state == "ready" and cap.device == "GPU" and cap.fallback_reason is None
        assert pipes[0].props == {"CACHE_DIR": str(tmp_path / "ov_cache" / "genai"), "MODEL_PRIORITY": "LOW"}
        assert len(pipes[0].calls) == 1  # warm-up at the strip size
        assert pipes[0].calls[0]["images"][0].shape == (1, 288, 1540, 3)
        health = inference_health()[cap.label]
        assert health["provider"] == "OpenVINOExecutionProvider(GPU)" and health["runs"] == 1
    finally:
        cap.close()


async def test_falls_back_to_cpu_when_the_gpu_cannot_load(tmp_path: Path, fake_openvino):
    def factory(path: str, device: str, props: dict[str, Any]) -> FakePipeline:
        if device == "GPU":
            raise RuntimeError("clGetPlatformIDs failed")
        return FakePipeline(path, device, props)

    cap = _captioner(tmp_path, factory)
    try:
        await cap.prepare()
        assert cap.state == "ready" and cap.device == "CPU"
        assert "GPU: RuntimeError: clGetPlatformIDs failed" in cap.fallback_reason
        assert cap.status()["fallbackReason"] == cap.fallback_reason
    finally:
        cap.close()


async def test_retries_without_the_priority_hint_when_rejected(tmp_path: Path, fake_openvino):
    seen: list[dict[str, Any]] = []

    def factory(path: str, device: str, props: dict[str, Any]) -> FakePipeline:
        seen.append(dict(props))
        if "MODEL_PRIORITY" in props:
            raise RuntimeError("Unsupported property MODEL_PRIORITY by GPU plugin")
        return FakePipeline(path, device, props)

    cap = _captioner(tmp_path, factory)
    try:
        await cap.prepare()
        assert cap.device == "GPU" and "MODEL_PRIORITY" not in seen[-1]
    finally:
        cap.close()


async def test_load_failure_is_reported_not_raised(tmp_path: Path, fake_openvino):
    cap = _captioner(tmp_path, lambda p, d, props: (_ for _ in ()).throw(RuntimeError(f"{d} broken")))
    try:
        await cap.prepare()
        assert cap.state == "failed" and "CPU: RuntimeError: CPU broken" in cap.last_error
        with pytest.raises(RuntimeError, match="not ready"):
            await cap.generate("sys", "user", [_jpeg()])
    finally:
        cap.close()


async def test_missing_exported_folder_fails_cleanly(tmp_path: Path, fake_openvino):
    cap = _captioner(tmp_path, FakePipeline, model=str(tmp_path / "nope"))
    try:
        await cap.prepare()
        assert cap.state == "failed" and "not an exported OpenVINO VLM folder" in cap.last_error
    finally:
        cap.close()


async def test_describe_tiles_frames_and_sends_the_schema(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []
    client = VisionClient(VisionConfig(provider="openvino", model=_local_model(tmp_path), frame_layout="strip"))
    assert client.local is not None
    client.local.pipeline_factory = lambda p, d, props: pipes.append(FakePipeline(p, d, props)) or pipes[-1]
    try:
        result = await client.describe([_jpeg(), _jpeg(), _jpeg()], frame_offsets_s=[0.0, 2.0, 4.0],
                                       focus_objects=["animal"])
        assert result.description == "A person walks a dog along the sidewalk."
        call = pipes[0].calls[-1]
        assert len(call["images"]) == 1  # three frames tiled into one labelled strip
        assert "horizontal strip shows 3 chronological frames" in call["user"]
        sent = json.loads(call["config"].structured_output_config.json_schema)
        assert sent["required"] == ["description", "tags"]
        # Capped lists: a small model repeating tags can't run into max_tokens mid-JSON.
        assert sent["properties"]["tags"]["maxItems"] == 12
        assert sent["properties"]["subjects"]["maxItems"] == 6
        assert call["config"].do_sample is False and call["config"].max_new_tokens == 220
        assert client.ready and client.last_error is None
        status = client.local.status()
        assert status["state"] == "ready" and status["device"] == "GPU"
        assert client.local.active_provider == "OpenVINOExecutionProvider(GPU)"
    finally:
        await client.close()


@pytest.mark.parametrize("with_metrics", [True, False])
async def test_caption_debug_logs_timing_and_available_metrics(tmp_path, fake_openvino, caplog, with_metrics):
    class PerfMetrics:
        def get_generate_duration(self):
            return types.SimpleNamespace(mean=137.0, std=0.0)

        def get_vision_encoding_duration(self):
            return types.SimpleNamespace(mean=19.0, std=0.0)

        def get_prepare_embeddings_duration(self):
            raise RuntimeError("metric unavailable")

        def get_ttft(self):
            return types.SimpleNamespace(mean=43.0, std=0.0)

        def get_tpot(self):
            return types.SimpleNamespace(mean=8.0, std=0.0)

        def get_throughput(self):
            return types.SimpleNamespace(mean=125.0, std=0.0)

        def get_num_input_tokens(self):
            return 317

        def get_num_generated_tokens(self):
            return 11

    class Pipeline(FakePipeline):
        def generate(self, *args, **kwargs):
            result = super().generate(*args, **kwargs)
            if with_metrics:
                result.perf_metrics = PerfMetrics()
            return result

    client = VisionClient(VisionConfig(provider="openvino", model=_local_model(tmp_path)))
    client.local.pipeline_factory = Pipeline
    try:
        await client.prepare()
        with caplog.at_level(logging.DEBUG, logger="keystone.vlm_openvino"):
            result = await client.describe([_jpeg()], hint="private prompt")
        assert result.description == json.loads(ANSWER)["description"]
        [line] = [record.message for record in caplog.records if record.name == "keystone.vlm_openvino"
                  and record.levelno == logging.DEBUG]
        assert re.search(r"wall=\d+\.\d+ms\b", line)
        assert "device=GPU" in line and "structured=True" in line and "chars=" in line
        assert result.description not in line and "private prompt" not in line
        if with_metrics:
            for field in ("generate=137.0ms", "vision=19.0ms", "ttft=43.0ms", "tpot=8.0ms",
                          "throughput=125.0tok/s", "tokens=317/11"):
                assert field in line
        else:
            assert "generate=" not in line
        assert "embed=" not in line
    finally:
        await client.close()


async def test_slow_healthy_gpu_caption_does_not_trip_onnx_hang_timeout(
    tmp_path: Path, fake_openvino, watchdog, monkeypatch: pytest.MonkeyPatch
):
    from keystone import ort_runtime

    wd, exits = watchdog

    def factory(path: str, device: str, props: dict[str, Any]) -> FakePipeline:
        return FakePipeline(path, device, props, tokens=4, token_delay=0.03)

    client = VisionClient(VisionConfig(provider="openvino", model=_local_model(tmp_path)))
    client.local.pipeline_factory = factory
    try:
        await client.prepare()
        monkeypatch.setattr(ort_runtime, "_GPU_RUN_HANG_TIMEOUT_S", 0.05)
        result = await client.describe([_jpeg()])
        assert result.description == json.loads(ANSWER)["description"]
        assert client.ready and exits == [] and wd.status()["lossDetectedAt"] is None
    finally:
        await client.close()


async def test_stuck_warmup_on_gpu_triggers_watchdog(
    tmp_path: Path, fake_openvino, watchdog, monkeypatch: pytest.MonkeyPatch
):
    from keystone import ort_runtime

    wd, exits = watchdog
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()

    def restart(code: int) -> None:
        exits.append(code)
        exited.set()

    wd.handler = restart
    monkeypatch.setattr(ort_runtime, "_GPU_RUN_HANG_TIMEOUT_S", 0.05)

    class HungWarmupPipeline(FakePipeline):
        def generate(self, user, images, generation_config, streamer):
            entered.set()
            release.wait(5)
            return super().generate(user, images, generation_config, streamer)

    client = VisionClient(VisionConfig(provider="openvino", model=_local_model(tmp_path)))
    client.local.pipeline_factory = HungWarmupPipeline
    task = asyncio.create_task(client.prepare())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert await asyncio.to_thread(exited.wait, 2)
        assert exits == [75]
        assert wd.status()["lossModel"] == client.local.label
        assert ort_runtime.inference_health()[client.local.label]["failing"] is True
    finally:
        release.set()
        await asyncio.wait_for(task, timeout=2)
        await client.close()


async def test_cancelled_caption_stops_generation_and_frees_the_model(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []

    def factory(path: str, device: str, props: dict[str, Any]) -> FakePipeline:
        pipes.append(FakePipeline(path, device, props, tokens=400, token_delay=0.01))
        return pipes[-1]

    cap = _captioner(tmp_path, factory)
    try:
        await cap.prepare()
        pipes[0].tokens = 400
        task = asyncio.create_task(cap.generate("sys", "user", [_jpeg()], schema={"type": "object"}))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        pipes[0].tokens, pipes[0].token_delay = 3, 0.0
        started = asyncio.get_running_loop().time()
        text = await asyncio.wait_for(cap.generate("sys", "user", [_jpeg()]), timeout=2)
        assert json.loads(text)["description"]
        assert pipes[0].cancelled
        assert asyncio.get_running_loop().time() - started < 1.0  # did not wait for 400 tokens
    finally:
        cap.close()


class StuckPipeline(FakePipeline):
    """Warms up, then blocks in generate() without a token, like a GPU fence that never signals."""

    release = None  # threading.Event, set by the test
    started = None  # threading.Event, set once a caption is blocked

    def generate(self, user, images, generation_config, streamer):
        if self.calls:
            self.calls.append({})
            if self.started is not None:
                self.started.set()
            self.release.wait(10)
            return _Result(self.text)
        return super().generate(user, images, generation_config, streamer)


async def test_stuck_caption_is_reported_restarts_and_later_captions_fail_fast(
    tmp_path: Path, fake_openvino, watchdog, monkeypatch: pytest.MonkeyPatch
):
    wd, exits = watchdog
    monkeypatch.setattr(vlm_openvino, "_HANG_GRACE_S", 0.2)
    StuckPipeline.release = threading.Event()
    client = VisionClient(VisionConfig(provider="openvino", model=_local_model(tmp_path)))
    client.local.pipeline_factory = StuckPipeline
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(client.describe([_jpeg()]), timeout=0.3)
        assert client.ready and exits == []  # a slow caption is not a hang yet
        await asyncio.sleep(0.4)
        assert not client.ready and client.local.state == "failed"
        assert "did not return" in client.last_error and "stuck" in client.last_error
        assert exits == [75] and wd.status()["lossModel"] == client.local.label
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="not ready"):  # not another full budget behind the thread
            await asyncio.wait_for(client.describe([_jpeg()]), timeout=5)
        assert time.monotonic() - started < 1.0
        # The driver lets go after all: the next caption reloads instead of staying failed.
        StuckPipeline.release.set()
        await asyncio.sleep(0.2)
        client.local.pipeline_factory = FakePipeline
        result = await asyncio.wait_for(client.describe([_jpeg()]), timeout=5)
        assert result.description and client.ready and client.last_error is None
    finally:
        StuckPipeline.release.set()
        await client.close()


async def test_stuck_caption_with_restarts_off_is_reported_without_exiting(
    tmp_path: Path, fake_openvino, watchdog, advance_clock
):
    wd, exits = watchdog
    wd.configure(tmp_path / "off", enabled=False)
    StuckPipeline.release, StuckPipeline.started = threading.Event(), threading.Event()
    cap = _captioner(tmp_path, StuckPipeline)
    try:
        await cap.prepare()
        task = asyncio.create_task(cap.generate("sys", "user", [_jpeg()]))
        await asyncio.to_thread(StuckPipeline.started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        queued = asyncio.create_task(cap.generate("sys", "user", [_jpeg()]))  # waits behind the stuck run
        await asyncio.sleep(0)
        await advance_clock(vlm_openvino._HANG_GRACE_S + 1)
        assert cap.state == "failed" and "stuck" in cap.last_error
        with pytest.raises(RuntimeError, match="not ready"):  # fails now, not at its own budget
            await queued
        assert exits == [] and wd.status()["lossDetectedAt"] is not None  # reported, not restarted
    finally:
        StuckPipeline.release.set()
        StuckPipeline.started = None
        cap.close()


async def test_generation_error_counts_and_reloads(tmp_path: Path, fake_openvino):
    broken = False

    class Flaky(FakePipeline):
        def generate(self, user, images, generation_config, streamer):
            if broken and self.calls:  # warm-up passes, real frames fail
                self.calls.append({})
                raise RuntimeError("decoder exploded")
            return super().generate(user, images, generation_config, streamer)

    pipes: list[FakePipeline] = []
    cap = _captioner(tmp_path, lambda p, d, props: pipes.append(Flaky(p, d, props)) or pipes[-1])
    try:
        await cap.prepare()
        broken = True
        with pytest.raises(RuntimeError, match="decoder exploded"):
            await cap.generate("sys", "user", [_jpeg()])
        assert cap.state == "idle"
        assert inference_health()[cap.label]["failures"] >= 1
        broken = False
        text = await cap.generate("sys", "user", [_jpeg()])  # one failure: reloads on the same GPU
        assert len(pipes) == 2 and json.loads(text)["description"] and pipes[1].device == "GPU"

        broken = True  # two failures in a row (each on a freshly reloaded GPU pipeline): skip that GPU
        for _ in range(2):
            with pytest.raises(RuntimeError, match="decoder exploded"):
                await cap.generate("sys", "user", [_jpeg()])
        broken = False
        await cap.generate("sys", "user", [_jpeg()])
        assert [pipe.device for pipe in pipes] == ["GPU", "GPU", "GPU", "CPU"] and cap.device == "CPU"
        assert "GPU: RuntimeError: decoder exploded" in (cap.fallback_reason or "")
    finally:
        cap.close()


async def test_structured_output_failure_retries_without_schema(tmp_path: Path, fake_openvino):
    class Picky(FakePipeline):
        def generate(self, user, images, generation_config, streamer):
            if generation_config.structured_output_config is not None and len(self.calls) >= 1:
                self.calls.append({})
                raise RuntimeError("xgrammar: unsupported schema")
            return super().generate(user, images, generation_config, streamer)

    cap = _captioner(tmp_path, lambda p, d, props: Picky(p, d, props))
    try:
        await cap.prepare()
        text = await cap.generate("sys", "user", [_jpeg()], schema={"type": "object"})
        assert json.loads(text)["description"] and cap.structured is False and cap.state == "ready"
    finally:
        cap.close()


async def test_runtime_stop_signals_the_model_load_before_cancelling_it(tmp_path: Path):
    from keystone.app import KeystoneRuntime
    from keystone.config import Config

    events: list[str] = []
    load_started = asyncio.Event()

    class Vision:
        def begin_shutdown(self) -> None:
            events.append("signal")

        async def close(self) -> None:
            events.append("close")

    class Embedder:
        active_provider = "CPUExecutionProvider"

        async def close(self) -> None:
            return None

    async def loading() -> None:
        load_started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    runtime = KeystoneRuntime(
        Config(state_dir=tmp_path).resolve_defaults(), embedder=Embedder(), vision=Vision()  # type: ignore[arg-type]
    )
    runtime._vision_prepare_task = asyncio.create_task(loading())
    await load_started.wait()
    await runtime.stop()
    assert events == ["signal", "cancelled", "close"]
