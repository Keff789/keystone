import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from keystone_perception.vlm import CameraNotAllowedError

from keystone import stt_openvino
from keystone.config import Config, SttConfig
from keystone.stt import (
    SAMPLE_RATE,
    SttSegment,
    build_stt_payload,
    create_transcriber,
    event_stt_segments,
)
from keystone.stt_openvino import OpenVinoWhisperTranscriber


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    model_dir = tmp_path / "whisper-export"
    model_dir.mkdir()
    (model_dir / "openvino_encoder_model.xml").touch()
    generation = SimpleNamespace(lang_to_id={"<|nl|>": 50271})
    runs = []

    def run(audio, options):
        runs.append((len(audio), options.language, options.return_timestamps))
        return SimpleNamespace(texts=["Dit is Nederlands."], chunks=[
            SimpleNamespace(start_ts=1.0, end_ts=1.5, text="Dit is Nederlands."),
            SimpleNamespace(start_ts=1.5, end_ts=1.6, text="***"),
        ])

    pipeline = SimpleNamespace(generate=run)
    instances = []

    def load(path, device):
        instances.append((path, device))
        return pipeline

    monkeypatch.setitem(sys.modules, "openvino_genai", SimpleNamespace(
        WhisperGenerationConfig=lambda _: generation, WhisperPipeline=load,
    ))
    monkeypatch.setattr("keystone.stt_openvino.probe_openvino_status", lambda: SimpleNamespace(
        devices=(("GPU.0", "Intel test GPU"),), error=None,
    ))
    return SimpleNamespace(path=model_dir, runs=runs, pipeline=pipeline, instances=instances)


def make_backend(runtime, probabilities, monkeypatch):
    transcriber = create_transcriber(SttConfig(
        backend="openvino", language="nl", model_dir=str(runtime.path), auto_download=False,
    ))
    assert isinstance(transcriber, OpenVinoWhisperTranscriber)

    async def prepare():
        pass

    def frames(stream, samples):
        assert not stream.state.any()
        scores = np.zeros(len(samples) // 512)
        scores[probabilities] = .9
        return scores

    monkeypatch.setattr(transcriber.vad, "prepare", prepare)
    monkeypatch.setattr(transcriber.vad, "infer_frames_sync", frames)
    return transcriber


def test_openvino_requires_explicit_directory_when_enabled():
    config = Config(stt=SttConfig(backend="openvino", enabled=True))
    with pytest.raises(ValueError, match="stt.model_dir"):
        config.validate_stt()
    config.stt.model_dir = "/models/whisper"
    config.validate_stt()
    assert SttConfig().backend == "onnx"


@pytest.mark.parametrize("kwargs", [{}, {"camera_id": "cam-indoor"}])
async def test_openvino_camera_allowlist_precedes_model_loading(tmp_path, kwargs):
    transcriber = OpenVinoWhisperTranscriber(
        SttConfig(model_dir=str(tmp_path), auto_download=False, allowed_cameras=["CAM-OUTDOOR"]),
        None,
        vad_model_dir=tmp_path,
    )
    try:
        with pytest.raises(CameraNotAllowedError, match="speech-to-text"):
            await transcriber.transcribe(np.zeros(SAMPLE_RATE), **kwargs)
        assert transcriber.last_error is None
        assert transcriber.transcriptions == 0
        assert not transcriber.status()["ready"]
    finally:
        await transcriber.close()


@pytest.mark.parametrize(("timeout", "hang_options"), [(60.0, {}), (75.0, {"hang_timeout_s": 135.0})])
async def test_openvino_hang_timeout_allows_long_speech_budget(fake_runtime, monkeypatch, timeout, hang_options):
    transcriber = make_backend(fake_runtime, [], monkeypatch)
    transcriber.config.timeout_seconds = timeout
    try:
        with patch.object(stt_openvino, "guard_session", wraps=stt_openvino.guard_session) as guard:
            await transcriber.prepare()
        guard.assert_called_once()
        assert guard.call_args.kwargs == {
            "label": transcriber.label, "provider": "OpenVINOExecutionProvider(GPU)", **hang_options,
        }
    finally:
        await transcriber.close()


async def test_openvino_skips_isolated_noise_before_gpu(fake_runtime, monkeypatch):
    transcriber = make_backend(fake_runtime, [0, 40, 100], monkeypatch)
    try:
        assert await transcriber.transcribe(np.zeros(4 * SAMPLE_RATE)) == []
        assert not fake_runtime.runs
        assert transcriber.status()["vadSkipped"] == 1
    finally:
        await transcriber.close()


async def test_openvino_reanchors_cues_after_30s_for_protect(fake_runtime, monkeypatch):
    transcriber = make_backend(fake_runtime, [1000, 1001, 1002, 1003], monkeypatch)
    origin = 1_700_000_000_000
    try:
        segments = await transcriber.transcribe(np.zeros(36 * SAMPLE_RATE))
        assert segments == [SttSegment(31_750, 32_250, "Dit is Nederlands.")]
        anchored = event_stt_segments(segments, 36_000, {"x-timestamp": str(origin)},
                                      start_ms=origin, end_ms=origin + 36_000)
        assert build_stt_payload("camera", "event", anchored) == {
            "camera": "camera", "event": "event",
            "stt": [{"startMs": origin + 31_750, "endMs": origin + 32_250, "text": "Dit is Nederlands."}],
        }
        assert fake_runtime.instances == [(fake_runtime.path, "GPU")]
        assert fake_runtime.runs == [(int(2.628 * SAMPLE_RATE + .5), "<|nl|>", True)]
        assert transcriber.status()["device"] == "GPU"
    finally:
        await transcriber.close()


async def test_openvino_bounds_unfinished_cues_with_decode_offset(fake_runtime, monkeypatch):
    def generate(audio, options):
        return SimpleNamespace(chunks=[
            SimpleNamespace(start_ts=1.0, end_ts=-1, text="Eerste zin."),
            SimpleNamespace(start_ts=1.0, end_ts=1.1, text="***"),
            SimpleNamespace(start_ts=1.75, end_ts=-1, text="Laatste zin."),
        ])

    fake_runtime.pipeline.generate = generate
    # Speech at 4.00–4.80 s plus context gives a decode range of 2.75–6.05 s.
    transcriber = make_backend(fake_runtime, slice(125, 150), monkeypatch)
    try:
        assert await transcriber.transcribe(np.zeros(8 * SAMPLE_RATE)) == [
            SttSegment(3_750, 4_500, "Eerste zin."),
            SttSegment(4_500, 6_050, "Laatste zin."),
        ]
    finally:
        await transcriber.close()


async def test_openvino_reports_gpu_unavailable_without_cpu_fallback(fake_runtime, monkeypatch):
    transcriber = make_backend(fake_runtime, [], monkeypatch)
    monkeypatch.setattr("keystone.stt_openvino.probe_openvino_status", lambda: SimpleNamespace(
        devices=(("CPU", "CPU"),), error=None,
    ))
    try:
        with pytest.raises(RuntimeError, match="GPU not detected"):
            await transcriber.prepare()
        assert not fake_runtime.instances
        assert not transcriber.status()["ready"]
        assert "GPU not detected" in transcriber.status()["lastError"]
    finally:
        await transcriber.close()


async def test_cancelled_request_cannot_overlap_next_gpu_run(fake_runtime, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = fake_runtime.pipeline.generate

    def blocked(audio, config):
        result = original(audio, config)
        entered.set()
        assert release.wait(5)
        return result

    fake_runtime.pipeline.generate = blocked
    transcriber = make_backend(fake_runtime, [32, 33, 34], monkeypatch)
    audio = np.zeros(3 * SAMPLE_RATE)
    first = asyncio.create_task(transcriber.transcribe(audio))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(transcriber.transcribe(audio))
        await asyncio.sleep(.02)
        assert len(fake_runtime.runs) == 1
        release.set()
        await second
        assert len(fake_runtime.runs) == 2
        assert transcriber.status()["transcriptions"] == 1
    finally:
        release.set()
        await transcriber.close()
