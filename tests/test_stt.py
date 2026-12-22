"""Native UniFi Protect 7.3.74 Speech-to-Text (supportTts / speechToText) tests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from keystone_perception.vlm import CameraNotAllowedError

from keystone import stt as stt_mod
from keystone.config import Config, SttConfig, load_config
from keystone.control import CommandError, ControlService, DeviceStateStore
from keystone.notifier import EventNotifier
from keystone.ram_tags import RamTagVocabulary
from keystone.stt import (
    WHISPER_MODELS,
    AudioExtractionError,
    OpenAICompatibleTranscriber,
    SttSegment,
    WhisperOnnxTranscriber,
    build_stt_payload,
    clean_segments,
    create_transcriber,
    extract_audio,
    first_voiced_sample,
    log_mel_spectrogram,
    mel_filters,
    parse_openai_segments,
)
from keystone.worker import WorkerService

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is required")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ffmpeg(*args: str) -> None:
    assert FFMPEG
    subprocess.run(
        [FFMPEG, "-nostdin", "-loglevel", "error", "-y", *args],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _make_av_mp4(tmp_path: Path, seconds: float = 2.0) -> bytes:
    out = tmp_path / "av.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", f"color=c=black:s=160x120:d={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out),
    )
    return out.read_bytes()


def _make_video_only_mp4(tmp_path: Path) -> bytes:
    out = tmp_path / "video_only.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
    )
    return out.read_bytes()


def _make_audio_only_mp4(tmp_path: Path, duration: float = 1.5) -> bytes:
    """Protect speechToText exports use skipVideo=true (audio-only MP4)."""
    out = tmp_path / "audio_only.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", f"sine=frequency=300:sample_rate=16000:duration={duration}",
        "-c:a", "aac", str(out),
    )
    return out.read_bytes()


def _protect_stt_schema_ok(body: object) -> bool:
    """Mirror of Protect's zod schema for /internal/aiprocessors/speech-to-text."""
    if not isinstance(body, dict) or set(body) != {"camera", "event", "stt"}:
        return False
    if not isinstance(body["camera"], str) or not body["camera"]:
        return False
    if not isinstance(body["event"], str) or not body["event"]:
        return False
    if not isinstance(body["stt"], list):
        return False
    for seg in body["stt"]:
        if not isinstance(seg, dict) or set(seg) != {"startMs", "endMs", "text"}:
            return False
        if not all(isinstance(seg[k], int | float) and not isinstance(seg[k], bool) for k in ("startMs", "endMs")):
            return False
        if not isinstance(seg["text"], str):
            return False
    return True


class _FakeTranscriber:
    name = "fake"

    def __init__(self, segments=None, exc: Exception | None = None) -> None:
        self.segments = segments or []
        self.exc = exc
        self.calls: list[int] = []
        self.cameras: list[str | None] = []

    async def prepare(self) -> None:
        return None

    async def transcribe(self, audio: np.ndarray, *, camera_id: str | None = None):
        self.calls.append(int(audio.size))
        self.cameras.append(camera_id)
        if self.exc is not None:
            raise self.exc
        return list(self.segments)

    def status(self) -> dict:
        return {"backend": self.name, "ready": True}

    async def close(self) -> None:
        return None


def _control(cfg: Config, tmp_path: Path, queue=None, handler=None) -> ControlService:
    async def default_handler(env):
        return {"status": "queued", "operation": env["command"]}

    return ControlService(
        cfg,
        DeviceStateStore(tmp_path / "state"),
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=handler or default_handler,
        queue_status=queue or (lambda: {"queued": 0, "active": 0}),
    )


def _worker(cfg: Config, transcriber=None) -> WorkerService:
    return WorkerService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        vision=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        vocab=RamTagVocabulary(),
        notifier=EventNotifier(cfg.notifier),
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="0" * 64,
        stt=transcriber,
    )


def _stt_config(tmp_path: Path) -> Config:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.stt.enabled = True
    return cfg.resolve_defaults()


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------


def test_stt_config_defaults_yaml_and_env(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "state").resolve_defaults()
    assert cfg.stt.enabled is False  # opt-in: no surprise downloads
    assert cfg.stt.backend == "onnx"
    assert cfg.stt.model == "whisper-base"
    assert cfg.stt.quantization == "int8"
    assert cfg.stt.cuda_encoder is False
    assert cfg.stt.model_dir == str(cfg.state_dir / "models" / "whisper-base")

    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text(
        "state_dir: %s\nstt:\n  enabled: true\n  model: tiny\n  language: EN\n"
        "  threads: 3\n  cuda_encoder: true\n"
        % (tmp_path / "s2"),
        encoding="utf-8",
    )
    for key in list(os.environ):
        if key.startswith("KEYSTONE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("KEYSTONE_DEVICE_ADVERTISE_IP", "127.0.0.1")
    loaded = load_config(yaml_file)
    assert loaded.stt.enabled is True
    assert loaded.stt.model == "whisper-tiny"
    assert loaded.stt.language == "en"
    assert loaded.stt.threads == 3
    assert loaded.stt.cuda_encoder is True
    assert loaded.stt.model_dir.endswith("models/whisper-tiny")

    monkeypatch.setenv("KEYSTONE_STT_ENABLED", "false")
    monkeypatch.setenv("KEYSTONE_STT_MODEL", "whisper-small")
    monkeypatch.setenv("KEYSTONE_STT_QUANTIZATION", "fp32")
    monkeypatch.setenv("KEYSTONE_STT_CUDA_ENCODER", "false")
    monkeypatch.setenv("KEYSTONE_STT_MODEL_DIR", str(tmp_path / "wm"))
    monkeypatch.setenv("KEYSTONE_STT_AUTO_DOWNLOAD", "0")
    monkeypatch.setenv("KEYSTONE_STT_LANGUAGE", "de")
    monkeypatch.setenv("KEYSTONE_STT_THREADS", "6")
    monkeypatch.setenv("KEYSTONE_STT_TIMEOUT", "45")
    monkeypatch.setenv("KEYSTONE_STT_MAX_AUDIO_SECONDS", "60")
    env_cfg = load_config(yaml_file)
    assert env_cfg.stt.enabled is False
    assert env_cfg.stt.model == "whisper-small"
    assert env_cfg.stt.quantization == "fp32"
    assert env_cfg.stt.cuda_encoder is False
    assert env_cfg.stt.model_dir == str(tmp_path / "wm")
    assert env_cfg.stt.auto_download is False
    assert env_cfg.stt.language == "de"
    assert env_cfg.stt.threads == 6
    assert env_cfg.stt.timeout_seconds == 45.0
    assert env_cfg.stt.max_audio_seconds == 60.0

    monkeypatch.setenv("KEYSTONE_STT_ENABLED", "1")
    monkeypatch.setenv("KEYSTONE_STT_BACKEND", "openai")
    monkeypatch.setenv("KEYSTONE_STT_BASE_URL", "http://gpu:8000/v1")
    monkeypatch.setenv("KEYSTONE_STT_API_KEY", "sk-test")
    monkeypatch.setenv("KEYSTONE_STT_MODEL", "Systran/faster-whisper-large-v3")
    oa = load_config(yaml_file)
    assert oa.stt.backend == "openai"
    assert oa.stt.base_url == "http://gpu:8000/v1"
    assert oa.stt.api_key == "sk-test"
    assert oa.stt.model == "Systran/faster-whisper-large-v3"  # passed through verbatim


def test_stt_cuda_encoder_accepts_quoted_yaml_false(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text('stt:\n  cuda_encoder: "false"\n', encoding="utf-8")
    assert load_config(path, use_env=False).stt.cuda_encoder is False


def test_stt_config_validation_errors(tmp_path):
    for mutate, msg in (
        (lambda c: setattr(c.stt, "backend", "nope"), "stt.backend"),
        (lambda c: setattr(c.stt, "model", "whisper-huge"), "stt.model"),
        (lambda c: setattr(c.stt, "quantization", "q2"), "stt.quantization"),
        (lambda c: (setattr(c.stt, "backend", "openai"), setattr(c.stt, "enabled", True)), "base_url"),
        (lambda c: setattr(c.stt, "max_audio_seconds", 0), "max_audio_seconds"),
    ):
        cfg = Config(state_dir=tmp_path / "state")
        cfg.device.advertise_ip = "127.0.0.1"
        mutate(cfg)
        with pytest.raises(ValueError, match=re.escape(msg)):
            cfg.resolve_defaults()


def test_create_transcriber_backends(tmp_path):
    cfg = _stt_config(tmp_path)
    assert isinstance(create_transcriber(cfg.stt), WhisperOnnxTranscriber)
    cfg.stt.backend = "openai"
    cfg.stt.base_url = "http://127.0.0.1:9/v1"
    assert isinstance(create_transcriber(cfg.stt), OpenAICompatibleTranscriber)
    cfg.stt.backend = "whisper.cpp"
    with pytest.raises(ValueError):
        create_transcriber(cfg.stt)


# ---------------------------------------------------------------------------------------------
# Control: getInfo / getTaskQueueInfo / speechToText dispatch
# ---------------------------------------------------------------------------------------------


def test_get_info_support_tts_flag(tmp_path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.resolve_defaults()
    ctl = _control(cfg, tmp_path)
    ff_off = ctl.get_info()["featureFlags"]
    assert ff_off["supportTts"] == {"enabled": False, "version": "v1"}
    assert ff_off["supportStt"] == {"enabled": False, "version": "v1"}
    cfg.stt.enabled = True
    ff_on = ctl.get_info()["featureFlags"]
    assert ff_on["supportTts"] == {"enabled": True, "version": "v1"}
    assert ff_on["supportStt"] == {"enabled": True, "version": "v1"}


async def test_task_queue_info_reports_ui_auto_stt(tmp_path):
    cfg = _stt_config(tmp_path)
    counts = {"queued": 3, "active": 2, "stt": 2}
    ctl = _control(cfg, tmp_path, queue=lambda: counts)
    out = await ctl._dispatch_command("getTaskQueueInfo", {})
    assert out["UI_AUTO_STT"] == 2
    assert out["UI_AUTO_RAM"] == 3
    assert out["UI_TASK_NUM"] == 5
    assert set(out) == {
        "UI_AUDIO_RAM",
        "UI_AUTO_FACE_ENHANCE",
        "UI_AUTO_RAM",
        "UI_AUTO_STT",
        "UI_MANUAL_FACE_ENHANCE",
        "UI_TASK_NUM",
    }
    # Legacy queue_status without the stt key still works (all RAM)
    ctl2 = _control(cfg, tmp_path, queue=lambda: {"queued": 1, "active": 0})
    out2 = await ctl2._dispatch_command("getTaskQueueInfo", {})
    assert (out2["UI_AUTO_STT"], out2["UI_AUTO_RAM"], out2["UI_TASK_NUM"]) == (0, 1, 1)


async def test_control_dispatches_speech_to_text(tmp_path):
    cfg = _stt_config(tmp_path)
    seen: list[dict] = []

    async def handler(env):
        seen.append(env)
        return {"status": "queued", "operation": "speechToText"}

    ctl = _control(cfg, tmp_path, handler=handler)
    body = {"camera": "cam1", "event": "evt1", "reqUrl": "/x", "resUrl": "/y"}
    out = await ctl._dispatch_command("speechToText", body)
    assert out == {"status": "queued", "operation": "speechToText"}
    assert seen == [{"command": "speechToText", "payload": body}]

    cfg.stt.enabled = False
    with pytest.raises(CommandError) as err:
        await ctl._dispatch_command("speechToText", body)
    assert err.value.code == 95


# ---------------------------------------------------------------------------------------------
# Worker admission / priority / per-category accounting
# ---------------------------------------------------------------------------------------------


async def test_worker_admits_stt_with_priority_and_counts(tmp_path):
    cfg = _stt_config(tmp_path)
    worker = _worker(cfg, _FakeTranscriber())
    base = "https://127.0.0.1:7444"
    await worker.submit(
        {
            "command": "recognizeKeyFrames",
            "payload": {
                "ramType": "multipleImages",
                "camera": "c",
                "event": "e0",
                "resUrl": f"{base}/internal/aiprocessors/recognize-anything",
            },
        }
    )
    out = await worker.submit(
        {
            "command": "speechToText",
            "payload": {
                "camera": "c",
                "event": "e1",
                "channel": 0,
                "start": 1_000,
                "end": 6_000,
                "type": "rotating",
                "format": "mp4",
                "skipVideo": True,
                "createEvent": False,
                "reqUrl": "/internal/aiprocessors/video/export?camera=c&format=mp4&skipVideo=true",
                "resUrl": "/internal/aiprocessors/speech-to-text",
            },
        }
    )
    assert out == {"status": "queued", "operation": "speechToText"}
    status = worker.status()
    assert status["queued"] == 2
    assert status["stt"] == 1 and status["sttQueued"] == 1 and status["sttActive"] == 0

    first = worker._queue.get_nowait()
    assert first.operation == "speechToText"  # outranks retroactive indexImages
    assert first.res_url == "https://127.0.0.1:7444/internal/aiprocessors/speech-to-text"
    assert first.deadline - first.admitted_at == pytest.approx(120.0)

    with pytest.raises(ValueError, match="reqUrl"):
        await worker.submit({"command": "speechToText", "payload": {"camera": "c", "event": "e"}})

    disabled = _worker(cfg, None)
    cfg.stt.allowed_cameras = ["another-camera"]
    with pytest.raises(ValueError, match="disabled"):
        await disabled.submit(
            {"command": "speechToText", "payload": {"camera": "c", "event": "e", "reqUrl": "/x"}}
        )
    assert disabled.status()["sttSkipped"] == {"camera": 0}


@pytest.mark.parametrize("field", ["camera", "event", "reqUrl"])
async def test_worker_rejects_whitespace_stt_fields_before_queueing(tmp_path, field):
    cfg = _stt_config(tmp_path)
    cfg.stt.allowed_cameras = ["another-camera"]
    worker = _worker(cfg, _FakeTranscriber())
    body = {"camera": "cam", "event": "evt", "reqUrl": "/export", field: " \t "}
    with pytest.raises(ValueError, match=field):
        await worker.submit({"command": "speechToText", "payload": body})
    assert worker.status()["queued"] == 0
    assert worker.status()["sttSkipped"] == {"camera": 0}


@pytest.mark.parametrize("backend", [OpenAICompatibleTranscriber, WhisperOnnxTranscriber])
@pytest.mark.parametrize("kwargs", [{}, {"camera_id": "cam-indoor"}])
async def test_stt_camera_allowlist_precedes_http_and_model_loading(tmp_path, backend, kwargs):
    cfg = SttConfig(
        model_dir=str(tmp_path), auto_download=False, allowed_cameras=["CAM-OUTDOOR"],
    )
    transcriber = backend(cfg)
    try:
        with pytest.raises(CameraNotAllowedError, match="speech-to-text"):
            await transcriber.transcribe(np.zeros(16_000, dtype=np.float32), **kwargs)
        assert transcriber.last_error is None
        assert transcriber.transcriptions == 0
    finally:
        await transcriber.close()


# ---------------------------------------------------------------------------------------------
# Audio extraction
# ---------------------------------------------------------------------------------------------


@needs_ffmpeg
async def test_extract_audio_variants(tmp_path):
    audio = await extract_audio(FFMPEG, _make_av_mp4(tmp_path, 2.0))
    assert audio.dtype == np.float32
    assert abs(audio.size - 32_000) < 1_600  # 2 s at 16 kHz mono (AAC priming tolerance)
    assert float(np.abs(audio).max()) > 0.1

    trimmed = await extract_audio(FFMPEG, _make_av_mp4(tmp_path, 2.0), max_seconds=0.5)
    assert abs(trimmed.size - 8_000) < 400

    audio_only = await extract_audio(FFMPEG, _make_audio_only_mp4(tmp_path))
    assert audio_only.size > 20_000

    # Video-only MP4 (camera without a microphone): empty, no exception
    no_audio = await extract_audio(FFMPEG, _make_video_only_mp4(tmp_path))
    assert no_audio.size == 0

    assert (await extract_audio(FFMPEG, b"")).size == 0
    with pytest.raises(AudioExtractionError):
        await extract_audio(FFMPEG, b"definitely not an mp4 file" * 10)


@needs_ffmpeg
async def test_extract_audio_timeout_kills_ffmpeg(tmp_path, monkeypatch):
    # A fake "ffmpeg" that hangs: extract_audio must time out and reap the process.
    script = tmp_path / "slow_ffmpeg.py"
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    wrapper = tmp_path / "slow_ffmpeg"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    with pytest.raises(asyncio.TimeoutError):
        await extract_audio(str(wrapper), b"x" * 100, timeout=0.5)


def test_log_mel_front_end_shapes():
    filters = mel_filters(80)
    assert filters.shape == (80, 201)
    assert np.all(filters >= 0) and np.all(filters.sum(axis=1) > 0)
    t = np.arange(16_000, dtype=np.float32) / 16_000
    mel = log_mel_spectrogram(0.5 * np.sin(2 * np.pi * 440 * t))
    assert mel.shape == (80, 3000) and mel.dtype == np.float32
    assert float(mel.max()) <= 1.6 and float(mel.max() - mel.min()) <= 2.0 + 1e-5  # 8 dB-decade clamp / 4
    assert mel_filters(128).shape == (128, 201)

    silence = np.zeros(48_000, dtype=np.float32)
    tone = np.concatenate([silence, 0.3 * np.ones(16_000, dtype=np.float32)])
    assert first_voiced_sample(silence) is None
    assert first_voiced_sample(tone) == 48_000


# ---------------------------------------------------------------------------------------------
# Segment cleaning / Whisper token splitting / OpenAI parsing
# ---------------------------------------------------------------------------------------------


def test_camera_audio_filters_before_gain_and_keeps_clip_time():
    sr = stt_mod.SAMPLE_RATE
    seconds = np.arange(sr, dtype=np.float32) / sr

    def tone(hz, level):
        return level * np.sin(2 * np.pi * hz * seconds)

    # Constant mic bias plus quiet 15 Hz rumble is too weak after filtering to decode.
    wind = tone(15, 0.004) + 0.12
    assert not stt_mod._prepare_audio(wind)[0].size
    assert not stt_mod._prepare_audio(np.full(sr, 0.4, np.float32))[0].size

    voice = tone(440, 0.025)
    clip = np.pad(voice, (sr, 2 * sr)) + 0.12
    filtered, offset = stt_mod._prepare_audio(clip)
    assert offset == 3 * sr // 4
    assert 1.50 * sr <= filtered.size <= 1.52 * sr
    boosted = stt_mod._normalize_window(filtered)
    assert boosted.dtype == np.float32
    assert np.max(np.abs(boosted)) > np.max(np.abs(filtered))
    loud = stt_mod._normalize_window(voice * 60)
    assert np.max(np.abs(loud)) < 0.95


def test_adaptive_noise_floor_trims_indoor_room_hum_and_skips_re_window(monkeypatch):
    sr = stt_mod.SAMPLE_RATE
    rng = np.random.default_rng(7)
    # Simulate an indoor kitchen clip: 2.5s of -55 dBFS hum, 1.5s of -20 dBFS speech, 4.0s of -55 dBFS hum.
    hum_amp = 0.0018
    lead = (rng.standard_normal(int(2.5 * sr)) * hum_amp).astype(np.float32)
    t = np.arange(int(1.5 * sr), dtype=np.float32) / sr
    speech = (0.14 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    tail = (rng.standard_normal(int(4.0 * sr)) * hum_amp).astype(np.float32)
    clip = np.concatenate([lead, speech, tail])

    trimmed, offset, gate = stt_mod._prepare_audio_with_threshold(clip)
    assert gate > stt_mod.SILENCE_RMS * 2.5
    # Both leading and trailing room hum are trimmed (keeping ~0.25s padding on each side).
    assert 2.1 * sr <= offset <= 2.4 * sr
    assert 1.8 * sr <= trimmed.size <= 2.2 * sr

    # And _transcribe_sync must NOT run a second window on trailing room hum after speech ends.
    tr = WhisperOnnxTranscriber(SttConfig(language="en"))
    tr._n_mels = 80
    tr._encoder = Mock()
    tr._encoder.run.return_value = [np.zeros(1)]
    monkeypatch.setattr(tr, "_decode_window", lambda *_: ([], -0.3, 0.05))
    monkeypatch.setattr(
        tr,
        "_split_segments",
        lambda tokens, off, samples: (
            [SttSegment(round(off * 1000), round(off * 1000) + 1500, "Hello there.")],
            None,
            int(1.6 * sr),
        ),
    )
    # Pad extra trailing room hum onto the clip so single_end < window_samples - 0.5s
    long_clip = np.concatenate([lead, speech, tail, tail])
    segs = tr._transcribe_sync(long_clip)
    assert len(segs) == 1
    assert segs[0].text == "Hello there."
    assert tr._encoder.run.call_count == 1


def test_onnx_transcript_preserves_trim_offset_and_drops_noise_segments(monkeypatch):
    t = WhisperOnnxTranscriber(SttConfig(language="en"))
    t._n_mels = 80
    t._encoder = Mock()
    t._encoder.run.return_value = [np.zeros(1)]
    monkeypatch.setattr(t, "_decode_window", lambda *_: ([], -0.2, 0.75))

    def split(tokens, offset, samples):
        start = round(offset * 1000)
        phrases = ["Thank you.", "Leave it at the gate.", "Bye."]
        return [SttSegment(start, start + 250, text) for text in phrases], None, None

    monkeypatch.setattr(t, "_split_segments", split)
    silence = np.full(16000, 0.2, dtype=np.float32)
    assert t._transcribe_sync(silence) == []
    t._encoder.run.assert_not_called()
    tone = np.sin(np.arange(16000, dtype=np.float32) * 0.2)
    segs = t._transcribe_sync(np.pad(tone, (16000, 16000)))
    assert segs == [SttSegment(750, 1000, "Leave it at the gate.")]


@pytest.mark.parametrize(("text", "uncertain", "reject"), [
    ("Thanks for watching!", False, True), ("Bye.", True, True), ("Thank you.", True, True),
    ("Thank you very much.", True, True), ("Thank you very much.", False, False),
    ("Bye.", False, False), ("Thank you.", False, False), ("UPS", True, False),
    ("Hello", True, False), ("Leave it at the gate", True, False),
    ("Thank you for the package.", True, False), ("Go, go!", False, False),
    ("Please wait! Please wait! Please wait! Please wait!", False, True),
])
def test_hallucination_guard(text, uncertain, reject):
    assert stt_mod._hallucinated_text(text, uncertain) is reject


def test_clean_segments_clamps_and_strips():
    raw = [
        SttSegment(2500, 4000, "  second   line "),
        SttSegment(-120, 900, "Hello there."),
        SttSegment(1000, 800, "end before start"),
        SttSegment(4500, 9999, "past the end"),
        SttSegment(6000, 7000, "starts after clip"),
        SttSegment(100, 200, "   "),
        SttSegment(100, 200, ""),
        {"startMs": float("nan"), "endMs": 1, "text": "nan"},
        {"startMs": 10.6, "endMs": 20.4, "text": "dict ok"},
        {"startMs": 1, "endMs": 2, "text": None},
        "garbage",
    ]
    out = clean_segments(raw, duration_ms=5000)  # type: ignore[arg-type]
    assert out == [
        {"startMs": 0, "endMs": 900, "text": "Hello there."},
        {"startMs": 11, "endMs": 20, "text": "dict ok"},
        {"startMs": 1000, "endMs": 1000, "text": "end before start"},
        {"startMs": 2500, "endMs": 4000, "text": "second line"},
        {"startMs": 4500, "endMs": 5000, "text": "past the end"},
    ]
    assert all(isinstance(s["startMs"], int) and isinstance(s["endMs"], int) for s in out)
    payload = build_stt_payload("cam", "evt", out)
    assert _protect_stt_schema_ok(payload)
    assert _protect_stt_schema_ok(build_stt_payload("cam", "evt", []))
    with pytest.raises(ValueError):
        build_stt_payload("", "evt", [])


@pytest.mark.parametrize("headers", [
    {"x-timestamp": "1699999999500", "x-start-timestamp": "1700000000000"},
    {"x-timestamp": "invalid", "x-start-timestamp": "1699999999500"},
])
def test_export_start_headers_align_cues_to_the_event(headers):
    start = 1_700_000_000_000
    cues = stt_mod.event_stt_segments(
        [SttSegment(0, 400, "Before"), SttSegment(300, 900, "First"), SttSegment(1500, 5000, "Last")],
        4000, headers, start_ms=start, end_ms=start + 2000,
    )
    assert cues == [
        {"startMs": start, "endMs": start + 400, "text": "First"},
        {"startMs": start + 1000, "endMs": start + 2000, "text": "Last"},
    ]


class _FakeTok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(f" w{i}" for i in ids)


def _splitter() -> WhisperOnnxTranscriber:
    t = WhisperOnnxTranscriber(SttConfig(enabled=True))
    t.timestamp_begin = 1000
    t.eot = 999
    t._tokenizer = _FakeTok()
    return t


def test_split_segments_follows_whisper_seek_rules():
    t = _splitter()
    ts = lambda sec: 1000 + int(round(sec / 0.02))  # noqa: E731
    full = 480_000

    # Two closed segments, then a single timestamp ending -> skip the whole window
    toks = [ts(0.0), 1, 2, ts(2.32), ts(7.44), 3, ts(12.16), 999]
    segs, consumed, single_end = t._split_segments(toks, 30.0, full)
    assert [(s.start_ms, s.end_ms, s.text) for s in segs] == [
        (30_000, 32_320, "w1 w2"),
        (37_440, 42_160, "w3"),
    ]
    assert consumed is None and single_end == int(12.16 * 16_000)

    # Ends with a closed pair (cut mid-sentence) -> resume from the last timestamp
    toks = [ts(0.0), 1, ts(10.0), ts(10.0), 2, ts(25.0), ts(25.0), 3]
    segs, consumed, single_end = t._split_segments(toks, 0.0, full)
    assert [s.text for s in segs] == ["w1", "w2"]
    assert consumed == 25 * 16_000 and single_end is None

    # Short final window keeps the unterminated tail
    segs, consumed, _ = t._split_segments(toks, 0.0, 28 * 16_000)
    assert [s.text for s in segs] == ["w1", "w2", "w3"]
    assert segs[-1].end_ms == 28_000 and consumed is None

    # No timestamps at all -> one window-long segment; empty -> nothing
    segs, consumed, _ = t._split_segments([5, 6, 999], 0.0, 64_000)
    assert [(s.start_ms, s.end_ms, s.text) for s in segs] == [(0, 4_000, "w5 w6")]
    assert t._split_segments([999], 0.0, full) == ([], None, None)


def test_parse_openai_segments():
    data = {
        "text": "hello world",
        "segments": [
            {"start": 0.0, "end": 1.25, "text": " hello", "no_speech_prob": 0.01, "avg_logprob": -0.2},
            {"start": 1.25, "end": 2.5, "text": " (wind)", "no_speech_prob": 0.9, "avg_logprob": -1.6},
            {"start": "bad", "end": 3, "text": "x"},
            {"start": 2.5, "end": 3.0, "text": " world"},
        ],
    }
    segs = parse_openai_segments(data, 3.0)
    assert [(s.start_ms, s.end_ms, s.text) for s in segs] == [(0, 1250, " hello"), (2500, 3000, " world")]
    # Plain {"text": ...} (response_format=json servers) -> single whole-clip segment
    assert parse_openai_segments({"text": "hi"}, 2.0) == [SttSegment(0, 2000, "hi")]
    assert parse_openai_segments({"text": "Thanks for watching!"}, 2.0) == []
    assert parse_openai_segments({"text": "  "}, 2.0) == []
    assert parse_openai_segments(["nope"], 2.0) == []

    # Phantom 30 s window overrun hallucination ("Thank you." on a 4.5 s bird clip) must be
    # dropped AND must NOT fall back to top-level data["text"].
    phantom = {
        "text": "Thank you.",
        "segments": [
            {
                "start": 0.59,
                "end": 30.57,
                "text": "Thank you.",
                "avg_logprob": -0.693,
                "compression_ratio": 0.556,
                "no_speech_prob": 0.0,
            }
        ],
    }
    assert parse_openai_segments(phantom, 4.5) == []

    # All segments filtered as no-speech must NOT resurrect via top-level data["text"]
    all_rejected = {
        "text": "Leave it here.",
        "segments": [
            {"start": 0.0, "end": 2.0, "text": "Leave it here.", "no_speech_prob": 0.85, "avg_logprob": -1.5}
        ],
    }
    assert parse_openai_segments(all_rejected, 3.0) == []

    # Confident in-bounds "Thank you." at a door is preserved
    confident_thanks = {
        "text": "Thank you.",
        "segments": [
            {
                "start": 0.8,
                "end": 1.6,
                "text": "Thank you.",
                "avg_logprob": -0.35,
                "compression_ratio": 0.556,
                "no_speech_prob": 0.02,
            }
        ],
    }
    assert parse_openai_segments(confident_thanks, 4.5) == [SttSegment(800, 1600, "Thank you.")]

    # High compression_ratio / repetition loop is dropped
    repetitive = {
        "text": "go go go go go go go go",
        "segments": [
            {"start": 0.0, "end": 2.0, "text": "go go go go go go go go", "compression_ratio": 3.1}
        ],
    }
    assert parse_openai_segments(repetitive, 3.0) == []

    # Long multi-window conversation with ordinary domain-vocabulary reuse across 108 s must NOT
    # be rejected by whole-clip compression ratio (both with and without server compression_ratio).
    base_sentences = [
        "Leaving the delivery package on the front porch bench by the front door.",
        "The delivery truck is parked near the front gate along the side driveway.",
        "Please ring the front door bell if the delivery package needs a signature.",
        "Stacking the heavy delivery box beside the porch railing out of the rain.",
        "Checking the delivery label for the front porch drop near the driveway gate.",
        "Bringing the next delivery box up the front porch steps from the truck.",
    ]
    delivery_sentences = [
        f"{s[:-1]} for order number {100 + i}." for i, s in enumerate(base_sentences * 3)
    ]
    assert stt_mod._compression_ratio(" ".join(delivery_sentences)) > stt_mod.COMPRESSION_RATIO_THRESHOLD
    for include_ratio in (True, False):
        long_conv = {
            "text": " ".join(delivery_sentences),
            "segments": [
                {
                    "start": i * 6.0,
                    "end": (i + 1) * 6.0,
                    "text": text,
                    "avg_logprob": -0.25,
                    "no_speech_prob": 0.01,
                    **({"compression_ratio": 1.02} if include_ratio else {}),
                }
                for i, text in enumerate(delivery_sentences)
            ],
        }
        assert len(parse_openai_segments(long_conv, 108.0)) == 18

    # A repetition loop inside one 30 s window drops only that window, keeping valid later speech
    mixed_windows = {
        "segments": [
            {"start": 0.0, "end": 2.0, "text": "Please wait."},
            {"start": 2.0, "end": 4.0, "text": "Please wait."},
            {"start": 4.0, "end": 6.0, "text": "Please wait."},
            {"start": 6.0, "end": 8.0, "text": "Please wait."},
            {"start": 32.0, "end": 34.5, "text": "Leave it at the porch."},
        ]
    }
    assert parse_openai_segments(mixed_windows, 40.0) == [
        SttSegment(32_000, 34_500, "Leave it at the porch.")
    ]

    # Out-of-clip copies (start >= duration_s) must not poison a valid in-clip cue
    trailing_phantoms = {
        "segments": [
            {"start": 0.5, "end": 2.0, "text": "Please wait."},
            {"start": 5.0, "end": 6.5, "text": "Please wait."},
            {"start": 7.0, "end": 8.5, "text": "Please wait."},
            {"start": 9.0, "end": 10.5, "text": "Please wait."},
        ]
    }
    assert parse_openai_segments(trailing_phantoms, 4.5) == [SttSegment(500, 2000, "Please wait.")]

    # Repetition loop crossing a 30 s wall-clock boundary (e.g., window resumed at 25 s) must be
    # rejected both with Whisper's seek metadata and without it, while preserving unrelated speech.
    cross_boundary_no_seek = {
        "segments": [
            {"start": 0.0, "end": 3.0, "text": "Hello there."},
            {"start": 27.0, "end": 28.0, "text": "Please wait."},
            {"start": 28.0, "end": 29.0, "text": "Please wait."},
            {"start": 30.0, "end": 31.0, "text": "Please wait."},
            {"start": 31.0, "end": 32.0, "text": "Please wait."},
            {"start": 40.0, "end": 43.0, "text": "Leave it at the porch."},
        ]
    }
    assert parse_openai_segments(cross_boundary_no_seek, 45.0) == [
        SttSegment(0, 3000, "Hello there."),
        SttSegment(40_000, 43_000, "Leave it at the porch."),
    ]
    cross_boundary_with_seek = {
        "segments": [
            {"seek": 2500, "start": 27.0, "end": 28.0, "text": "Please wait."},
            {"seek": 2500, "start": 28.0, "end": 29.0, "text": "Please wait."},
            {"seek": 2500, "start": 30.0, "end": 31.0, "text": "Please wait."},
            {"seek": 2500, "start": 31.0, "end": 32.0, "text": "Please wait."},
        ]
    }
    assert parse_openai_segments(cross_boundary_with_seek, 40.0) == []


async def test_openai_compatible_backend_posts_wav(tmp_path):
    received: dict = {}

    async def handler(request: web.Request) -> web.Response:
        received["auth"] = request.headers.get("Authorization")
        reader = await request.multipart()
        while (part := await reader.next()) is not None:
            received[part.name] = await part.read() if part.filename else await part.text()
        return web.json_response(
            {"segments": [{"start": 0.2, "end": 1.1, "text": " Leave it at the door."}]}
        )

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    port = _free_port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    cfg = SttConfig(
        enabled=True,
        backend="openai",
        base_url=f"http://127.0.0.1:{port}",
        api_key="sk-local",
        model="whisper-1",
        language="en",
    )
    t = OpenAICompatibleTranscriber(cfg)
    try:
        assert t.endpoint == f"http://127.0.0.1:{port}/v1/audio/transcriptions"
        segs = await t.transcribe(np.zeros(16_000, dtype=np.float32))
        assert segs == [SttSegment(200, 1100, " Leave it at the door.")]
        assert received["auth"] == "Bearer sk-local"
        assert received["model"] == "whisper-1"
        assert received["response_format"] == "verbose_json"
        assert received["language"] == "en"
        assert received["file"][:4] == b"RIFF" and received["file"][8:12] == b"WAVE"
        assert t.status()["transcriptions"] == 1
        assert await t.transcribe(np.zeros(0, dtype=np.float32)) == []
    finally:
        await t.close()
        await runner.cleanup()


@pytest.fixture
def windowed_stt_clip():
    sr = stt_mod.SAMPLE_RATE
    # The small DC bias is present in the original samples uploaded to the server.
    audio = np.full(20 * sr, 0.05, dtype=np.float32)
    bursts = [(sr // 2, 2 * sr), (19 * sr // 4, 25 * sr // 4), (17 * sr, 18 * sr)]
    for start, end in bursts:
        audio[start:end] += 0.2 * np.sin(2 * np.pi * 440 * np.arange(end - start) / sr)
    return audio, bursts


def test_voiced_windows_skip_silence_and_move_cut_off_speech(windowed_stt_clip):
    audio, bursts = windowed_stt_clip
    sr = stt_mod.SAMPLE_RATE
    assert stt_mod._voiced_windows(np.full_like(audio, 0.05), 5.0) == []
    windows = stt_mod._voiced_windows(audio, 5.0)

    assert bursts[1][0] < 5 * sr < bursts[1][1]
    # The activity gate can add a partial 20 ms frame at either edge of a burst.
    # Padding before the second burst stops at the quiet cut at 4,720 ms.
    assert windows == [
        (start_ms * sr // 1000, end_ms * sr // 1000)
        for start_ms, end_ms in [(250, 2270), (4720, 6510), (16750, 18270)]
    ]


async def test_openai_windowed_requests_original_wav_and_orders_cues(windowed_stt_clip):
    audio, _ = windowed_stt_clip
    sr = stt_mod.SAMPLE_RATE
    audio[19 * sr :] = audio[sr : 2 * sr]  # Voiced samples past the configured cap.
    windows = stt_mod._voiced_windows(audio[: 19 * sr], 5.0)
    texts = ["Leave it at the door.", "I'll get it.", "Thanks for watching."]
    replies = {
        stt_mod.audio_to_wav_bytes(audio[start:end]): i
        for i, (start, end) in enumerate(windows)
    }
    received = []
    last_uploaded = asyncio.Event()

    async def handler(request: web.Request) -> web.Response:
        form = await request.post()
        upload = form["file"]
        assert upload.filename == "audio.wav" and upload.content_type == "audio/wav"
        index = replies[upload.file.read()]
        received.append((index, request.headers.get("Authorization"), {
            key: form[key] for key in form if key != "file"
        }))
        # Hold the first response until the other requests are in flight.
        if index == 0:
            await asyncio.wait_for(last_uploaded.wait(), timeout=2)
        if index == 2:
            last_uploaded.set()
        return web.json_response({"text": texts[index]})

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", handler)
    async with TestServer(app) as server:
        t = OpenAICompatibleTranscriber(SttConfig(
            base_url=str(server.make_url("/v1")), model="fixture-transcribe", api_key="sk-local",
            language="EN", window_seconds=5, max_audio_seconds=19, timeout_seconds=5,
        ))
        try:
            assert await t.transcribe(audio) == [
                SttSegment(round(start * 1000 / sr), round(end * 1000 / sr), text)
                for (start, end), text in zip(windows[:2], texts[:2], strict=True)
            ]
            assert await t.transcribe(np.zeros(sr, dtype=np.float32)) == []
            assert t.status()["windowSeconds"] == 5
            assert t.status()["transcriptions"] == 2
            assert sorted(received) == [
                (index, "Bearer sk-local", {
                    "model": "fixture-transcribe", "response_format": "json", "language": "en",
                })
                for index in range(3)
            ]
        finally:
            await t.close()


@pytest.mark.parametrize(("model", "field"), [
    ("gpt-transcribe", "languages[]"),
    ("gpt-4o-mini-transcribe", "language"),
    ("whisper-1", "language"),
])
async def test_openai_language_hint_field_matches_model(windowed_stt_clip, model, field):
    audio, _ = windowed_stt_clip
    forms = []

    async def handler(request: web.Request) -> web.Response:
        form = await request.post()
        forms.append({key: form.getall(key) for key in form if key != "file"})
        return web.json_response({"text": "Hello there."})

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", handler)
    async with TestServer(app) as server:
        t = OpenAICompatibleTranscriber(SttConfig(
            base_url=str(server.make_url("/v1")), model=model, language="FR", window_seconds=5,
        ))
        try:
            await t.transcribe(audio)
        finally:
            await t.close()
    [other] = {"language", "languages[]"} - {field}
    assert forms
    for form in forms:
        assert form[field] == ["fr"] and other not in form


async def test_openai_windowed_silent_clip_keeps_last_error(windowed_stt_clip):
    audio, _ = windowed_stt_clip

    async def handler(request: web.Request) -> web.Response:
        await request.read()
        return web.json_response({"error": {"message": "Incorrect API key provided."}}, status=401)

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", handler)
    async with TestServer(app) as server:
        t = OpenAICompatibleTranscriber(SttConfig(
            base_url=str(server.make_url("/v1")), model="gpt-transcribe", window_seconds=5,
        ))
        try:
            with pytest.raises(RuntimeError, match="HTTP 401"):
                await t.transcribe(audio)
            assert await t.transcribe(np.zeros(stt_mod.SAMPLE_RATE, dtype=np.float32)) == []
            assert "HTTP 401" in t.status()["lastError"]
        finally:
            await t.close()


@pytest.mark.parametrize(("model", "body", "status", "hint"), [
    ("gpt-transcribe", "Invalid request.", 400, True),
    ("fixture-transcribe", "Unsupported response_format.", 400, True),
    ("fixture-transcribe", "Unsupported timestamps.", 400, True),
    ("whisper-1", "Invalid request.", 400, False),
    ("gpt-transcribe", "Unavailable.", 503, False),
])
async def test_openai_legacy_http_error_window_hint(model, body, status, hint):
    async def handler(request: web.Request) -> web.Response:
        await request.read()
        return web.json_response({"error": {"message": body}}, status=status)

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", handler)
    async with TestServer(app) as server:
        t = OpenAICompatibleTranscriber(SttConfig(base_url=str(server.make_url("/v1")), model=model))
        try:
            with pytest.raises(RuntimeError, match=rf"STT server HTTP {status}:") as exc:
                await t.transcribe(np.zeros(stt_mod.SAMPLE_RATE, dtype=np.float32))
            assert body in str(exc.value)
            assert ("stt.window_seconds" in str(exc.value)) == hint
            assert "RuntimeError:" in t.status()["lastError"]
            assert t.status()["transcriptions"] == 0
        finally:
            await t.close()


# ---------------------------------------------------------------------------------------------
# Model pinning + SHA-256 verification
# ---------------------------------------------------------------------------------------------


def test_whisper_pins_are_immutable_and_complete():
    for name, spec in WHISPER_MODELS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), name
        for rel, digest in spec.sha256.items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest), (name, rel)
        assert stt_mod.normalize_stt_model(name) == name
        for quant in ("int8", "fp32", "fp16", "q4"):
            enc, dec = stt_mod.whisper_model_files(quant)
            assert enc in spec.sha256 and dec in spec.sha256
        assert {"tokenizer.json", "generation_config.json"} <= set(spec.sha256)
    assert WHISPER_MODELS["whisper-base"].revision == "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c"


@pytest.mark.parametrize(("model", "forced", "expected"), [
    ("whisper-small", [[1, None], [2, 50359]], [50258, 50261, 50359]),
    ("whisper-small.en", [[1, 50362]], [50257]),
    ("whisper-base.en", [[1, 50362]], [50257]),
    ("distil-whisper-small.en", None, [50257]),
])
def test_timestamped_decoder_prefix_from_pinned_configs(monkeypatch, model, forced, expected):
    t = WhisperOnnxTranscriber(SttConfig(model=model))
    multilingual = model == "whisper-small"
    sot = 50258 if multilingual else 50257
    ids = {"<|startoftranscript|>": sot, "<|endoftext|>": sot - 1,
           "<|notimestamps|>": sot + 105, "<|0.00|>": sot + 106,
           "<|nocaptions|>": sot + 104}
    t._tokenizer = Mock()
    t._tokenizer.token_to_id.side_effect = ids.get
    t._encoder = Mock()
    t._encoder.get_inputs.return_value = [SimpleNamespace(shape=[1, 80, 3000])]
    t._decoder = Mock()
    t._decoder.get_inputs.return_value = [
        SimpleNamespace(name="past_key_values.0.decoder.key", shape=[1, 8, 0, 64])
    ]
    t._decoder.get_outputs.return_value = [SimpleNamespace(shape=[1, 1, 51865])]
    gen = {"forced_decoder_ids": forced}
    if multilingual:
        gen["lang_to_id"] = {"<|en|>": 50259, "<|de|>": 50261}
    t._init_vocab(gen)
    assert t.no_timestamps in t.suppress_ids and t.timestamp_begin not in t.suppress_ids
    if not multilingual:
        assert t._detect_language(np.empty(0)) == "en"
    run = Mock(return_value=(np.zeros((1, len(expected), 51865)), {}))
    monkeypatch.setattr(t, "_run_decoder", run)
    monkeypatch.setattr(stt_mod, "MAX_TOKENS_PER_WINDOW", 0)
    hidden = np.empty(0)
    t._decode_window(hidden, "de", 16000)
    run.assert_called_once_with(expected, hidden, None)


def test_openvino_int8_encoder_failure_keeps_cpu_fallback(tmp_path, monkeypatch, caplog):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    t = WhisperOnnxTranscriber(SttConfig(model_dir=str(tmp_path), quantization="int8"))
    (tmp_path / "generation_config.json").write_text("{}")
    monkeypatch.setattr(t, "_ensure_files_sync", lambda: None)
    monkeypatch.setattr(Tokenizer, "from_file", lambda _: None)
    monkeypatch.setattr(t, "_init_vocab", lambda _: None)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [stt_mod.OPENVINO_EP, stt_mod.CPU_EP])
    cpu = Mock()
    cpu.get_providers.return_value = [stt_mod.CPU_EP]
    create = Mock(side_effect=[RuntimeError("the graph is not acyclic"), cpu, cpu])
    monkeypatch.setattr(ort, "InferenceSession", create)
    t._load_sync()
    assert t.status()["encoderProvider"] == t.status()["decoderProvider"] == stt_mod.CPU_EP
    assert "the graph is not acyclic" in caplog.text
    assert "set stt.quantization to fp16 or fp32" in caplog.text


def test_openvino_int8_encoder_skips_gpu_warning_when_acceleration_disabled(
    tmp_path, monkeypatch, caplog
):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    from keystone.config import AccelerationConfig

    t = WhisperOnnxTranscriber(
        SttConfig(model_dir=str(tmp_path), quantization="int8"),
        acceleration=AccelerationConfig(enabled=False, provider="auto"),
    )
    (tmp_path / "generation_config.json").write_text("{}")
    monkeypatch.setattr(t, "_ensure_files_sync", lambda: None)
    monkeypatch.setattr(Tokenizer, "from_file", lambda _: None)
    monkeypatch.setattr(t, "_init_vocab", lambda _: None)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [stt_mod.OPENVINO_EP, stt_mod.CPU_EP])
    cpu = Mock()
    cpu.get_providers.return_value = [stt_mod.CPU_EP]
    create = Mock(side_effect=[cpu, cpu])
    monkeypatch.setattr(ort, "InferenceSession", create)
    with caplog.at_level("WARNING"):
        t._load_sync()
    assert t.status()["encoderProvider"] == t.status()["decoderProvider"] == stt_mod.CPU_EP
    assert "set stt.quantization to fp16 or fp32" not in caplog.text


@pytest.mark.parametrize(
    ("devices", "warned"),
    [((("CPU", "CPU"),), False), ((("CPU", "CPU"), ("GPU.0", "Intel GPU")), True)],
)
def test_openvino_int8_encoder_gpu_warning_needs_an_openvino_gpu(
    tmp_path, monkeypatch, caplog, devices, warned
):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    from keystone import ort_runtime

    t = WhisperOnnxTranscriber(SttConfig(model_dir=str(tmp_path), quantization="int8"))
    (tmp_path / "generation_config.json").write_text("{}")
    monkeypatch.setattr(t, "_ensure_files_sync", lambda: None)
    monkeypatch.setattr(Tokenizer, "from_file", lambda _: None)
    monkeypatch.setattr(t, "_init_vocab", lambda _: None)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [stt_mod.OPENVINO_EP, stt_mod.CPU_EP])
    monkeypatch.setattr(
        ort_runtime, "probe_openvino_status", lambda: ort_runtime.OpenVinoProbeResult(devices)
    )
    cpu = Mock()
    cpu.get_providers.return_value = [stt_mod.CPU_EP]
    sessions = [RuntimeError("the graph is not acyclic"), cpu, cpu] if warned else [cpu, cpu]
    create = Mock(side_effect=sessions)
    monkeypatch.setattr(ort, "InferenceSession", create)
    with caplog.at_level("WARNING"):
        t._load_sync()
    assert t.status()["encoderProvider"] == stt_mod.CPU_EP
    first_provider = create.call_args_list[0].kwargs["providers"][0]
    assert first_provider == (stt_mod.OPENVINO_EP if warned else stt_mod.CPU_EP)
    assert ("set stt.quantization to fp16 or fp32" in caplog.text) is warned


def test_rejected_fp16_decoder_retries_only_decoder(tmp_path, monkeypatch):
    from tokenizers import Tokenizer

    from keystone.ort_runtime import CPU_EP, OPENVINO_EP, guard_session

    encoder = f"{OPENVINO_EP}(GPU)"
    t = WhisperOnnxTranscriber(SttConfig(model_dir=str(tmp_path), quantization="fp16"))
    (tmp_path / "generation_config.json").write_text("{}")
    monkeypatch.setattr(t, "_ensure_files_sync", lambda: None)
    monkeypatch.setattr(t, "_ensure_file", lambda rel: tmp_path / rel)
    monkeypatch.setattr(Tokenizer, "from_file", lambda _: None)
    monkeypatch.setattr(t, "_init_vocab", lambda _: None)
    create = Mock(side_effect=[
        (guard_session(Mock(), label="stt:test:encoder", provider=encoder), encoder),
        RuntimeError("Subgraph output (logits) is an outer scope value being returned directly."),
        (guard_session(Mock(), label="stt:test:decoder", provider=CPU_EP), CPU_EP),
    ])
    monkeypatch.setattr(stt_mod, "create_onnx_session", create)
    t._load_sync()
    assert [(c.args[0].name, c.kwargs["allow_openvino"]) for c in create.call_args_list] == [
        ("encoder_model_fp16.onnx", True),
        ("decoder_model_merged_fp16.onnx", False),
        ("decoder_model_merged.onnx", False),
    ]
    assert t.status()["decoderQuantization"] == "fp32"
    assert t.status()["encoderProvider"] == "OpenVINOExecutionProvider(GPU)"


def test_whisper_download_uses_pinned_revision_and_sha(tmp_path, monkeypatch):
    calls: list[tuple[str, Path, str | None]] = []

    def fake_download(url, dest, expected_sha256):
        calls.append((url, dest, expected_sha256))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")

    monkeypatch.setattr(stt_mod, "_download_pinned", fake_download)
    t = WhisperOnnxTranscriber(SttConfig(enabled=True, model_dir=str(tmp_path / "m")))
    t._ensure_files_sync()
    spec = WHISPER_MODELS["whisper-base"]
    assert [c[1].relative_to(tmp_path / "m").as_posix() for c in calls] == [
        "tokenizer.json",
        "generation_config.json",
        "onnx/encoder_model_int8.onnx",
        "onnx/decoder_model_merged_int8.onnx",
    ]
    for url, dest, digest in calls:
        rel = dest.relative_to(tmp_path / "m").as_posix()
        assert url == f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{rel}"
        assert digest == spec.sha256[rel]

    calls.clear()
    t._ensure_files_sync()  # already present -> no network
    assert calls == []

    offline = WhisperOnnxTranscriber(
        SttConfig(enabled=True, model_dir=str(tmp_path / "empty"), auto_download=False)
    )
    with pytest.raises(FileNotFoundError):
        offline._ensure_files_sync()


async def test_sha256_mismatch_rejects_download(tmp_path):
    payload = b"fake whisper weights" * 100

    async def serve(_request: web.Request) -> web.Response:
        return web.Response(body=payload)

    app = web.Application()
    app.router.add_get("/model.onnx", serve)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    port = _free_port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    url = f"http://127.0.0.1:{port}/model.onnx"
    try:
        good = tmp_path / "good" / "model.onnx"
        await asyncio.to_thread(stt_mod._download_pinned, url, good, hashlib.sha256(payload).hexdigest())
        assert good.read_bytes() == payload

        bad = tmp_path / "bad" / "model.onnx"
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            await asyncio.to_thread(stt_mod._download_pinned, url, bad, "0" * 64)
        assert not bad.exists()
        assert not bad.with_suffix(".onnx.part").exists()
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------------------------
# Worker -> Protect /internal/aiprocessors/speech-to-text callback
# ---------------------------------------------------------------------------------------------


class _MockProtectMedia:
    """Plain-HTTP stand-in for Protect's :7444 video export + speech-to-text callback."""

    def __init__(self, media: bytes, fail_first: int = 0) -> None:
        self.media = media
        self.fail_first = fail_first
        self.export_queries: list[dict[str, str]] = []
        self.callbacks: list[dict] = []
        self.callback_event = asyncio.Event()
        self.runner: web.AppRunner | None = None
        self.port = 0

    async def export(self, request: web.Request) -> web.Response:
        self.export_queries.append(dict(request.query))
        if len(self.export_queries) <= self.fail_first:
            return web.Response(status=404, text="clip not flushed yet")
        return web.Response(body=self.media, content_type="video/mp4")

    async def callback(self, request: web.Request) -> web.Response:
        # Protect 7.3.74 checks Content-Type === "application/json" strictly
        if request.headers.get("Content-Type") != "application/json":
            return web.json_response({"error": "bad content type"}, status=415)
        body = await request.json()
        if not _protect_stt_schema_ok(body):
            return web.json_response({"error": "zod validation failed"}, status=400)
        self.callbacks.append(body)
        self.callback_event.set()
        return web.json_response({"success": True})

    async def __aenter__(self) -> _MockProtectMedia:
        app = web.Application()
        app.router.add_get("/internal/aiprocessors/video/export", self.export)
        app.router.add_post("/internal/aiprocessors/speech-to-text", self.callback)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        self.port = _free_port()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        return self

    async def __aexit__(self, *exc) -> None:
        assert self.runner is not None
        await self.runner.cleanup()

    def stt_body(self, event: str = "evt-1") -> dict:
        base = f"http://127.0.0.1:{self.port}"
        return {
            "camera": "cam-1",
            "event": event,
            "channel": 0,
            "start": 1_700_000_000_000,
            "end": 1_700_000_005_000,
            "type": "rotating",
            "format": "mp4",
            "skipVideo": True,
            "createEvent": False,
            "reqUrl": f"{base}/internal/aiprocessors/video/export?camera=cam-1&channel=0"
            "&start=1700000000000&end=1700000005000&type=rotating&format=mp4&skipVideo=true",
            "resUrl": f"{base}/internal/aiprocessors/speech-to-text",
        }


async def _run_one_job(worker: WorkerService, body: dict) -> None:
    worker._export_retry_delays = (0.0, 0.01, 0.02)
    worker._session = aiohttp.ClientSession()
    loop_task = asyncio.create_task(worker._worker_loop())
    try:
        await worker.submit({"command": "speechToText", "payload": body})
        await asyncio.wait_for(worker._queue.join(), timeout=30)
    finally:
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
        await worker._session.close()


@needs_ffmpeg
async def test_worker_speech_to_text_posts_protect_payload(tmp_path):
    cfg = _stt_config(tmp_path)
    fake = _FakeTranscriber(
        [
            SttSegment(-30, 1_200, " Hi, is anyone home? "),
            SttSegment(1_500, 1_600, "   "),
            SttSegment(2_000, 99_000, "I'll leave it by the gate."),
        ]
    )
    worker = _worker(cfg, fake)
    async with _MockProtectMedia(_make_audio_only_mp4(tmp_path, duration=5), fail_first=1) as protect:
        body = protect.stt_body()
        await _run_one_job(worker, body)
        start = body["start"]
        assert len(protect.export_queries) == 2  # transient 404 retried
        q = protect.export_queries[-1]
        assert q["skipVideo"] == "true" and q["format"] == "mp4"
        assert protect.callbacks == [
            {
                "camera": "cam-1",
                "event": "evt-1",
                "stt": [
                    {"startMs": start, "endMs": start + 1_200, "text": "Hi, is anyone home?"},
                    {"startMs": start + 2_000, "endMs": body["end"], "text": "I'll leave it by the gate."},
                ],
            }
        ]
    assert fake.calls and fake.calls[0] > 16_000
    status = worker.status()
    assert status["sttCompleted"] == 1 and status["sttSegments"] == 2 and status["stt"] == 0
    assert worker.recent_events[0]["type"] == "speechToText"
    assert "leave it by the gate" in worker.recent_events[0]["transcript"]


@needs_ffmpeg
async def test_worker_speech_to_text_no_audio_and_failure_still_answer(tmp_path):
    cfg = _stt_config(tmp_path)

    # Camera without a microphone: video-only export -> stt [] and no transcription call
    fake = _FakeTranscriber([SttSegment(0, 100, "should not be used")])
    worker = _worker(cfg, fake)
    async with _MockProtectMedia(_make_video_only_mp4(tmp_path)) as protect:
        await _run_one_job(worker, protect.stt_body("evt-silent"))
        assert protect.callbacks == [{"camera": "cam-1", "event": "evt-silent", "stt": []}]
    assert fake.calls == []
    assert worker.status()["sttEmpty"] == 1 and worker.status()["sttFailed"] == 0

    # Transcriber crash -> still close out the Protect task with an empty transcript
    boom = _FakeTranscriber(exc=RuntimeError("onnx exploded"))
    worker2 = _worker(cfg, boom)
    async with _MockProtectMedia(_make_audio_only_mp4(tmp_path)) as protect:
        await _run_one_job(worker2, protect.stt_body("evt-err"))
        assert protect.callbacks == [{"camera": "cam-1", "event": "evt-err", "stt": []}]
    assert worker2.status()["sttFailed"] == 1 and worker2.status()["failed"] == 1


# ---------------------------------------------------------------------------------------------
# Synthetic end-to-end loopback: mock Protect adopts Keystone and dispatches speechToText
# ---------------------------------------------------------------------------------------------


class _NullEmbedder:
    model_name = "clip-ViT-L-14"
    dimensions = 768
    active_provider = "none"

    async def prepare(self) -> None:
        return None

    async def embed_text(self, text: str) -> list[float]:
        return [0.0] * 768

    async def embed_image_crops(self, image_bytes: bytes, regions):
        return [[0.0] * 768 for _ in regions]

    async def close(self) -> None:
        return None


class _NullVision:
    enabled = False

    async def close(self) -> None:
        return None


@needs_ffmpeg
@pytest.mark.parametrize("restrict_cameras", [False, True])
async def test_e2e_loopback_speech_to_text(tmp_path, restrict_cameras, caplog):
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    from keystone.app import KeystoneRuntime
    from keystone.tls import (
        build_server_ssl_context,
        cert_fingerprint_sha256,
        ensure_device_certificate,
    )
    from keystone.ucp4 import decode_message, make_request, make_response

    audio_mp4 = _make_audio_only_mp4(tmp_path)
    ctrl_cert, ctrl_key = ensure_device_certificate(tmp_path / "ctrl", "021122334466", "127.0.0.1")
    ctrl_ssl = build_server_ssl_context(ctrl_cert, ctrl_key)
    ctrl_fp = cert_fingerprint_sha256(
        x509.load_pem_x509_certificate(ctrl_cert.read_bytes()).public_bytes(serialization.Encoding.DER)
    )
    control_port, media_port, mgmt_port = _free_port(), _free_port(), _free_port()

    ws_holder: dict = {}
    responses: dict[str, object] = {}
    control_ready = asyncio.Event()
    callbacks: list[dict] = []
    callback_event = asyncio.Event()
    export_queries: list[dict] = []

    async def ws_control(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if request.headers.get("x-token") != "stt-token" and request.headers.get("x-adopted") != "true":
            await ws.close(code=1008)
            return ws
        ws_holder["ws"] = ws
        async for frame in ws:
            if frame.type != aiohttp.WSMsgType.BINARY:
                continue
            msg = decode_message(frame.data)
            if msg.header.get("action") == "timeSync":
                t0 = msg.body["t0"]
                await ws.send_bytes(make_response(msg.header["id"], {"t0": t0, "t1": t0, "t2": t0}))
                control_ready.set()
            elif msg.header.get("type") == "response":
                responses[msg.header["id"]] = msg
        return ws

    async def export(request: web.Request) -> web.Response:
        export_queries.append(dict(request.query))
        return web.Response(body=audio_mp4, content_type="video/mp4")

    async def stt_callback(request: web.Request) -> web.Response:
        assert request.headers.get("Content-Type") == "application/json"
        body = await request.json()
        assert _protect_stt_schema_ok(body)
        callbacks.append(body)
        callback_event.set()
        return web.json_response({"success": True})

    ctrl_app = web.Application()
    ctrl_app.router.add_get("/", ws_control)
    media_app = web.Application()
    media_app.router.add_get("/internal/aiprocessors/video/export", export)
    media_app.router.add_post("/internal/aiprocessors/speech-to-text", stt_callback)
    runners = []
    for app, port in ((ctrl_app, control_port), (media_app, media_port)):
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port, ssl_context=ctrl_ssl).start()
        runners.append(runner)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = control_port
    cfg.controller.media_port = media_port
    cfg.controller.control_fingerprint = ctrl_fp
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.mgmt_port = mgmt_port
    cfg.device.discovery_enabled = False
    cfg.embeddings.enabled = False
    cfg.vision.provider = "disabled"
    cfg.web.enabled = False
    cfg.stt.enabled = True
    if restrict_cameras:
        cfg.stt.allowed_cameras = ["CAM:GATE"]

    fake = _FakeTranscriber([SttSegment(100, 1_400, "Package for you.")])
    runtime = KeystoneRuntime(cfg, embedder=_NullEmbedder(), vision=_NullVision(), stt=fake)  # type: ignore[arg-type]
    await runtime.start()
    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=ctx)) as sess:
            async with sess.get(f"https://127.0.0.1:{mgmt_port}/api/info") as r:
                info = await r.json()
                assert info["featureFlags"]["supportTts"] == {"enabled": True, "version": "v1"}
            async with sess.post(
                f"https://127.0.0.1:{mgmt_port}/api/adopt",
                json={
                    "username": "ubnt",
                    "password": "ubnt",
                    "protocol": "wss",
                    "mode": 0,
                    "token": "stt-token",
                    "hosts": [f"127.0.0.1:{control_port}"],
                },
            ) as r:
                assert r.status == 200
        await asyncio.wait_for(control_ready.wait(), timeout=10)

        ws: web.WebSocketResponse = ws_holder["ws"]
        body = {
            "camera": "cam-gate",
            "event": "evt-stt-1",
            "channel": 0,
            "start": 1_700_000_000_000,
            "end": 1_700_000_003_000,
            "type": "rotating",
            "format": "mp4",
            "skipVideo": True,
            "createEvent": False,
            "reqUrl": "/internal/aiprocessors/video/export?camera=cam-gate&channel=0"
            "&start=1700000000000&end=1700000003000&type=rotating&format=mp4&skipVideo=true",
            "resUrl": "/internal/aiprocessors/speech-to-text",
        }
        req_id, frame = make_request("speechToText", body)
        await ws.send_bytes(frame)
        await asyncio.wait_for(callback_event.wait(), timeout=20)

        ack = responses[req_id]
        assert ack.header["errorCode"] == 0  # type: ignore[attr-defined]
        assert ack.body == {"status": "queued", "operation": "speechToText"}  # type: ignore[attr-defined]
        assert export_queries[0]["skipVideo"] == "true"
        assert callbacks == [
            {
                "camera": "cam-gate",
                "event": "evt-stt-1",
                "stt": [{"startMs": 1_700_000_000_100, "endMs": 1_700_000_001_400, "text": "Package for you."}],
            }
        ]

        # The mock receives the callback before the worker finishes saving the transcript.
        assert runtime.worker is not None
        await asyncio.wait_for(runtime.worker._queue.join(), timeout=5)
        assert runtime.history.latest_events()[0]["transcript"] == "Package for you."

        q_id, q_frame = make_request("getTaskQueueInfo", {})
        await ws.send_bytes(q_frame)
        for _ in range(100):
            if q_id in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[q_id].body["UI_AUTO_STT"] == 0  # type: ignore[attr-defined]

        status = runtime.get_status()
        assert status["stt"]["enabled"] is True
        assert status["stt"]["completed"] == 1 and status["stt"]["segments"] == 1
        assert status["worker"]["sttCompleted"] == 1
        assert status["worker"]["sttSkipped"] == {"camera": 0}
        assert fake.cameras == ["cam-gate"]

        if restrict_cameras:
            caplog.clear()
            worker = runtime.worker
            recent = (list(worker.recent_events), list(worker.recent_activity))
            with caplog.at_level(logging.INFO, logger="keystone.worker"):
                for camera, req_camera, logged_cam in (
                    ("cam-indoor", "cam-indoor", "cam-indoor"),
                    ("-:-", "-:-", "-:-"),
                    ("cam-gate", "cam-indoor", "cam-indoor"),
                ):
                    callback_event.clear()
                    event = f"excluded-{camera}-{req_camera}"
                    excluded = {
                        **body,
                        "camera": camera,
                        "event": event,
                        "reqUrl": body["reqUrl"].replace("camera=cam-gate", f"camera={req_camera}"),
                    }
                    _, frame = make_request("speechToText", excluded)
                    await ws.send_bytes(frame)
                    await asyncio.wait_for(callback_event.wait(), timeout=5)
                    await asyncio.wait_for(worker._queue.join(), timeout=5)
                    assert callbacks[-1] == {"camera": camera, "event": event, "stt": []}
                    assert f"Skipping speechToText event={event} cam={logged_cam} reason=camera" in caplog.messages
            assert len(export_queries) == 1 and fake.cameras == ["cam-gate"]
            assert (list(worker.recent_events), list(worker.recent_activity)) == recent
            status = worker.status()
            assert status["sttSkipped"] == {"camera": 3}
            assert status["sttCompleted"] == status["sttSegments"] == status["completed"] == 1
            assert status["sttFailed"] == status["sttEmpty"] == status["failed"] == 0
            assert all(record.levelno < logging.WARNING for record in caplog.records)
    finally:
        await runtime.stop()
        for runner in runners:
            await runner.cleanup()


# ---------------------------------------------------------------------------------------------
# Optional real Whisper ONNX inference (set KEYSTONE_STT_TEST_MODEL_DIR to a whisper-base dir)
# ---------------------------------------------------------------------------------------------

_REAL_MODEL_DIR = os.environ.get("KEYSTONE_STT_TEST_MODEL_DIR", "")


@pytest.mark.skipif(not _REAL_MODEL_DIR, reason="KEYSTONE_STT_TEST_MODEL_DIR not set")
@needs_ffmpeg
async def test_real_whisper_onnx_transcription(tmp_path):
    say = shutil.which("say")
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    wav = tmp_path / "speech.wav"
    sentence = "Hello, this is a delivery. I am leaving the package at the front door."
    if say:
        aiff = tmp_path / "speech.aiff"
        subprocess.run([say, "-o", str(aiff), sentence], check=True)
        _ffmpeg("-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav))
    elif espeak:
        subprocess.run([espeak, "-w", str(wav), sentence], check=True)
    else:
        pytest.skip("No TTS engine (say / espeak-ng) available to synthesize speech")
    mp4 = tmp_path / "speech.mp4"
    _ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=3", "-i", str(wav),
            "-filter_complex", "[0][1]concat=n=2:v=0:a=1", "-c:a", "aac", str(mp4))

    cfg = SttConfig(enabled=True, model_dir=_REAL_MODEL_DIR, auto_download=False, language="")
    t = WhisperOnnxTranscriber(cfg)
    audio = await extract_audio(FFMPEG, mp4.read_bytes())
    segs = clean_segments(await t.transcribe(audio), int(audio.size / 16))
    text = " ".join(s["text"] for s in segs).lower()
    assert "delivery" in text and "package" in text and "front door" in text
    assert segs[0]["startMs"] >= 2_500  # leading 3 s of silence is skipped, not hallucinated
    assert json.loads(json.dumps(build_stt_payload("c", "e", segs)))["stt"] == segs
