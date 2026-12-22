"""Native Intel GPU Whisper inference for the Protect AI Key."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from keystone_perception.vlm import CameraNotAllowedError

from . import ort_runtime
from .aiport_audio import WINDOW_SAMPLES, SileroVadDetector, SileroVadStreamState
from .config import AccelerationConfig, SttConfig
from .ort_runtime import GPU_WATCHDOG, OPENVINO_EP, forces_cpu, guard_session, probe_openvino_status
from .stt import SAMPLE_RATE, SttSegment, _normalize_window, parse_openai_segments

LOG = logging.getLogger(__name__)
_DEVICE = "GPU"
_PROVIDER = f"{OPENVINO_EP}({_DEVICE})"
_VAD_THRESHOLD = 0.35
_VAD_MIN_FRAMES = 3  # 96 ms of evidence, enough to reject an isolated noise spike.
_VAD_MAX_FRAME_GAP = 5  # Keep nearby voiced frames together through short consonants.
_CONTEXT_SAMPLES = 5 * SAMPLE_RATE // 4  # Keep the words around the VAD boundaries intact.


def _speech_regions(vad: SileroVadDetector, audio: np.ndarray) -> list[tuple[int, int]]:
    # Apply the same bounded gain used by ONNX Whisper, only to the VAD input.
    signal = np.pad(_normalize_window(audio), (0, -audio.size % WINDOW_SAMPLES))
    voiced = np.flatnonzero(vad.infer_frames_sync(SileroVadStreamState(), signal) >= _VAD_THRESHOLD)
    groups = np.split(voiced, np.flatnonzero(np.diff(voiced) > _VAD_MAX_FRAME_GAP) + 1)
    return [
        (int(group[0]) * WINDOW_SAMPLES, min(audio.size, (int(group[-1]) + 1) * WINDOW_SAMPLES))
        for group in groups if group.size >= _VAD_MIN_FRAMES
    ]


def _decode_ranges(regions: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for start, end in regions:
        left, right = max(0, start - _CONTEXT_SAMPLES), min(size, end + _CONTEXT_SAMPLES)
        if ranges and left <= ranges[-1][1]:
            ranges[-1] = ranges[-1][0], right
        else:
            ranges.append((left, right))
    return ranges


class OpenVinoWhisperTranscriber:
    """One GenAI pipeline on one thread, with CPU Silero gating before GPU inference."""

    name = "openvino"

    def __init__(
        self, config: SttConfig, acceleration: AccelerationConfig | None, *, vad_model_dir: Path,
    ) -> None:
        self.config = config
        self.acceleration = acceleration
        self.model_dir = Path(config.model_dir).expanduser()
        self.label = f"stt:{self.model_dir.name}"
        self.vad = SileroVadDetector(model_dir=vad_model_dir, auto_download=config.auto_download)
        self._session: Any = None
        self._generation: Any = None
        self._slot = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="keystone-stt-ov")
        self._closed = False
        self.last_error: str | None = None
        self.transcriptions = 0
        self.last_elapsed_ms = 0
        self.total_elapsed_ms = 0
        self.vad_skipped = 0
        self.load_seconds: float | None = None

    def _load_sync(self) -> None:
        if self._session is not None:
            return  # A previous caller can time out while the executor finishes loading.
        started = time.monotonic()
        if not (self.model_dir / "openvino_encoder_model.xml").is_file():
            raise FileNotFoundError(f"stt.model_dir is not an exported OpenVINO Whisper folder: {self.model_dir}")
        if forces_cpu(self.acceleration, self.label):
            raise RuntimeError("Native OpenVINO STT requires GPU inference, but acceleration forces CPU")
        probe = probe_openvino_status()
        if not any(device.split(".", 1)[0] == _DEVICE for device, _ in (probe.devices or ())):
            raise RuntimeError(f"Native OpenVINO STT requires an available GPU: {probe.error or 'GPU not detected'}")
        try:
            import openvino_genai
        except ImportError as exc:
            raise RuntimeError("stt.backend openvino requires openvino-genai") from exc

        generation = openvino_genai.WhisperGenerationConfig(self.model_dir / "generation_config.json")
        language = self.config.language
        if language and language != "auto":
            generation.language = f"<|{language}|>"
            if generation.language not in generation.lang_to_id:
                raise ValueError(f"stt.language {language!r} is not supported by this Whisper export")
        else:
            generation.language = None
        generation.task = "transcribe"
        generation.return_timestamps = True
        generation.num_beams = 1
        generation.do_sample = False
        generation.max_length = 448
        pipeline = openvino_genai.WhisperPipeline(self.model_dir, _DEVICE)
        self._generation = generation
        hang_options = {}
        if self.config.timeout_seconds > 60:
            hang_options["hang_timeout_s"] = max(
                ort_runtime._GPU_RUN_HANG_TIMEOUT_S, float(self.config.timeout_seconds) + 60.0,
            )
        self._session = guard_session(
            SimpleNamespace(run=pipeline.generate), label=self.label, provider=_PROVIDER, **hang_options,
        )
        self.last_error = None
        self.load_seconds = round(time.monotonic() - started, 2)
        LOG.info("Native OpenVINO STT ready (%s, device=%s, VAD=Silero CPU, %.2fs)",
                 self.model_dir.name, _DEVICE, self.load_seconds)

    async def _prepare_locked(self) -> None:
        if self._closed:
            raise RuntimeError("Native OpenVINO STT is closed")
        try:
            if GPU_WATCHDOG.suspended:
                raise RuntimeError("Native OpenVINO STT GPU suspended after repeated device losses")
            if self._session is None:
                await self.vad.prepare()
                await asyncio.get_running_loop().run_in_executor(self._executor, self._load_sync)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise

    async def prepare(self) -> None:
        async with self._slot:
            await self._prepare_locked()

    def _decode_sync(self, audio: np.ndarray, cancelled: threading.Event) -> tuple[list[SttSegment], bool]:
        regions = _speech_regions(self.vad, audio)
        output: list[SttSegment] = []
        for start, end in _decode_ranges(regions, audio.size):
            if cancelled.is_set():
                break
            result = self._session.run(audio[start:end].tolist(), self._generation)
            # Use the same timestamp and text filters as the OpenAI-compatible Whisper backend.
            chunks = result.chunks or ()
            if not chunks and any(text.strip() for text in result.texts):
                raise RuntimeError("OpenVINO Whisper returned text without segment timestamps")
            duration_s = (end - start) / SAMPLE_RATE
            segments = []
            for i, cue in enumerate(chunks):
                end_ts = cue.end_ts
                if end_ts == -1:  # GenAI leaves a cue open when speech is cut off.
                    end_ts = duration_s
                    for following in chunks[i + 1:]:
                        if cue.start_ts < following.start_ts < duration_s:
                            end_ts = following.start_ts
                            break
                segments.append({"start": cue.start_ts, "end": end_ts, "text": cue.text})
            offset = round(1000 * start / SAMPLE_RATE)
            clip_end = round(1000 * end / SAMPLE_RATE)
            for cue in parse_openai_segments({"segments": segments}, duration_s):
                begin, finish = offset + cue.start_ms, min(clip_end, offset + cue.end_ms)
                if finish > begin and any(
                    finish * SAMPLE_RATE > left * 1000 and begin * SAMPLE_RATE < right * 1000
                    for left, right in regions
                ):
                    output.append(SttSegment(begin, finish, cue.text.strip()))
        return output, not regions

    async def transcribe(self, audio: np.ndarray, *, camera_id: str | None = None) -> list[SttSegment]:
        if not self.config.allows_camera(camera_id):
            raise CameraNotAllowedError(f"Camera {camera_id!r} is not allowed for speech-to-text")
        audio = np.asarray(audio, dtype=np.float32)[:int(self.config.max_audio_seconds * SAMPLE_RATE)]
        if not audio.size:
            return []
        async with self._slot:
            await self._prepare_locked()
            started = time.monotonic()
            cancelled = threading.Event()
            try:
                segments, skipped = await asyncio.get_running_loop().run_in_executor(
                    self._executor, self._decode_sync, audio, cancelled,
                )
            except asyncio.CancelledError:
                # GenAI cannot stream/cancel timestamp decoding mid-call. Stop before the next range.
                cancelled.set()
                raise
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise
            self.last_error = None
            self.transcriptions += 1
            self.vad_skipped += skipped
            self.last_elapsed_ms = round((time.monotonic() - started) * 1000)
            self.total_elapsed_ms += self.last_elapsed_ms
            return segments

    def status(self) -> dict[str, Any]:
        ready = self._session is not None and not self._closed and not GPU_WATCHDOG.suspended
        return {
            "backend": self.name,
            "model": self.model_dir.name,
            "device": _DEVICE if ready else None,
            "language": self.config.language or "auto",
            "ready": ready,
            "encoderProvider": _PROVIDER if ready else "unloaded",
            "decoderProvider": _PROVIDER if ready else "unloaded",
            "vad": "silero",
            "vadSkipped": self.vad_skipped,
            "loadSeconds": self.load_seconds,
            "lastError": self.last_error,
            "transcriptions": self.transcriptions,
            "lastElapsedMs": self.last_elapsed_ms,
            "avgElapsedMs": round(self.total_elapsed_ms / self.transcriptions) if self.transcriptions else 0,
        }

    async def close(self) -> None:
        self._closed = True
        await asyncio.to_thread(self._executor.shutdown, cancel_futures=True)
        self._session = self._generation = None
