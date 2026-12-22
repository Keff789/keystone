"""Speech-to-text for UniFi Protect's native ``speechToText`` AI task (featureFlag ``supportTts``).

Backends, selected by ``stt.backend``:

* ``onnx`` (default): OpenAI Whisper (MIT) run locally with the onnxruntime + numpy + tokenizers
  dependencies Keystone already has. Encoder / merged-decoder ONNX exports come from the
  ``onnx-community/whisper-*`` Hugging Face repos, pinned to an immutable commit and verified by
  SHA-256 on download. Log-mel features, timestamp-constrained greedy decoding, language
  detection, and no-speech gating are implemented here in numpy (no torch / transformers).
  Prefer fp16 or fp32 encoder graphs for OpenVINO GPU. The merged decoder runs on CPU.
* ``openvino``: local Whisper via OpenVINO GenAI on an Intel GPU, with Silero speech detection.
* ``openai``: any OpenAI-compatible ``POST /v1/audio/transcriptions`` server (OpenAI,
  speaches / faster-whisper-server, whisper.cpp server, LocalAI, ...) for users with a GPU box.

Protect contract (``/internal/aiprocessors/speech-to-text``)::

    {"camera": str, "event": str, "stt": [{"startMs": int, "endMs": int, "text": str}, ...]}

Protect stores ``startMs`` and ``endMs`` verbatim as Unix epoch milliseconds. Whisper returns
clip-relative offsets, which we anchor to the first exported audio sample for playback.
Empty / whitespace-only segments are dropped, and a clip with no audio track or
no speech still produces ``stt: []`` so Protect marks the task done instead of timing out.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import math
import re
import threading
import time
import wave
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import aiohttp
import numpy as np
from keystone_perception.vlm import CameraNotAllowedError

from .config import AccelerationConfig, SttConfig
from .ort_runtime import (
    CPU_EP,
    OPENVINO_EP,
    create_onnx_session,
    normalize_accel_provider,
    openvino_targets_gpu,
    probe_openvino_devices,
    session_provider_label,
)

LOG = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SECONDS = 30
N_SAMPLES = CHUNK_SECONDS * SAMPLE_RATE  # 480,000 samples per 30 s window
N_FRAMES = N_SAMPLES // HOP_LENGTH  # 3,000 mel frames per window
TIME_PRECISION = 0.02  # seconds per timestamp token
MAX_TOKENS_PER_WINDOW = 224
NO_SPEECH_THRESHOLD = 0.6
LOGPROB_THRESHOLD = -1.0
COMPRESSION_RATIO_THRESHOLD = 2.4
SILENCE_RMS = 1e-3  # ~-60 dBFS activity floor, measured before gain

# --------------------------------------------------------------------------------------------
# Pinned Whisper ONNX exports. Every file is fetched from an immutable commit and SHA-256
# verified; LFS hashes match the Hugging Face API "lfs.sha256" values for that commit.
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WhisperModelSpec:
    repo: str
    revision: str
    sha256: dict[str, str]


WHISPER_MODELS: dict[str, WhisperModelSpec] = {
    "whisper-tiny": WhisperModelSpec(
        repo="onnx-community/whisper-tiny",
        revision="ff4177021cc41f7db950912b73ea4fdf7d01d8e7",
        sha256={
            "tokenizer.json": "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
            "generation_config.json": "f5c67e5a4f7102f8cb4d058bc95da276bbc19eeec997267c3bb0f25ef68facd1",
            "onnx/encoder_model.onnx": "6642befb640f950d4a8cbbd17834d59e7e75f575b81ccf213e06b050623ab1dd",
            "onnx/decoder_model_merged.onnx": "8d20f4157407006e871d63ca0a3c54dddd7db33dfc4ee076960f1f8b2763ce3e",
            "onnx/encoder_model_fp16.onnx": "fc4bf9f3fadc450b128c3ef0711a4e61a55797447b6a700abe7fb97d9f549518",
            "onnx/decoder_model_merged_fp16.onnx": "a1aac8aa5f4e9e835e343025edf5e4d1644ab6f629c0f8c21e121868e60b3f6c",
            "onnx/encoder_model_int8.onnx": "03ff3c99ce804f79a42afd6212c9492eb75e55625926de66f8fc192e9567d336",
            "onnx/decoder_model_merged_int8.onnx": "25e807a962b6349356d0ea5d0dfe530b7e5bf0e2a484aeca0359d03143faddd3",
            "onnx/encoder_model_q4.onnx": "45a55cedf1ff46606520f5938ed40c94bd4f6b38beb2a646eed8636225342488",
            "onnx/decoder_model_merged_q4.onnx": "a7573efde84f7d018d59e50e7f860c03e26623d68e23eb6037b76135367e72eb",
        },
    ),
    "whisper-base": WhisperModelSpec(
        repo="onnx-community/whisper-base",
        revision="27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c",
        sha256={
            "tokenizer.json": "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
            "generation_config.json": "61070cf8de25b1e9256e8e102ded49d8d24a8369ed36ef84fdf21549e68125a0",
            "onnx/encoder_model.onnx": "a9f3b752833b49e880dec91ee5b6d936112be7c3ea07c221024ba493439f46fe",
            "onnx/decoder_model_merged.onnx": "514903744bb1b45803ec571af99b31110491c6f77b0a154825866995fb124b73",
            "onnx/encoder_model_fp16.onnx": "ffba51b20185377c1b89362b1128148d0132de936a32b200af973da2a11a5369",
            "onnx/decoder_model_merged_fp16.onnx": "2078fb08b753e3a74120e6a52446eef1b98f6152d1da43658731367a93fd71a4",
            "onnx/encoder_model_int8.onnx": "ca6177401f86a2c6b4dc5f7fc02fbca680678906bd0c22f6d89f0b80f124253f",
            "onnx/decoder_model_merged_int8.onnx": "fa3ef9902734ce5ae6f9ef2bdb2ba9a6c4b5785b09f4f420ce036573dc9d090b",
            "onnx/encoder_model_q4.onnx": "9d4e9c31e8559e71de3e0e49d60b830951484699ef53747a4a06261bbbc8cb88",
            "onnx/decoder_model_merged_q4.onnx": "09f83b71ceedc97dab1d90b914715dc532a646a147abda11d83c64867b7c319c",
        },
    ),
    "whisper-small": WhisperModelSpec(
        repo="onnx-community/whisper-small",
        revision="36050c46d777d46dc4b5f43f6d90574fc38f8732",
        sha256={
            "tokenizer.json": "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
            "generation_config.json": "f538b28220c6a6d6f1af1458d4141cacb4ef4963df3de98a19490440c412ddf0",
            "onnx/encoder_model.onnx": "b37cd6625dc36f9178ec7539a1876b9680ea26a910097e092be39dc766320c7b",
            "onnx/decoder_model_merged.onnx": "6ed5e35feaba79ad2e89b368ddc7b4ddaa3c00b4c37a664375d3428a76fecc6a",
            "onnx/encoder_model_fp16.onnx": "5549cd8666ff4b694ceb128bfa48b95bdcceec29075cf2c2212f90002cc058de",
            "onnx/decoder_model_merged_fp16.onnx": "22aba6c7f5193701cbe1519051b6ef097eb530ad6887b7093065ec59b830f61d",
            "onnx/encoder_model_int8.onnx": "2601c9eb2d345c5916d4576d36f663a7c96589740fb2273828c48c3fc2c7db75",
            "onnx/decoder_model_merged_int8.onnx": "ec07c3cbb64172c39791e26ee870a65ac22b458c36722bfe2776b3dbf741e0c9",
            "onnx/encoder_model_q4.onnx": "9f088ad0fe15ba2cf094c9fb22ac7fe1111fc9ef317c1e4d1f6a3bca38a931ba",
            "onnx/decoder_model_merged_q4.onnx": "795c61b344576719c2b249cc9911c78b4cc552c8c6a5407be21a3380a0791b13",
        },
    ),
    "whisper-base.en": WhisperModelSpec(
        repo="onnx-community/whisper-base.en",
        revision="51eefc0af78b103839eda9e7e4f4186acc6517fe",
        sha256={
            "tokenizer.json": "5eb60cec1e77aeeb6869a2bb5a8e01a84c3fe5d072d75369343021fe6f5310d0",
            "generation_config.json": "3479b1f44a07e41db799e22599222fee5816738036def94a39841cb9cdbb4120",
            "onnx/encoder_model.onnx": "1cc86302d480b061452d348638064383ab41b6f3333ddd0e423532d14edaf535",
            "onnx/decoder_model_merged.onnx": "e98d168e2d82e7fb4fabcceabc4ec8ef986c864ddd5fc66ff3ef1410cd2c5cff",
            "onnx/encoder_model_fp16.onnx": "572e94410d027b338fe74b73cccb335cc4f649485ae0b8e36663971f8bdfec7d",
            "onnx/decoder_model_merged_fp16.onnx": "4a8583383487d28da3318109cc18897ab779ee68d304edefb92dcef784263073",
            "onnx/encoder_model_int8.onnx": "3d4c91680a8050bc13b8fd0f9acc9deb19f6e535c83bbf58f13b2c7bbcdf8e8d",
            "onnx/decoder_model_merged_int8.onnx": "dd4761a3f7add26afda3512abff4706920404c2517e85a9f2ff090b0c0987909",
            "onnx/encoder_model_q4.onnx": "e7e6d1103e14c9c0beb838eaa011f8bcdbfb3abc7f15a87edae1373ff5a6d678",
            "onnx/decoder_model_merged_q4.onnx": "7770ac574b71a704191ec52becac42b4a4126af26f54ed653f31c8f16af31f99",
        },
    ),
    "whisper-small.en": WhisperModelSpec(
        repo="onnx-community/whisper-small.en",
        revision="482fb8ba081b6e906f92efe103622316b2a0cc69",
        sha256={
            "tokenizer.json": "5eb60cec1e77aeeb6869a2bb5a8e01a84c3fe5d072d75369343021fe6f5310d0",
            "generation_config.json": "5490747ca976d6b3765280a0697d66489020c2afa6e754244d9cd093e1639331",
            "onnx/encoder_model.onnx": "695836adae236d456605813b548bdab33df8924587e2252d7eba01cdfeb015b3",
            "onnx/decoder_model_merged.onnx": "12ac13a2dc4bd3ed56012bc63caa1cee67ca71d6a608d1a436fb5f4b5df1460e",
            "onnx/encoder_model_fp16.onnx": "719a2f2d4450fef5bba1cf9df585336ddd1fddcf2ed0011a274d89609b25ccd2",
            "onnx/decoder_model_merged_fp16.onnx": "f4b26aff43daef317ab0ceb856c8c0598cd68e8e8f8292cc02319d641aa4b966",
            "onnx/encoder_model_int8.onnx": "0a143c26b5aa5f549bef89a9363a56a5610a00985afe1e56443a71852bd642d4",
            "onnx/decoder_model_merged_int8.onnx": "29132c41903c252d0f2b9e59ee1e7d75f7d0b64d37f3e36d1ecc4a1a1af62953",
            "onnx/encoder_model_q4.onnx": "937cd280efefc108f405908a03bf126e5a507a2676e358038be36e777e220ad3",
            "onnx/decoder_model_merged_q4.onnx": "86a8c61d69876771dda2717b6f7037deb4f55dbc54fac9d6c13520036e4ba88f",
        },
    ),
    "distil-whisper-small.en": WhisperModelSpec(
        repo="onnx-community/distil-small.en",
        revision="69be759f982d1d4c5b8a987d4140752742619bd0",
        sha256={
            "tokenizer.json": "c9c77688528c0509abbd41873edab16384b8f041531b1d3092ab4d1d83a02a50",
            "generation_config.json": "ef5b12f82dfc48930897d96c7ab7cbc86e521078015e27052badc281bca52d63",
            "onnx/encoder_model.onnx": "695836adae236d456605813b548bdab33df8924587e2252d7eba01cdfeb015b3",
            "onnx/decoder_model_merged.onnx": "5f09205122ad04ae860f365ea361dd2af72c63599cbb0061d9ffd0dd17bca03b",
            "onnx/encoder_model_fp16.onnx": "719a2f2d4450fef5bba1cf9df585336ddd1fddcf2ed0011a274d89609b25ccd2",
            "onnx/decoder_model_merged_fp16.onnx": "04fef292d4654620788ee335d98e201d8160247c0ae376b319040d2a73da4e84",
            "onnx/encoder_model_int8.onnx": "0a143c26b5aa5f549bef89a9363a56a5610a00985afe1e56443a71852bd642d4",
            "onnx/decoder_model_merged_int8.onnx": "fdeac2c9dd3a468c5f3eb875b21f90f4a291e94599f7db66ceba573bfaf0ec20",
            "onnx/encoder_model_q4.onnx": "937cd280efefc108f405908a03bf126e5a507a2676e358038be36e777e220ad3",
            "onnx/decoder_model_merged_q4.onnx": "fd4974f6f7037ea27c6c5c6cb77615b2c7b4e21bd65832696e32f392a47f9433",
        },
    ),
}
DEFAULT_WHISPER_MODEL = "whisper-base"
WHISPER_QUANTIZATIONS = {"int8": "_int8", "fp32": "", "fp16": "_fp16", "q4": "_q4"}
STT_BACKENDS = ("onnx", "openai", "openvino")


def normalize_stt_model(value: str) -> str:
    key = (value or "").strip().lower().removeprefix("openai/")
    if not key:
        return DEFAULT_WHISPER_MODEL
    if key not in WHISPER_MODELS and not key.startswith("whisper-"):
        key = f"whisper-{key}"
    if key not in WHISPER_MODELS:
        raise ValueError(f"stt.model must be one of {sorted(WHISPER_MODELS)} (got {value!r})")
    return key


def normalize_stt_quantization(value: str) -> str:
    key = (value or "int8").strip().lower()
    key = {"float16": "fp16", "float32": "fp32", "q8": "int8", "quantized": "int8"}.get(key, key)
    if key not in WHISPER_QUANTIZATIONS:
        raise ValueError(f"stt.quantization must be one of {sorted(WHISPER_QUANTIZATIONS)} (got {value!r})")
    return key


def whisper_model_files(quantization: str) -> tuple[str, str]:
    suffix = WHISPER_QUANTIZATIONS[normalize_stt_quantization(quantization)]
    return f"onnx/encoder_model{suffix}.onnx", f"onnx/decoder_model_merged{suffix}.onnx"


# --------------------------------------------------------------------------------------------
# Segments + Protect payload
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SttSegment:
    start_ms: int
    end_ms: int
    text: str


def clean_segments(
    segments: list[SttSegment] | list[dict[str, Any]], duration_ms: int | None = None
) -> list[dict[str, Any]]:
    """Normalize segments into Protect's ``stt`` array (clip-relative int ms, non-empty text)."""
    out: list[dict[str, Any]] = []
    limit = max(0, int(duration_ms)) if duration_ms is not None and duration_ms > 0 else None
    for seg in segments:
        if isinstance(seg, SttSegment):
            start, end, text = seg.start_ms, seg.end_ms, seg.text
        elif isinstance(seg, dict):
            start, end, text = seg.get("startMs"), seg.get("endMs"), seg.get("text")
        else:
            continue
        if not isinstance(text, str):
            continue
        text = " ".join(text.split())
        if not text:
            continue
        try:
            s = float(start)
            e = float(end)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(s) or not math.isfinite(e):
            continue
        s_ms = max(0, int(round(s)))
        e_ms = max(s_ms, int(round(e)))
        if limit is not None:
            if s_ms >= limit and limit > 0:
                continue
            s_ms = min(s_ms, limit)
            e_ms = min(max(e_ms, s_ms), limit)
        out.append({"startMs": s_ms, "endMs": e_ms, "text": text})
    out.sort(key=lambda seg: (seg["startMs"], seg["endMs"]))
    return out


def export_start_ms(headers: Mapping[str, str]) -> int | None:
    """Wall-clock time of an export's first sample, as Protect reports it in the response headers.

    Protect starts an export at the nearest sample it can decode from, not at the requested
    ``start``, so clip-relative positions must be anchored here rather than to the request.
    """
    for key in ("x-timestamp", "x-start-timestamp"):
        value = headers.get(key, "")
        if re.fullmatch(r"[1-9][0-9]{0,15}", value):
            return int(value)
    return None


def event_stt_segments(
    raw: list[SttSegment], audio_ms: int, headers: Mapping[str, str], *, start_ms: int, end_ms: int
) -> list[dict[str, Any]]:
    """Anchor clip-relative cues to the export clock and intersect them with the event."""
    origin = export_start_ms(headers) or start_ms
    if origin <= 0:
        raise ValueError("Missing audio export start timestamp")
    cues = []
    for segment in clean_segments(raw, audio_ms):
        start = max(start_ms, origin + segment["startMs"])
        end = origin + segment["endMs"]
        if end_ms > 0:
            end = min(end_ms, end)
        if end > start:
            cues.append({"startMs": start, "endMs": end, "text": segment["text"]})
    return cues


def build_stt_payload(camera: str, event: str, segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Protect zod schema: camera/event non-empty strings + stt[{startMs, endMs, text}]."""
    if not camera or not event:
        raise ValueError("speechToText payload requires non-empty camera and event ids")
    return {"camera": str(camera), "event": str(event), "stt": list(segments)}


# --------------------------------------------------------------------------------------------
# Audio extraction (ffmpeg -> 16 kHz mono float32)
# --------------------------------------------------------------------------------------------

_NO_AUDIO_MARKERS = (
    "does not contain any stream",
    "matches no streams",
    "output file is empty",
)


class AudioExtractionError(RuntimeError):
    pass


async def extract_audio(
    ffmpeg_path: str,
    media: bytes,
    *,
    max_seconds: float = 120.0,
    timeout: float = 60.0,
) -> np.ndarray:
    """Decode the first audio stream of ``media`` (MP4/any ffmpeg input) to 16 kHz mono float32.

    Returns an empty array when the container has no audio stream. The subprocess is killed and
    reaped on timeout or cancellation.
    """
    if not media:
        return np.zeros(0, dtype=np.float32)
    import tempfile

    with tempfile.TemporaryDirectory(prefix="keystone-stt-") as tmpdir:
        src = Path(tmpdir) / "clip.mp4"
        src.write_bytes(media)  # MP4 moov atoms may trail the data; a seekable file is safest
        args = [
            ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-map",
            "0:a:0?",
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            *(["-t", f"{max_seconds:.3f}"] if max_seconds and max_seconds > 0 else []),
            "-f",
            "f32le",
            "-",
        ]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=5)
            raise
    err = stderr.decode("utf-8", "ignore").strip()
    if proc.returncode != 0:
        if any(marker in err.lower() for marker in _NO_AUDIO_MARKERS):
            return np.zeros(0, dtype=np.float32)
        raise AudioExtractionError(f"ffmpeg audio extract exited {proc.returncode}: {err[:200]}")
    usable = len(stdout) - (len(stdout) % 4)
    audio = np.frombuffer(stdout[:usable], dtype="<f4").astype(np.float32, copy=True)
    np.nan_to_num(audio, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    return audio


def audio_to_wav_bytes(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


# --------------------------------------------------------------------------------------------
# Whisper log-mel front end (numpy port of openai/whisper audio.py)
# --------------------------------------------------------------------------------------------


def _hz_to_mel(freqs: np.ndarray) -> np.ndarray:
    """Slaney mel scale (librosa htk=False)."""
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = np.asarray(freqs, dtype=np.float64)
    mels = freqs / f_sp
    log_t = freqs >= min_log_hz
    mels[log_t] = min_log_mel + np.log(freqs[log_t] / min_log_hz) / logstep
    return mels


def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mels = np.asarray(mels, dtype=np.float64)
    freqs = f_sp * mels
    log_t = mels >= min_log_mel
    freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    return freqs


_MEL_CACHE: dict[int, np.ndarray] = {}


def mel_filters(n_mels: int = 80) -> np.ndarray:
    """librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels) with Slaney area normalization."""
    cached = _MEL_CACHE.get(n_mels)
    if cached is not None:
        return cached
    n_freqs = N_FFT // 2 + 1
    fftfreqs = np.linspace(0, SAMPLE_RATE / 2, n_freqs)
    mel_pts = _mel_to_hz(np.linspace(_hz_to_mel(np.array([0.0]))[0], _hz_to_mel(np.array([SAMPLE_RATE / 2]))[0], n_mels + 2))
    fdiff = np.diff(mel_pts)
    ramps = mel_pts[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_pts[2 : n_mels + 2] - mel_pts[:n_mels])
    weights *= enorm[:, None]
    out = weights.astype(np.float32)
    _MEL_CACHE[n_mels] = out
    return out


def log_mel_spectrogram(audio: np.ndarray, n_mels: int = 80) -> np.ndarray:
    """Whisper log-mel features for one 30 s window -> float32 (n_mels, 3000)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.shape[0] < N_SAMPLES:
        audio = np.pad(audio, (0, N_SAMPLES - audio.shape[0]))
    else:
        audio = audio[:N_SAMPLES]
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (padded.shape[0] - N_FFT) // HOP_LENGTH
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, N_FFT),
        strides=(padded.strides[0] * HOP_LENGTH, padded.strides[0]),
        writeable=False,
    )
    spec = np.fft.rfft(frames * window, axis=1)
    magnitudes = (np.abs(spec) ** 2).T[:, :-1]  # (201, 3000): Whisper drops the last frame
    mel = mel_filters(n_mels) @ magnitudes.astype(np.float32)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


_RMS_FRAME = SAMPLE_RATE // 50  # 20 ms
_TRIM_PAD = SAMPLE_RATE // 4
# Impulse response for the one-pole 90 Hz high-pass y[n] = a*(y[n-1] + x[n] - x[n-1]).
# Convolve the differences in NumPy, truncating the exponential tail below -100 dB.
_HP_POLE = math.exp(-2 * math.pi * 90 / SAMPLE_RATE)
_HP_LENGTH = math.ceil(math.log(1e-5) / math.log(_HP_POLE))
_HP_DECAY = (_HP_POLE ** np.arange(1, _HP_LENGTH + 1)).astype(np.float32)


def _frame_rms(audio: np.ndarray) -> np.ndarray:
    if not audio.size:
        return np.empty(0, dtype=np.float32)
    squares = np.square(audio, dtype=np.float32)
    starts = np.arange(0, audio.size, _RMS_FRAME)
    return np.sqrt(np.add.reduceat(squares, starts) / np.minimum(_RMS_FRAME, audio.size - starts))


def first_voiced_sample(audio: np.ndarray, start: int = 0, threshold: float = SILENCE_RMS) -> int | None:
    """Index of the first 20 ms frame at/after ``start`` whose RMS reaches ``threshold``."""
    hits = np.flatnonzero(_frame_rms(audio[start:]) >= threshold)
    return None if not hits.size else start + int(hits[0]) * _RMS_FRAME


def _activity_threshold(rms: np.ndarray) -> float:
    """Adaptive voice-activity floor that adapts above steady indoor/outdoor ambient hum.

    Indoor cameras commonly sit at -56..-48 dBFS ambient room hum, which exceeds the static
    -60 dBFS ``SILENCE_RMS`` floor. When the clip contains distinct speech peaks above a
    steady background floor, raise the gate to 2.5x the 20th-percentile ambient floor
    (bounded so continuous-speech clips and quiet whispers are never erased).
    """
    if not rms.size:
        return SILENCE_RMS
    peak = float(rms.max())
    floor = float(np.percentile(rms, 20))
    if peak > floor * 2.5:
        ambient_gate = min(floor, 0.015) * 2.5
        return max(SILENCE_RMS, min(ambient_gate, peak * 0.35))
    return SILENCE_RMS


def _highpass_audio(audio: np.ndarray) -> np.ndarray:
    centered = audio - np.float32(audio.mean(dtype=np.float64))
    delta = np.diff(centered, prepend=centered[:1])
    return np.convolve(delta, _HP_DECAY, mode="full")[: audio.size]


def _prepare_audio_with_threshold(audio: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Remove DC/rumble, trim quiet ends above ambient noise floor, and return offset + gate."""
    if not audio.size:
        return audio, 0, SILENCE_RMS
    filtered = _highpass_audio(audio)
    rms = _frame_rms(filtered)
    threshold = _activity_threshold(rms)
    active = np.flatnonzero(rms >= threshold)
    if not active.size:
        return filtered[:0], 0, threshold
    start = max(0, int(active[0]) * _RMS_FRAME - _TRIM_PAD)
    end = (int(active[-1]) + 1) * _RMS_FRAME + _TRIM_PAD
    return filtered[start:end], start, threshold


def _prepare_audio(audio: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove DC and rumble, trim quiet ends, and return the original clip offset in samples."""
    trimmed, start, _ = _prepare_audio_with_threshold(audio)
    return trimmed, start


def _voiced_windows(audio: np.ndarray, window_seconds: float) -> list[tuple[int, int]]:
    """Find quiet cuts and return padded voiced ranges in the original clip."""
    if not audio.size:
        return []
    rms = _frame_rms(_highpass_audio(audio))
    active = np.flatnonzero(rms >= _activity_threshold(rms))
    if not active.size:
        return []

    pad = math.ceil(_TRIM_PAD / _RMS_FRAME)
    start = max(0, int(active[0]) - pad)
    end = min(rms.size, int(active[-1]) + 1 + pad)
    one_second = SAMPLE_RATE // _RMS_FRAME
    window = round(window_seconds * one_second)
    ranges = []
    while start < end:
        cut = end
        nominal = start + window
        if nominal <= end - one_second:
            lo = max(start + one_second, nominal - one_second)
            hi = min(end - one_second, nominal + one_second)
            nearby = rms[lo : hi + 1]
            quietest = np.flatnonzero(nearby == nearby.min()) + lo
            cut = int(quietest[np.abs(quietest - nominal).argmin()])
        first, after_last = np.searchsorted(active, [start, cut])
        if first < after_last:
            voiced_start = int(active[first]) * _RMS_FRAME
            voiced_end = (int(active[after_last - 1]) + 1) * _RMS_FRAME
            ranges.append((
                max(start * _RMS_FRAME, voiced_start - _TRIM_PAD),
                min(audio.size, cut * _RMS_FRAME, voiced_end + _TRIM_PAD),
            ))
        start = cut
    return ranges


def _normalize_window(window: np.ndarray) -> np.ndarray:
    # Limit gain on quiet camera noise and keep isolated transients below full scale.
    rms = max(SILENCE_RMS, float(np.sqrt(np.mean(window ** 2))))
    peak = max(SILENCE_RMS, float(np.max(np.abs(window))))
    gain = min(4.0, 0.08 / rms, 1.0 / peak)
    return 0.95 * np.tanh(window * (gain / 0.95))


def _hallucinated_text(text: str, uncertain: bool) -> bool:
    words = re.findall(r"\w+", text.casefold())
    phrase = " ".join(words)
    if not words or phrase in {"thanks for watching", "thank you for watching"}:
        return True
    # Both are common at doors too. Keep confident, standalone thanks and farewells.
    if uncertain and phrase in {"thank you", "thank you very much", "bye"}:
        return True
    # A whole segment stuck repeating the same word or short phrase.
    return any(
        len(words) % size == 0 and words == words[:size] * (len(words) // size)
        for size in range(1, min(8, len(words) // 4) + 1)
    )


def _compression_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    return len(raw) / max(1, len(zlib.compress(raw)))


def _is_repetitive_window(
    segments: list[SttSegment], uncertain: bool, *, check_compression: bool = True
) -> bool:
    text_all = " ".join(s.text.strip() for s in segments if s.text.strip())
    if not text_all:
        return False
    if check_compression and _compression_ratio(text_all) > COMPRESSION_RATIO_THRESHOLD:
        return True
    return len(segments) > 1 and _hallucinated_text(text_all, uncertain)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max()
    return x - m - math.log(np.exp(x - m).sum())


# --------------------------------------------------------------------------------------------
# Transcribers
# --------------------------------------------------------------------------------------------


class Transcriber(Protocol):
    name: str

    async def prepare(self) -> None: ...
    async def transcribe(self, audio: np.ndarray, *, camera_id: str | None = None) -> list[SttSegment]: ...
    def status(self) -> dict[str, Any]: ...
    async def close(self) -> None: ...


def _download_pinned(url: str, dest: Path, expected_sha256: str | None) -> None:
    from .embedder import _download_file

    _download_file(url, dest, expected_sha256=expected_sha256)


class WhisperOnnxTranscriber:
    """Local Whisper with an optional accelerated encoder and a CPU KV-cache decoder."""

    name = "onnx"

    def __init__(
        self,
        config: SttConfig,
        *,
        acceleration: AccelerationConfig | None = None,
    ) -> None:
        self.config = config
        self.acceleration = acceleration
        self.model = normalize_stt_model(config.model)
        self.quantization = normalize_stt_quantization(config.quantization)
        self.spec = WHISPER_MODELS[self.model]
        self.model_dir = Path(config.model_dir).expanduser() if config.model_dir else Path(".")
        self._encoder: Any = None
        self._decoder: Any = None
        self._tokenizer: Any = None
        self._ready = False
        self._prepare_lock = asyncio.Lock()
        self._run_lock = threading.Lock()
        self.decoder_quantization: str | None = None
        self.last_error: str | None = None
        self.transcriptions = 0
        self.last_elapsed_ms = 0
        self.total_elapsed_ms = 0

    @property
    def encoder_provider(self) -> str:
        return session_provider_label(self._encoder) if self._encoder is not None else "unloaded"

    @property
    def decoder_provider(self) -> str:
        return session_provider_label(self._decoder) if self._decoder is not None else "unloaded"

    # ---- files ---------------------------------------------------------------------------
    @property
    def files(self) -> tuple[str, ...]:
        enc, dec = whisper_model_files(self.quantization)
        return ("tokenizer.json", "generation_config.json", enc, dec)

    def _ensure_file(self, rel: str) -> Path:
        target = self.model_dir / rel
        if not target.is_file():
            if not self.config.auto_download:
                raise FileNotFoundError(f"Missing Whisper model file: {target}")
            url = f"https://huggingface.co/{self.spec.repo}/resolve/{self.spec.revision}/{rel}"
            _download_pinned(url, target, self.spec.sha256[rel])
        return target

    def _ensure_files_sync(self) -> None:
        for rel in self.files:
            self._ensure_file(rel)

    def _load_cpu_decoder(self, path: Path, threads: int) -> Any:
        session, _ = create_onnx_session(
            path,
            threads=threads,
            acceleration=self.acceleration,
            allow_openvino=False,
            label=f"stt:{self.model}:decoder",
        )
        return session

    def _load_sync(self) -> None:
        self._ensure_files_sync()
        from tokenizers import Tokenizer

        enc_path, dec_path = (self.model_dir / f for f in whisper_model_files(self.quantization))
        threads = max(1, int(self.config.threads))
        enabled = getattr(self.acceleration, "enabled", True)
        provider_mode = normalize_accel_provider(getattr(self.acceleration, "provider", "auto"))
        if enabled and self.config.cuda_encoder and (
            self.quantization != "fp32"
            or provider_mode != "cuda"
        ):
            LOG.warning(
                "stt.cuda_encoder requires stt.quantization=fp32 and acceleration.provider=cuda"
            )
        self._encoder, _ = create_onnx_session(
            enc_path,
            threads=threads,
            acceleration=self.acceleration,
            allow_openvino=True,
            allow_cuda=self.config.cuda_encoder and self.quantization == "fp32",
            label=f"stt:{self.model}:encoder",
        )
        if (
            enabled
            and provider_mode in {"auto", "openvino"}
            and self.quantization == "int8"
            and self.encoder_provider == CPU_EP
        ):
            import onnxruntime as ort

            devices = probe_openvino_devices() if OPENVINO_EP in ort.get_available_providers() else ()
            # Without a GPU, the encoder runs on CPU whatever its quantization (#235).
            if devices is None or any(openvino_targets_gpu(device_id) for device_id, _ in devices):
                LOG.warning(
                    "Whisper %s int8 encoder is running on CPU. OpenVINO GPU can reject "
                    "dynamic integer graphs during session initialization. For GPU inference "
                    "set stt.quantization to fp16 or fp32.",
                    self.model,
                )
        try:
            self._decoder = self._load_cpu_decoder(dec_path, threads)
            self.decoder_quantization = self.quantization
        except Exception as exc:
            # Some fp16 exports return an outer-scope value directly from an If branch.
            # Recent ORT rejects those graphs before inference, even on CPU.
            if self.quantization != "fp16" or "outer scope value being returned directly" not in str(exc):
                raise
            LOG.warning(
                "Whisper %s fp16 merged decoder rejected (%s). Trying pinned fp32 CPU decoder.",
                self.model, exc,
            )
            _, rel = whisper_model_files("fp32")
            self._decoder = self._load_cpu_decoder(self._ensure_file(rel), threads)
            self.decoder_quantization = "fp32"
        self._tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        gen = json.loads((self.model_dir / "generation_config.json").read_text(encoding="utf-8"))
        self._init_vocab(gen)
        self._ready = True

    def _init_vocab(self, gen: dict[str, Any]) -> None:
        tok = self._tokenizer

        def tid(text: str) -> int:
            value = tok.token_to_id(text)
            if value is None:
                raise RuntimeError(f"Whisper tokenizer is missing {text}")
            return int(value)

        self.eot = tid("<|endoftext|>")
        self.sot = tid("<|startoftranscript|>")
        self.no_timestamps = tid("<|notimestamps|>")
        self.timestamp_begin = tid("<|0.00|>")
        self.no_speech = tok.token_to_id("<|nospeech|>") or tok.token_to_id("<|nocaptions|>")
        self.lang_to_id: dict[str, int] = {
            k.strip("<|>"): int(v) for k, v in (gen.get("lang_to_id") or {}).items()
        }
        # Multilingual exports force language (None = detect/select) then transcribe.
        # English-only exports force just <|notimestamps|>, or nothing for Distil.
        # Protect needs timestamps, so omit that token from the decoder prefix.
        self._forced_prefix = [
            token for _, token in sorted(gen.get("forced_decoder_ids") or [])
            if token != self.no_timestamps
        ]
        self.vocab_size = int(self._decoder.get_outputs()[0].shape[-1])
        suppress = {int(t) for t in gen.get("suppress_tokens") or []}
        # All control tokens, including language tokens in the .en tokenizer.
        suppress.update(range(self.eot + 1, self.timestamp_begin))
        self.suppress_ids = np.array(sorted(t for t in suppress if t < self.vocab_size), dtype=np.int64)
        self.begin_suppress_ids = np.array(
            [int(t) for t in (gen.get("begin_suppress_tokens") or [220, self.eot])], dtype=np.int64
        )
        self.max_initial_timestamp_index = int(gen.get("max_initial_timestamp_index") or 50)
        dec_inputs = self._decoder.get_inputs()
        self._past_names = [i.name for i in dec_inputs if i.name.startswith("past_key_values.")]
        sample = next(i for i in dec_inputs if i.name.endswith(".decoder.key"))
        self._n_heads = int(sample.shape[1])
        self._head_dim = int(sample.shape[3])
        self._n_mels = int(self._encoder.get_inputs()[0].shape[1]) if isinstance(
            self._encoder.get_inputs()[0].shape[1], int
        ) else 80

    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self._ready:
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self.last_error = None
                LOG.info(
                    "Whisper STT ready (%s %s, encoder=%s, decoder=%s, %d threads)",
                    self.model,
                    self.quantization,
                    self.encoder_provider,
                    self.decoder_provider,
                    self.config.threads,
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.model,
            "quantization": self.quantization,
            "repo": self.spec.repo,
            "revision": self.spec.revision,
            "ready": self._ready,
            "encoderProvider": self.encoder_provider,
            "decoderProvider": self.decoder_provider,
            "decoderQuantization": self.decoder_quantization,
            "lastError": self.last_error,
            "transcriptions": self.transcriptions,
            "lastElapsedMs": self.last_elapsed_ms,
            "avgElapsedMs": round(self.total_elapsed_ms / self.transcriptions)
            if self.transcriptions
            else 0,
        }

    async def close(self) -> None:
        self._encoder = None
        self._decoder = None
        self._ready = False
        self.decoder_quantization = None

    # ---- inference -----------------------------------------------------------------------
    async def transcribe(self, audio: np.ndarray, *, camera_id: str | None = None) -> list[SttSegment]:
        if not self.config.allows_camera(camera_id):
            raise CameraNotAllowedError(f"Camera {camera_id!r} is not allowed for speech-to-text")
        if not self._ready:
            await self.prepare()
        started = time.monotonic()
        segments = await asyncio.to_thread(self._transcribe_sync, np.asarray(audio, dtype=np.float32))
        self.transcriptions += 1
        self.last_elapsed_ms = int((time.monotonic() - started) * 1000)
        self.total_elapsed_ms += self.last_elapsed_ms
        return segments

    def _transcribe_sync(self, audio: np.ndarray) -> list[SttSegment]:
        with self._run_lock:
            max_samples = int(max(1.0, float(self.config.max_audio_seconds)) * SAMPLE_RATE)
            audio, clip_offset, activity_threshold = _prepare_audio_with_threshold(audio[:max_samples])
            total = audio.shape[0]
            segments: list[SttSegment] = []
            seek = 0
            language = (self.config.language or "").strip().lower()
            while seek < total:
                voiced = first_voiced_sample(audio, seek, threshold=activity_threshold)
                if voiced is None:
                    break
                # Start windows just before the first audible sound: Whisper otherwise anchors
                # speech that follows long silence at <|0.00|> and is prone to hallucinate.
                seek = max(seek, voiced - _TRIM_PAD)
                window = audio[seek : seek + N_SAMPLES]
                window_samples = window.shape[0]
                if window_samples < SAMPLE_RATE // 10:  # < 100 ms tail
                    break
                mel = log_mel_spectrogram(_normalize_window(window), self._n_mels)[None]
                (hidden,) = self._encoder.run(["last_hidden_state"], {"input_features": mel})
                lang = language if language and language != "auto" else self._detect_language(hidden)
                tokens, avg_logprob, no_speech_prob = self._decode_window(hidden, lang, window_samples)
                offset_s = (clip_offset + seek) / SAMPLE_RATE
                window_segments, consumed, single_end = self._split_segments(
                    tokens, offset_s, window_samples
                )
                uncertain = no_speech_prob > NO_SPEECH_THRESHOLD or avg_logprob < LOGPROB_THRESHOLD
                window_segments = [s for s in window_segments if not _hallucinated_text(s.text, uncertain)]
                skip = (
                    no_speech_prob > NO_SPEECH_THRESHOLD and avg_logprob < LOGPROB_THRESHOLD
                ) or _is_repetitive_window(window_segments, uncertain)
                if not skip:
                    segments.extend(window_segments)
                if (
                    consumed is None
                    and not skip
                    and single_end is not None
                    and SAMPLE_RATE // 2 <= single_end < window_samples - SAMPLE_RATE // 2
                ):
                    after = first_voiced_sample(
                        window, single_end + SAMPLE_RATE // 4, threshold=activity_threshold
                    )
                    if after is not None:
                        consumed = single_end  # audible speech left in the window: resume there
                if consumed is None or consumed <= 0 or skip:
                    seek += min(N_SAMPLES, window_samples)
                else:
                    seek += min(consumed, window_samples)
            return segments

    def _empty_past(self) -> dict[str, np.ndarray]:
        past: dict[str, np.ndarray] = {}
        for name in self._past_names:
            past[name] = np.zeros((1, self._n_heads, 0, self._head_dim), dtype=np.float32)
        return past

    def _run_decoder(
        self,
        input_ids: list[int],
        hidden: np.ndarray,
        past: dict[str, np.ndarray] | None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        feeds: dict[str, Any] = {
            "input_ids": np.array([input_ids], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "use_cache_branch": np.array([past is not None]),
        }
        feeds.update(past if past is not None else self._empty_past())
        outputs = self._decoder.run(None, feeds)
        names = [o.name for o in self._decoder.get_outputs()]
        logits = outputs[0]
        new_past: dict[str, np.ndarray] = {}
        for name, value in zip(names[1:], outputs[1:], strict=True):
            key = name.replace("present.", "past_key_values.", 1)
            if past is not None and ".encoder." in key:
                new_past[key] = past[key]  # encoder cross-attn KV is constant after step 0
            else:
                new_past[key] = value
        return logits, new_past

    def _detect_language(self, hidden: np.ndarray) -> str:
        if not self.lang_to_id:
            return "en"
        logits, _ = self._run_decoder([self.sot], hidden, None)
        last = logits[0, -1]
        ids = list(self.lang_to_id.values())
        best = ids[int(np.argmax(last[ids]))]
        return next(k for k, v in self.lang_to_id.items() if v == best)

    def _apply_timestamp_rules(
        self, logits: np.ndarray, sampled: list[int], window_samples: int
    ) -> None:
        ts_begin = self.timestamp_begin
        logits[self.suppress_ids] = -np.inf
        if not sampled:
            logits[self.begin_suppress_ids] = -np.inf
        last_ts = len(sampled) >= 1 and sampled[-1] >= ts_begin
        penult_ts = len(sampled) < 2 or sampled[-2] >= ts_begin
        if last_ts:
            if penult_ts:
                logits[ts_begin:] = -np.inf  # pair closed: next must be text
            else:
                logits[: self.eot] = -np.inf  # open pair: next must be timestamp or EOT
        ts_tokens = [t for t in sampled if t >= ts_begin]
        if ts_tokens:
            last = ts_tokens[-1] if (not last_ts or penult_ts) else ts_tokens[-1] + 1
            logits[ts_begin:last] = -np.inf  # timestamps never go backwards
        if not sampled:
            logits[: ts_begin] = -np.inf  # first token must be a timestamp
            logits[ts_begin + self.max_initial_timestamp_index + 1 :] = -np.inf
        # Never emit timestamps past the real (possibly short) audio in this window.
        max_ts_index = int(math.ceil(window_samples / SAMPLE_RATE / TIME_PRECISION))
        logits[ts_begin + max_ts_index + 1 :] = -np.inf
        logprobs = _log_softmax(logits)
        ts_mass = np.logaddexp.reduce(logprobs[ts_begin:])
        if ts_mass > logprobs[:ts_begin].max():
            logits[:ts_begin] = -np.inf

    def _decode_window(
        self, hidden: np.ndarray, language: str, window_samples: int
    ) -> tuple[list[int], float, float]:
        prompt = [self.sot]
        for token in self._forced_prefix:
            if token is None:
                token = self.lang_to_id.get(language, self.lang_to_id["en"])
            prompt.append(token)
        logits, past = self._run_decoder(prompt, hidden, None)
        no_speech_prob = 0.0
        if self.no_speech is not None:
            sot_logprobs = _log_softmax(logits[0, 0])
            no_speech_prob = float(math.exp(sot_logprobs[int(self.no_speech)]))
        sampled: list[int] = []
        sum_logprob = 0.0
        step_logits = logits[0, -1].astype(np.float32).copy()
        for _ in range(MAX_TOKENS_PER_WINDOW):
            self._apply_timestamp_rules(step_logits, sampled, window_samples)
            logprobs = _log_softmax(step_logits)
            token = int(np.argmax(step_logits))
            if not math.isfinite(float(logprobs[token])):
                break
            sum_logprob += float(logprobs[token])
            sampled.append(token)
            if token == self.eot:
                break
            logits, past = self._run_decoder([token], hidden, past)
            step_logits = logits[0, -1].astype(np.float32).copy()
        avg_logprob = sum_logprob / max(1, len(sampled))
        return sampled, avg_logprob, no_speech_prob

    def _split_segments(
        self, tokens: list[int], offset_s: float, window_samples: int
    ) -> tuple[list[SttSegment], int | None, int | None]:
        """Turn ``<|t0|> text <|t1|>`` runs into segments and apply Whisper's seek rule.

        Returns ``(segments, consumed_samples, single_end_samples)``; ``consumed`` ``None`` means
        "advance past this window". ``single_end_samples`` is the position of a single trailing
        timestamp (Whisper's "no more speech" marker), so the caller can resume there if the
        window still contains audible sound after it (small models sometimes stop early).
        Following openai/whisper: a window that ends on a *single* timestamp has no further
        speech, so the caller skips the whole window; a window that ends on a closed pair of
        timestamps resumes decoding from the last timestamp (the tail may be cut mid-word).
        """
        ts_begin = self.timestamp_begin
        toks = [t for t in tokens if t != self.eot]
        window_s = window_samples / SAMPLE_RATE

        def decode(ids: list[int]) -> str:
            return self._tokenizer.decode([t for t in ids if t < ts_begin], skip_special_tokens=True)

        def to_s(tok: int) -> float:
            return min((tok - ts_begin) * TIME_PRECISION, window_s)

        def seg(st: float, en: float, ids: list[int]) -> SttSegment:
            return SttSegment(
                start_ms=int(round((offset_s + st) * 1000)),
                end_ms=int(round((offset_s + max(st, en)) * 1000)),
                text=decode(ids).strip(),
            )

        if not toks:
            return [], None, None
        single_ending = len(toks) >= 2 and toks[-1] >= ts_begin and toks[-2] < ts_begin
        cuts = [i for i in range(1, len(toks)) if toks[i] >= ts_begin and toks[i - 1] >= ts_begin]
        if single_ending:
            cuts.append(len(toks))
        segments: list[SttSegment] = []
        if cuts:
            last = 0
            for cut in cuts:
                piece = toks[last:cut]
                text_ids = [t for t in piece if t < ts_begin]
                if text_ids and piece[0] >= ts_begin and piece[-1] >= ts_begin:
                    segments.append(seg(to_s(piece[0]), to_s(piece[-1]), text_ids))
                last = cut
            if single_ending:
                return segments, None, int(to_s(toks[-1]) * SAMPLE_RATE)
            resume = to_s(toks[last - 1])
            tail = toks[last:]
            if resume <= 0.0 or window_samples < N_SAMPLES:
                # Short final window: keep any unterminated tail instead of re-decoding it.
                text_ids = [t for t in tail if t < ts_begin]
                if text_ids:
                    st = to_s(tail[0]) if tail[0] >= ts_begin else resume
                    segments.append(seg(st, window_s, text_ids))
                return segments, None, None
            return segments, int(resume * SAMPLE_RATE), None
        # No closed pair: the whole window is one (possibly unterminated) segment.
        ts_vals = [to_s(t) for t in toks if t >= ts_begin]
        text_ids = [t for t in toks if t < ts_begin]
        if text_ids:
            st = ts_vals[0] if ts_vals else 0.0
            en = ts_vals[-1] if len(ts_vals) >= 2 else window_s
            segments.append(seg(st, en, text_ids))
        return segments, None, None


class OpenAICompatibleTranscriber:
    """Transcribe with native timestamps or approximate ones derived from voiced windows."""

    name = "openai"

    def __init__(self, config: SttConfig) -> None:
        self.config = config
        self._session: aiohttp.ClientSession | None = None
        self._window_slots = asyncio.Semaphore(4)
        self.last_error: str | None = None
        self.transcriptions = 0
        self.last_elapsed_ms = 0
        self.total_elapsed_ms = 0

    @property
    def endpoint(self) -> str:
        base = (self.config.base_url or "").rstrip("/")
        if not base:
            raise ValueError("stt.base_url is required for the openai backend")
        if base.endswith("/audio/transcriptions"):
            return base
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return f"{base}/audio/transcriptions"

    async def prepare(self) -> None:
        _ = self.endpoint  # validate early

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.config.model,
            "baseUrl": self.config.base_url,
            "windowSeconds": self.config.window_seconds,
            "ready": bool(self.config.base_url),
            "lastError": self.last_error,
            "transcriptions": self.transcriptions,
            "lastElapsedMs": self.last_elapsed_ms,
            "avgElapsedMs": round(self.total_elapsed_ms / self.transcriptions)
            if self.transcriptions
            else 0,
        }

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def transcribe(self, audio: np.ndarray, *, camera_id: str | None = None) -> list[SttSegment]:
        if not self.config.allows_camera(camera_id):
            raise CameraNotAllowedError(f"Camera {camera_id!r} is not allowed for speech-to-text")
        max_samples = int(max(1.0, float(self.config.max_audio_seconds)) * SAMPLE_RATE)
        audio = np.asarray(audio, dtype=np.float32)[:max_samples]
        if audio.size == 0:
            return []
        started = time.monotonic()
        try:
            if self.config.window_seconds > 0:
                segments = await self._transcribe_windows(audio)
            else:
                data = await self._request_transcription(audio, windowed=False)
                segments = parse_openai_segments(data, audio.size / SAMPLE_RATE)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise
        self.transcriptions += 1
        self.last_elapsed_ms = int((time.monotonic() - started) * 1000)
        self.total_elapsed_ms += self.last_elapsed_ms
        return segments

    async def _transcribe_windows(self, audio: np.ndarray) -> list[SttSegment]:
        async def transcribe_window(start: int, end: int) -> SttSegment | None:
            async with self._window_slots:
                data = await self._request_transcription(audio[start:end], windowed=True)
            text = data.get("text") if isinstance(data, dict) else None
            if (
                not isinstance(text, str)
                or _hallucinated_text(text, False)
                or _compression_ratio(text) > COMPRESSION_RATIO_THRESHOLD
            ):
                return None
            return SttSegment(round(start * 1000 / SAMPLE_RATE), round(end * 1000 / SAMPLE_RATE), text)

        tasks = [
            asyncio.create_task(transcribe_window(start, end))
            for start, end in _voiced_windows(audio, self.config.window_seconds)
        ]
        try:
            results = await asyncio.gather(*tasks)
        except (Exception, asyncio.CancelledError):
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return [segment for segment in results if segment is not None]

    async def _request_transcription(self, audio: np.ndarray, *, windowed: bool) -> Any:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=float(self.config.timeout_seconds))
            )
        form = aiohttp.FormData()
        form.add_field("file", audio_to_wav_bytes(audio), filename="audio.wav", content_type="audio/wav")
        model = self.config.model or "whisper-1"
        form.add_field("model", model)
        form.add_field("response_format", "json" if windowed else "verbose_json")
        if not windowed:
            form.add_field("timestamp_granularities[]", "segment")
        language = (self.config.language or "").strip().lower()
        if language and language != "auto":
            # OpenAI's gpt-transcribe takes a list of language hints; other models reject that field.
            field = "languages[]" if model.lower().startswith("gpt-transcribe") else "language"
            form.add_field(field, language)
        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        async with self._session.post(self.endpoint, data=form, headers=headers) as resp:
            text = await resp.text()
            if resp.status != 200:
                error = f"STT server HTTP {resp.status}: {text[:200]}"
                detail = text.lower()
                if not windowed and resp.status == 400 and (
                    model.lower().startswith("gpt-")
                    or "response_format" in detail
                    or "timestamp" in detail
                ):
                    error += "; GPT transcription models return no timestamps: set stt.window_seconds (e.g. 5)"
                raise RuntimeError(error)
        data = json.loads(text)
        # Cleared per request: a clip with no voiced windows sends none, so it keeps the last error.
        self.last_error = None
        return data


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _openai_seek_windows(
    entries: list[tuple[SttSegment, bool, bool, float | None]], window_ms: int
) -> list[list[tuple[SttSegment, bool, bool]]] | None:
    """Group segments by Whisper's ``seek`` offset when all entries carry a bounded seek."""
    if not entries or any(seek is None for _, _, _, seek in entries):
        return None
    by_seek: dict[float, list[tuple[SttSegment, bool, bool]]] = {}
    for item, uncertain, has_ratio, seek in entries:
        assert seek is not None
        by_seek.setdefault(seek, []).append((item, uncertain, has_ratio))
    windows = list(by_seek.values())
    for win in windows:
        starts = [item.start_ms for item, _, _ in win]
        if max(starts) - min(starts) > window_ms:
            return None
    return windows


def _filter_openai_entries(
    entries: list[tuple[SttSegment, bool, bool, float | None]], window_ms: int
) -> list[SttSegment]:
    windows = _openai_seek_windows(entries, window_ms)
    if windows is None:
        # Without Whisper's seek metadata, actual decoding windows can cross fixed 30 s boundaries.
        # Strip contiguous periodic repetition loops within any 30 s span first, then apply the
        # per-window compression check on 30 s chunks anchored at each chunk's first segment.
        ordered = sorted(
            ((item, uncertain, has_ratio) for item, uncertain, has_ratio, _ in entries),
            key=lambda entry: (entry[0].start_ms, entry[0].end_ms),
        )
        texts = [item.text.strip() for item, _, _ in ordered]
        cleaned: list[tuple[SttSegment, bool, bool]] = []
        i = 0
        while i < len(ordered):
            start_ms = ordered[i][0].start_ms
            end = i + 1
            while end < len(ordered) and ordered[end][0].start_ms - start_ms < window_ms:
                end += 1
            dropped_until: int | None = None
            for j in range(end, i + 1, -1):
                text_all = " ".join(t for t in texts[i:j] if t)
                if text_all and _hallucinated_text(
                    text_all, any(flag for _, flag, _ in ordered[i:j])
                ):
                    dropped_until = j
                    break
            if dropped_until is not None:
                i = dropped_until
            else:
                cleaned.append(ordered[i])
                i += 1
        windows = []
        win_start: int | None = None
        for entry in cleaned:
            if win_start is None or entry[0].start_ms - win_start >= window_ms:
                windows.append([])
                win_start = entry[0].start_ms
            windows[-1].append(entry)

    out: list[SttSegment] = []
    for win in windows:
        win_segs = [item for item, _, _ in win]
        win_uncertain = any(flag for _, flag, _ in win)
        has_server_ratio = all(has_ratio for _, _, has_ratio in win)
        if not _is_repetitive_window(
            win_segs, win_uncertain, check_compression=not has_server_ratio
        ):
            out.extend(win_segs)
    return out


def parse_openai_segments(data: Any, duration_s: float) -> list[SttSegment]:
    if not isinstance(data, dict):
        return []
    raw_segments = data.get("segments")
    if isinstance(raw_segments, list) and raw_segments:
        window_ms = CHUNK_SECONDS * 1000
        duration_ms = int(round(duration_s * 1000)) if duration_s > 0 else 0
        entries: list[tuple[SttSegment, bool, bool, float | None]] = []
        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            start = _optional_float(seg.get("start", 0.0))
            end = _optional_float(seg.get("end", start))
            if start is None or end is None:
                continue
            start_ms = int(round(start * 1000))
            end_ms = int(round(end * 1000))
            # Out-of-clip segments (start >= clip duration) are always discarded downstream by
            # clean_segments; drop them here so phantom trailing copies cannot poison valid cues.
            if duration_ms > 0 and start_ms >= duration_ms:
                continue
            text = str(seg.get("text") or "")
            no_speech = _optional_float(seg.get("no_speech_prob")) or 0.0
            avg_logprob = _optional_float(seg.get("avg_logprob"))
            comp_ratio = _optional_float(seg.get("compression_ratio"))
            if no_speech > NO_SPEECH_THRESHOLD and (
                avg_logprob is not None and avg_logprob < LOGPROB_THRESHOLD
            ):
                continue
            # Phantom overrun: OpenAI-compatible Whisper servers emit an unterminated 30 s window
            # (end >> duration_s) when hallucinating phrases like "Thank you." on non-speech clips.
            overrun = duration_s > 0 and end > duration_s + 2.0
            uncertain = (
                no_speech > NO_SPEECH_THRESHOLD
                or (avg_logprob is not None and avg_logprob < LOGPROB_THRESHOLD)
                or overrun
            )
            if comp_ratio is not None and comp_ratio > COMPRESSION_RATIO_THRESHOLD:
                continue
            if _hallucinated_text(text, uncertain):
                continue
            seek = _optional_float(seg.get("seek"))
            entries.append(
                (SttSegment(start_ms, end_ms, text), uncertain, comp_ratio is not None, seek)
            )
        return _filter_openai_entries(entries, window_ms)
    if isinstance(data.get("text"), str) and data["text"].strip():
        text = data["text"]
        within_single_window = duration_s <= CHUNK_SECONDS
        if not _hallucinated_text(text, False) and (
            not within_single_window or _compression_ratio(text) <= COMPRESSION_RATIO_THRESHOLD
        ):
            return [SttSegment(0, int(round(duration_s * 1000)), text)]
    return []


def create_transcriber(
    config: SttConfig,
    *,
    acceleration: AccelerationConfig | None = None,
    vad_model_dir: str = "models/silero-vad",
) -> Transcriber:
    backend = (config.backend or "onnx").strip().lower()
    if backend == "onnx":
        return WhisperOnnxTranscriber(config, acceleration=acceleration)
    if backend == "openai":
        return OpenAICompatibleTranscriber(config)
    if backend == "openvino":
        from .stt_openvino import OpenVinoWhisperTranscriber

        return OpenVinoWhisperTranscriber(config, acceleration, vad_model_dir=Path(vad_model_dir))
    raise ValueError(f"stt.backend must be one of {STT_BACKENDS} (got {config.backend!r})")
