"""FLV v1 + AMF0 onClockSync relay for UniFi Protect AI Port video ingest (:7550)."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
import re
import ssl
import struct
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import islice
from typing import BinaryIO
from urllib.parse import parse_qs, urlsplit

from .aiport_camera_clock import MAX_PENDING_FRAMES, CameraClock
from .control import join_cancelled_task
from .tls import cert_fingerprint_sha256, normalize_fingerprint

LOG = logging.getLogger(__name__)

_CRED_URL_RE = re.compile(
    r"((?:rtsp|rtsps|http|https|ws|wss)://[^:\s/@]+:)[^@\s/]+(@)",
    re.IGNORECASE,
)
_RTSP_URL_RE = re.compile(
    r"(rtsps?://)(?:[^@\s/]+@)?(\[[^\]]+\](?::\d+)?|[^/\s:'\"]+(?::\d+)?)(/[^\s'\"]*?)?(?=(?::\s|\s|['\",]|$))",
    re.IGNORECASE,
)
_TOKEN_QS_RE = re.compile(r"([?&]token=)[^&\s'\"]+", re.IGNORECASE)
_HEX_ADDR_RE = re.compile(r"0x[0-9a-f]+", re.IGNORECASE)
_OUTAGE_WARN_INTERVAL_SECONDS = 300.0
_STDERR_DRAIN_TIMEOUT = 0.2
_SINK_CLOSE_TIMEOUT_SECONDS = 2.0
_CLOCK_STARTUP_ERROR = re.compile(r"\b(?:prft|mp4)\b|unrecognized option|option .*not found", re.IGNORECASE)
_LOCAL_QUEUE_BYTES = 8 * 1024 * 1024
_LOCAL_GAP_MS = 1000  # A longer jump between video tags is a gap in the camera's video


def redact_credentials(text: str) -> str:
    """Redact user:password@ credentials and ?token= values before logging or storing errors."""
    return _TOKEN_QS_RE.sub(r"\1***", _CRED_URL_RE.sub(r"\1***\2", text))


def redact_stream_urls(text: str, *, stream_url: str = "") -> str:
    """Redact credentials, path-embedded keys (e.g. rebroadcast URLs), and tokens from RTSP URLs."""
    if stream_url and stream_url in text:
        parsed = urlsplit(stream_url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port else ""
        replacement = (
            f"{parsed.scheme}://{host}{port}/***" if parsed.scheme and host else "<rtsp-url>"
        )
        text = text.replace(stream_url, replacement)

    def _mask(match: re.Match[str]) -> str:
        scheme, host, path = match.group(1), match.group(2), match.group(3)
        return f"{scheme}{host}/***" if path else f"{scheme}{host}"

    return redact_credentials(_RTSP_URL_RE.sub(_mask, text))

_FLV_TAG_HEADER = struct.Struct(">B3s3sB3s")
_FLV_AUDIO = 0x08
_FLV_VIDEO = 0x09
_FLV_SCRIPT = 0x12
_FLV_SCRIPT_CLOCKRATE = 1000
_FLV_VIDEO_CLOCKRATE = 90_000
_FLV_AUDIO_CLOCKRATE = 48_000
_FLV_AUDIO_TICKS_PER_MS = _FLV_AUDIO_CLOCKRATE // _FLV_SCRIPT_CLOCKRATE
_FLV_CLOCKRATES = {_FLV_VIDEO: _FLV_VIDEO_CLOCKRATE, _FLV_AUDIO: _FLV_AUDIO_CLOCKRATE}
_AAC_FRAME_SAMPLES = 1024
_FLV_AVC_CODEC_TAG = 7
_STRIPPED_AVC_NAL_TYPES = frozenset({6, 9})  # SEI and AUD
_FLV_AVC_TAG_REJECTION = f"Tag [{_FLV_AVC_CODEC_TAG}][0][0][0] incompatible with output codec id"
_H264_REQUIRED_MESSAGE = (
    "AI Port live view and recording require H.264 (AVC). "
    "Set the camera's main stream encoding to H.264"
)
# The relay maps video first, so the optional audio output is 0:1.
_AUDIO_OUTPUT_INIT_ERROR_RE = re.compile(
    r"^Error initializing output stream 0:1\b"
    r"|^\[aost#0:1(?:/|\s).*?Error (?:initializing output stream|while opening encoder)\b"
)
_CQP_FALLBACK_ERROR_RE = re.compile(
    r"Driver does not support any RC mode compatible with selected options"
    r"\s*\(supported modes:[^)]*\bCQP\b[^)]*\)",
    re.IGNORECASE,
)
_VIDEO_ENCODER_ERROR_RE = re.compile(
    r"^\[h264_vaapi\b|^\[vost#0:0(?:/|\s).*?Error (?:initializing output stream|while opening encoder)\b"
)
_FFMPEG_SUMMARY_RE = re.compile(
    r"Nothing was written into output file|Conversion failed|Error closing (?:output )?file"
    r"|Error (?:opening output files|writing trailer)|Task finished with error code"
    r"|Terminating thread with return code",
    re.IGNORECASE,
)


async def terminate_process(
    proc: asyncio.subprocess.Process | None, *, timeout: float = 2.0
) -> None:
    """Reliably terminate and reap an async subprocess even during task cancellation."""
    if proc is None or proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=timeout)
    except (TimeoutError, asyncio.CancelledError):
        pass
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(TimeoutError, asyncio.CancelledError, ProcessLookupError):
            await asyncio.wait_for(proc.wait(), timeout=2.0)


def _abort_writer(writer: asyncio.StreamWriter) -> None:
    if writer.transport is not None:
        writer.transport.abort()


async def _close_writers(
    writers: list[asyncio.StreamWriter], *, timeout: float = _SINK_CLOSE_TIMEOUT_SECONDS
) -> None:
    if not writers:
        return
    abort_writers = writers
    try:
        for writer in writers:
            if not writer.is_closing():
                with contextlib.suppress(Exception):
                    writer.close()
        async with asyncio.timeout(timeout):
            results = await asyncio.gather(
                *(writer.wait_closed() for writer in writers), return_exceptions=True
            )
        abort_writers = [
            writer for writer, result in zip(writers, results, strict=True)
            if isinstance(result, BaseException)
        ]
    except Exception:
        # A stalled peer or failing transport still needs to release its socket.
        pass
    finally:
        for writer in abort_writers:
            _abort_writer(writer)
    if abort_writers:
        # asyncio transports finish aborting in their connection_lost callback.
        await asyncio.sleep(0)


async def _finish_sink_close(
    connect_tasks: list[asyncio.Task[None]],
    writers: list[asyncio.StreamWriter],
    *,
    timeout: float = _SINK_CLOSE_TIMEOUT_SECONDS,
) -> None:
    await _close_writers(writers, timeout=timeout)
    if connect_tasks:
        await asyncio.gather(*connect_tasks, return_exceptions=True)


def _amf0_key(name: str) -> bytes:
    raw = name.encode("utf-8")
    return struct.pack(">H", len(raw)) + raw


def _amf0_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return b"\x02" + struct.pack(">H", len(raw)) + raw


def _amf0_number(value: float) -> bytes:
    return b"\x00" + struct.pack(">d", float(value))


def encode_amf0_object(mapping: dict[str, float | str]) -> bytes:
    """Encode a flat dict of floats/strings as an AMF0 Object (0x03 ... 0x000009)."""
    parts = [b"\x03"]
    for key, val in mapping.items():
        parts.append(_amf0_key(key))
        if isinstance(val, str):
            parts.append(_amf0_string(val))
        else:
            parts.append(_amf0_number(val))
    parts.append(b"\x00\x00\x09")
    return b"".join(parts)


_EXTENDED_TRAILER = struct.Struct(">IIq")


class _AudioHeaderError(Exception):
    """FFmpeg stalled or exited before writing an FLV header with audio enabled."""


class _TranscodeSwitch(Exception):
    """Protect rejected the camera's codec; reconnect with a VA-API H.264 encode."""


class _ClockProbeStartupError(Exception):
    """FFmpeg could not initialize its optional MP4 clock probe."""


class _VideoFormatChange(Exception):
    """An in-band SPS changed the picture size; reconnect so Protect re-initializes the stream."""


class _AacSampleClock:
    """Recover the AAC sample cadence from FFmpeg's millisecond FLV timestamps."""

    def __init__(self) -> None:
        self.last_dts: int | None = None

    def advance(self, timestamp_ms: int) -> int:
        target = max(0, timestamp_ms) * _FLV_AUDIO_TICKS_PER_MS
        if self.last_dts is not None:
            expected = self.last_dts + _AAC_FRAME_SAMPLES
            if abs(target - expected) <= _FLV_AUDIO_TICKS_PER_MS:
                target = expected
            elif self.last_dts - target <= _FLV_AUDIO_CLOCKRATE:
                # Clamp minor backward jitter, but follow genuine timeline wraps (> 1 s).
                target = max(self.last_dts, target)
        self.last_dts = target
        return target

    def config_dts(self, timestamp_ms: int) -> int:
        target = max(0, timestamp_ms) * _FLV_AUDIO_TICKS_PER_MS
        if self.last_dts is not None and self.last_dts - target <= _FLV_AUDIO_CLOCKRATE:
            return max(self.last_dts, target)
        return target


def build_extended_trailer(dts: int, *, clockrate: int = _FLV_SCRIPT_CLOCKRATE, cts: int = 0) -> bytes:
    """Build UniFi Protect extendedFlv 16-byte tag trailer (clockrate, cts, dts)."""
    return _EXTENDED_TRAILER.pack(clockrate, cts, max(0, int(dts)))


def build_flv_tag(
    tag_type: int,
    payload: bytes,
    timestamp_ms: int,
    *,
    extended: bool = True,
    clockrate: int | None = None,
    dts: int | None = None,
) -> bytes:
    """Wrap a payload into an FLV v1 (or Protect extendedFlv) tag."""
    timestamp_ms = max(0, int(timestamp_ms))
    ts = timestamp_ms & 0xFFFFFFFF
    size = len(payload)
    header = bytes(
        [
            tag_type & 0xFF,
            (size >> 16) & 0xFF,
            (size >> 8) & 0xFF,
            size & 0xFF,
            (ts >> 16) & 0xFF,
            (ts >> 8) & 0xFF,
            ts & 0xFF,
            (ts >> 24) & 0xFF,
            0,
            0,
            0,
        ]
    )
    prev_size = struct.pack(">I", 11 + size)
    if extended:
        if clockrate is None:
            clockrate = _FLV_CLOCKRATES.get(tag_type, _FLV_SCRIPT_CLOCKRATE)
        if dts is None:
            dts = timestamp_ms * clockrate // _FLV_SCRIPT_CLOCKRATE
        return header + payload + prev_size + build_extended_trailer(dts, clockrate=clockrate)
    return header + payload + prev_size


def build_clock_sync_tag(stream_clock_ms: int, wall_clock_ms: int) -> bytes:
    """Build Protect ms (:7550) onClockSync AMF0 script data tag."""
    payload = _amf0_string("onClockSync") + encode_amf0_object(
        {
            "streamClock": float(stream_clock_ms),
            "streamClockBase": 0.0,
            "wallClock": float(wall_clock_ms),
        }
    )
    return build_flv_tag(_FLV_SCRIPT, payload, stream_clock_ms)


def parse_flv_destination(destination: str) -> tuple[str, int, bool]:
    """Parse Protect ChangeVideoSettings destination tcp://host:port?... -> (host, port, encrypted)."""
    parsed = urlsplit(destination)
    if parsed.scheme not in {"tcp", "tls"} or not parsed.hostname or not parsed.port:
        raise ValueError(f"Unsupported FLV destination: {destination!r}")
    qs = parse_qs(parsed.query)
    encrypted = parsed.scheme == "tls" or (qs.get("encrypted", ["false"])[0].lower() == "true")
    return parsed.hostname, parsed.port, encrypted


def normalize_avc_sequence_header(data: bytes) -> bytes:
    """Canonicalize FLV AVC sequence headers to single-SPS / single-PPS for Protect ms.

    Protect's EvoStream ``InitializeRTMPVideoCapabilities`` assumes exactly 1 SPS and
    1 PPS in ``AVCDecoderConfigurationRecord``; cameras or relays (e.g. Scrypted Nest)
    that emit duplicate SPS/PPS entries or trailing profile-extension bytes cause it to
    misread the PPS length and drop the ingest connection.
    """
    if len(data) < 13 or data[0] != 0x17 or data[1] != 0x00 or data[5] != 0x01:
        return data
    pos = 10
    num_sps = data[pos] & 0x1F
    pos += 1
    if num_sps < 1:
        return data
    sps_list: list[bytes] = []
    for _ in range(num_sps):
        if pos + 2 > len(data):
            return data
        sps_len = (data[pos] << 8) | data[pos + 1]
        pos += 2
        if pos + sps_len > len(data):
            return data
        sps_list.append(data[pos : pos + sps_len])
        pos += sps_len
    if pos >= len(data):
        return data
    num_pps = data[pos]
    pos += 1
    if num_pps < 1:
        return data
    pps_list: list[bytes] = []
    for _ in range(num_pps):
        if pos + 2 > len(data):
            return data
        pps_len = (data[pos] << 8) | data[pos + 1]
        pos += 2
        if pos + pps_len > len(data):
            return data
        pps_list.append(data[pos : pos + pps_len])
        pos += pps_len
    if num_sps == 1 and num_pps == 1 and pos == len(data):
        return data
    sps0 = sps_list[0]
    pps0 = pps_list[0]
    return (
        data[:10]
        + b"\xe1"
        + struct.pack(">H", len(sps0))
        + sps0
        + b"\x01"
        + struct.pack(">H", len(pps0))
        + pps0
    )


def _avc_nal_units(data: bytes, pos: int, end: int, length_size: int) -> Iterator[tuple[int, int, int]]:
    """Yield the start, end and type of each length-prefixed NAL unit."""
    if end > len(data):
        raise ValueError("Truncated AVC NALU payload")
    while pos < end:
        header = pos + length_size
        size = int.from_bytes(data[pos:header], "big")
        next_pos = header + size
        if not size or next_pos > end:
            raise ValueError("Invalid AVC NAL unit length")
        yield pos, next_pos, data[header] & 0x1F
        pos = next_pos


class _RbspReader:
    """Bit reader over an H.264 RBSP with Exp-Golomb helpers."""

    def __init__(self, rbsp: bytes) -> None:
        self._data = rbsp
        self._pos = 0

    def bits(self, count: int) -> int:
        value = 0
        for _ in range(count):
            byte = self._data[self._pos >> 3]
            value = (value << 1) | ((byte >> (7 - (self._pos & 7))) & 1)
            self._pos += 1
        return value

    def ue(self) -> int:
        zeros = 0
        while self.bits(1) == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("Invalid Exp-Golomb code")
        return (1 << zeros) - 1 + self.bits(zeros)

    def se(self) -> int:
        value = self.ue()
        return (value + 1) // 2 if value & 1 else -(value // 2)


def _nal_to_rbsp(nal: bytes) -> bytes:
    """Remove emulation-prevention bytes (00 00 03) from a NAL unit payload."""
    out = bytearray()
    zeros = 0
    for byte in nal:
        if zeros >= 2 and byte == 0x03:
            zeros = 0
            continue
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def h264_sps_dimensions(sps: bytes) -> tuple[int, int] | None:
    """Return the cropped (width, height) coded by an H.264 SPS NAL unit, or None if unparsable."""
    if len(sps) < 4 or sps[0] & 0x1F != 7:
        return None
    try:
        reader = _RbspReader(_nal_to_rbsp(sps[1:]))
        profile_idc = reader.bits(8)
        reader.bits(16)  # constraint flags + level_idc
        reader.ue()  # seq_parameter_set_id
        chroma_format_idc = 1
        if profile_idc in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
            chroma_format_idc = reader.ue()
            if chroma_format_idc > 3:
                return None
            if chroma_format_idc == 3:
                reader.bits(1)  # separate_colour_plane_flag
            reader.ue()  # bit_depth_luma_minus8
            reader.ue()  # bit_depth_chroma_minus8
            reader.bits(1)  # qpprime_y_zero_transform_bypass_flag
            if reader.bits(1):  # seq_scaling_matrix_present_flag
                for index in range(8 if chroma_format_idc != 3 else 12):
                    if reader.bits(1):
                        last = next_scale = 8
                        for _ in range(16 if index < 6 else 64):
                            if next_scale:
                                next_scale = (last + reader.se() + 256) % 256
                            last = next_scale or last
        reader.ue()  # log2_max_frame_num_minus4
        poc_type = reader.ue()
        if poc_type == 0:
            reader.ue()
        elif poc_type == 1:
            reader.bits(1)
            reader.se()
            reader.se()
            ref_count = reader.ue()
            if ref_count > 255:
                return None
            for _ in range(ref_count):
                reader.se()
        elif poc_type > 2:
            return None
        reader.ue()  # max_num_ref_frames
        reader.bits(1)  # gaps_in_frame_num_value_allowed_flag
        width_mbs = reader.ue() + 1
        height_map_units = reader.ue() + 1
        frame_mbs_only = reader.bits(1)
        if not frame_mbs_only:
            reader.bits(1)  # mb_adaptive_frame_field_flag
        reader.bits(1)  # direct_8x8_inference_flag
        width = width_mbs * 16
        height = height_map_units * 16 * (2 - frame_mbs_only)
        if reader.bits(1):  # frame_cropping_flag
            left, right, top, bottom = reader.ue(), reader.ue(), reader.ue(), reader.ue()
            crop_x = 1 if chroma_format_idc in (0, 3) else 2
            crop_y = (1 if chroma_format_idc in (0, 2, 3) else 2) * (2 - frame_mbs_only)
            width -= (left + right) * crop_x
            height -= (top + bottom) * crop_y
    except (IndexError, ValueError):
        return None
    return (width, height) if width > 0 and height > 0 else None


def avc_sequence_dimensions(data: bytes) -> tuple[int, int] | None:
    """Return the picture size of the first SPS in an FLV AVC sequence header tag body."""
    if len(data) < 14 or data[0] & 0x0F != _FLV_AVC_CODEC_TAG or data[1] != 0x00 or data[5] != 0x01:
        return None
    if data[10] & 0x1F < 1:
        return None
    sps_len = (data[11] << 8) | data[12]
    if 13 + sps_len > len(data):
        return None
    return h264_sps_dimensions(data[13 : 13 + sps_len])


def inband_sps_dimensions(data: bytes, *, nal_length_size: int = 4) -> tuple[int, int] | None:
    """Return the picture size of an in-band SPS carried by an FLV AVC NALU tag body, if any."""
    if (
        len(data) < 5
        or data[0] & 0x0F != _FLV_AVC_CODEC_TAG
        or data[1] != 0x01
        or nal_length_size not in (1, 2, 3, 4)
    ):
        return None
    try:
        for pos, nal_end, kind in _avc_nal_units(data, 5, len(data), nal_length_size):
            if kind == 7:
                return h264_sps_dimensions(data[pos + nal_length_size : nal_end])
    except ValueError:
        return None
    return None


def strip_avc_aux_nalus(data: bytes, *, nal_length_size: int = 4) -> bytes | None:
    """Remove SEI and AUD from an FLV AVC NALU payload for Protect live view.

    Preserve the FLV video header and all other length-prefixed NAL units verbatim.
    Return the original payload for clean or malformed data, or None when only
    SEI and AUD were present.
    """
    if (
        len(data) < 5
        or data[0] & 0x0F != _FLV_AVC_CODEC_TAG
        or data[1] != 0x01
        or nal_length_size not in (1, 2, 3, 4)
    ):
        return data

    keep_from = 5
    kept: list[bytes] | None = None
    try:
        for pos, nal_end, kind in _avc_nal_units(data, 5, len(data), nal_length_size):
            if kind in _STRIPPED_AVC_NAL_TYPES:
                if kept is None:
                    kept = []
                if keep_from < pos:
                    kept.append(data[keep_from:pos])
                keep_from = nal_end
    except ValueError:
        return data

    if kept is None:
        return data
    if keep_from < len(data):
        kept.append(data[keep_from:])
    return data[:5] + b"".join(kept) if kept else None


def _update_gop_cache(
    tags: list[tuple[int, bytes]],
    total_bytes: int,
    ts_ms: int,
    wire: bytes,
    *,
    is_keyframe: bool,
) -> tuple[list[tuple[int, bytes]], int]:
    if is_keyframe:
        return [(ts_ms, wire)], len(wire)
    if not tags:
        return tags, total_bytes
    if total_bytes + len(wire) <= MAX_GOP_CACHE_BYTES:
        tags.append((ts_ms, wire))
        return tags, total_bytes + len(wire)
    # Drop truncated GOP so late joiners wait for the next clean IDR keyframe.
    return [], 0


_STREAM_NAME_PLACEHOLDER = "__KEYSTONE_STREAM__"
MAX_GOP_CACHE_BYTES = 4 * 1024 * 1024  # Cap cached current GOP for instant mid-stream channel joins
MAX_SINK_WRITE_BUFFER = 2 * 1024 * 1024  # Drop a stalled sink before it can backpressure other channels
_SINK_INITIAL_BACKOFF_SECONDS = 0.5
_SINK_MAX_BACKOFF_SECONDS = 15.0
_SINK_STABLE_SECONDS = 5.0
# Minimum time between relay restarts caused by a mid-stream picture-size change, so a source
# whose size keeps changing (or whose new connection still starts with a stale SPS) cannot loop.
_FORMAT_RESTART_MIN_INTERVAL_SECONDS = 60.0
DEFAULT_AUDIO_HEADER_TIMEOUT = 15.0  # Tolerates slow Scrypted/WebRTC cold-boot audio startup
DEFAULT_VIDEO_HEADER_TIMEOUT = 15.0
_VIDEO_STALL_TIMEOUT_SECONDS = 20.0  # Matches the stdout read timeout, which audio alone keeps from firing
DEFAULT_AUDIO_RETRY_COOLDOWN = 60.0  # Retry audio on reconnect after a transient startup timeout
DEFAULT_AUDIO_RETRY_MAX_COOLDOWN = 300.0
# Header failures after which a healthy video-only stream stops retrying audio on its own (#408).
# Each retry restarts the stream, so a camera with no usable audio falls back to retrying on reconnect.
_LIVE_AUDIO_RETRY_LIMIT = 3


@dataclass(frozen=True, slots=True)
class VideoPacket:
    number: int
    mono_ms: int
    stream_ms: int
    wire: bytes  # shares the recording relay's extended FLV tag
    has_picture: bool

    @property
    def composition_ms(self) -> int:
        return int.from_bytes(self.wire[13:16], "big", signed=True)


def _avc_packet_content(config: bytes, wire: bytes) -> tuple[bool, bool]:
    """Return whether the tag carries a picture or standalone parameter sets."""
    known_layout = len(config) >= 10 and config[5] == 1
    length_size = (config[9] & 3) + 1 if known_layout else 4
    payload_end = _FLV_TAG_HEADER.size + int.from_bytes(wire[1:4], "big")
    parameters = False
    try:
        for _, _, kind in _avc_nal_units(wire, _FLV_TAG_HEADER.size + 5, payload_end, length_size):
            if 1 <= kind <= 5 or 19 <= kind <= 21:
                return True, False
            if kind in (7, 8, 13, 15, 16):  # SPS, PPS and their extensions.
                parameters = True
    except ValueError:
        return not known_layout, False  # Preserve opaque input when its NAL layout is unknown.
    return False, parameters


class MotionVideoBuffer:
    """Keep recent complete AVC groups for analysis, without blocking recording."""

    def __init__(self) -> None:
        self._packets: deque[VideoPacket] = deque()
        self._keys: deque[VideoPacket] = deque()
        self._bytes = self._number = 0
        self._config = b""
        self._arrived = asyncio.Event()
        self.motion_changed = asyncio.Event()
        self.epoch = object()
        self.reset_mono_ms: int | None = None
        self.enabled = False

    def reset(self, mono_ms: int | None = None) -> None:
        self.reset_mono_ms = mono_ms if mono_ms is not None else (
            self._packets[-1].mono_ms if self._packets else int(time.monotonic() * 1000)
        )
        self._packets.clear()
        self._keys.clear()
        self._bytes = 0
        self._config = b""
        self.epoch = object()
        self._arrived.set()
        self.motion_changed.set()

    def append(self, config: bytes, wire: bytes, keyframe: bool, stream_ms: int, mono_ms: int) -> None:
        if self._packets:
            last = self._packets[-1]
            if config != self._config or abs((stream_ms - last.stream_ms) - (mono_ms - last.mono_ms)) > 5000:
                # Never feed an fps filter across a recording clock jump or codec change.
                self.reset(mono_ms)
        has_picture, parameters = _avc_packet_content(config, wire)
        keyframe = keyframe and has_picture
        if not (keyframe or self._keys or parameters):
            return
        self._config = config
        packet = VideoPacket(self._number, mono_ms, stream_ms, wire, has_picture)
        self._number += 1
        self._packets.append(packet)
        self._bytes += len(wire)
        if keyframe:
            self._keys.append(packet)
        # Retain the keyframe preceding the last four seconds, subject to a hard byte limit.
        while self._bytes > MAX_GOP_CACHE_BYTES or (len(self._keys) > 1 and self._keys[1].mono_ms <= mono_ms - 4000):
            if self._keys:
                self._keys.popleft()
            next_key = self._keys[0].number if self._keys else self._number
            while self._packets and self._packets[0].number < next_key:
                self._bytes -= len(self._packets.popleft().wire)
        self._arrived.set()

    def keyframe(self, mono_ms: int) -> VideoPacket | None:
        return next((p for p in reversed(self._keys) if p.mono_ms <= mono_ms),
                    self._keys[0] if self._keys else None)

    def stream_time(self, mono_ms: int) -> int:
        if not self._keys:
            return 0  # The first timestamp on the new recording is still unknown.
        last = self._packets[-1]
        return max(0, last.stream_ms + mono_ms - last.mono_ms)

    def replay(self, mono_ms: int, detect_fps: float) -> MotionVideoReplay | None:
        first = self.keyframe(mono_ms)
        return MotionVideoReplay(self, first, detect_fps) if first is not None else None


@dataclass(slots=True)
class _ReplaySample:
    pts_ms: int
    first_arrival_ms: int
    last_arrival_ms: int


def _fps_time_base(fps: float) -> Fraction:
    """Duration of one sample in ms, matching the fps filter's av_d2q(fps, INT_MAX)."""
    rate = Fraction(fps)
    limit = (1 << 31) - 1
    max_den = min(limit, max(1, limit // rate))
    nearest = rate.limit_denominator(max_den)
    if max_den < limit:
        # Beyond max_den the nearest eligible fraction has the largest numerator.
        endpoint = Fraction(limit, max_den + 1)
        if abs(endpoint - rate) < abs(nearest - rate):
            nearest = endpoint
    return 1000 / nearest


class MotionVideoReplay:
    """One decoder's read position and input health within a recording generation."""

    def __init__(self, video: MotionVideoBuffer, first: VideoPacket, detect_fps: float) -> None:
        self._video = video
        self.first = first
        # Feed any in-band SPS/PPS preceding the first IDR. Only the IDR sets the picture clock.
        self._start_number = video._packets[0].number if video._keys and first is video._keys[0] else first.number
        self.epoch = video.epoch
        self._next_number_at_open = video._number
        self._next_timing_number = first.number
        self._opened_ms = int(time.monotonic() * 1000)
        self._sample_ms = _fps_time_base(detect_fps)
        self._origin_pts_ms = first.stream_ms + first.composition_ms
        self._samples: dict[int, _ReplaySample] = {}
        self._selected = _ReplaySample(self._origin_pts_ms, first.mono_ms, first.mono_ms)
        self.overflowed = False

    def _note_packet(self, packet: VideoPacket) -> None:
        self._next_timing_number = packet.number + 1
        if not packet.has_picture:
            return
        # Replay feeds setpts=PTS-STARTPTS,fps. FFmpeg rounds each picture's PTS to a
        # sample index and keeps the last picture in presentation order for that index.
        pts = packet.stream_ms + packet.composition_ms
        ticks = (pts - self._origin_pts_ms) * self._sample_ms.denominator
        unit = self._sample_ms.numerator
        index = (abs(ticks) + unit // 2) // unit  # AV_ROUND_NEAR_INF rounds ties away from zero.
        if ticks < 0:
            index = -index
        if (sample := self._samples.get(index)) is not None:
            sample.pts_ms = max(sample.pts_ms, pts)  # B-pictures arrive in decode order.
            sample.last_arrival_ms = packet.mono_ms
        else:
            self._samples[index] = _ReplaySample(pts, packet.mono_ms, packet.mono_ms)

    def frame_timing(self, index: int, read_mono_ms: int) -> tuple[int, int]:
        """Return the sampled picture's FLV PTS and time spent waiting for analysis."""
        # A following packet in the recording already establishes when a gap ended,
        # even if the decoder's feeder has not drained that far yet.
        packets = self._video._packets
        if self._next_timing_number < self._video._number and packets and not any(i > index for i in self._samples):
            start = self._next_timing_number - packets[0].number
            if 0 <= start < len(packets):
                for packet in islice(packets, start, None):
                    if len(self._samples) >= MAX_PENDING_FRAMES:
                        break
                    self._note_packet(packet)
        ready_ms = self._opened_ms
        for i in sorted(self._samples):
            if i > index:
                # The next occupied slot makes this sample available, including repeats across gaps.
                ready_ms = max(ready_ms, self._samples[i].first_arrival_ms)
                break
            self._selected = self._samples.pop(i)
        self._video._arrived.set()
        ready_ms = max(ready_ms, self._selected.last_arrival_ms)
        return self._selected.pts_ms, max(0, read_mono_ms - ready_ms)

    @property
    def live(self) -> bool:
        return self._video.epoch is self.epoch and self._video._number > self._next_number_at_open

    @property
    def source_ended(self) -> bool:
        return self.overflowed or self._video.epoch is not self.epoch

    async def feed(self, writer: asyncio.StreamWriter) -> None:
        """A slow/detached decoder ends at a gap; it never holds up a recording sink."""
        video, number = self._video, self._start_number
        try:
            if video.epoch is not self.epoch:
                return
            writer.write(_local_header(_FLV_VIDEO) + build_flv_tag(_FLV_VIDEO, video._config, 0, extended=False))
            while video.epoch is self.epoch:
                if number < video._number and (not video._packets or number < video._packets[0].number):
                    self.overflowed = True
                    break
                timing_full = number == self._next_timing_number and len(self._samples) >= MAX_PENDING_FRAMES
                if number == video._number or timing_full:
                    video._arrived.clear()
                    await video._arrived.wait()
                    continue
                packet = video._packets[number - video._packets[0].number]
                if number == self._next_timing_number:
                    self._note_packet(packet)
                writer.write(memoryview(packet.wire)[:-_EXTENDED_TRAILER.size])
                await writer.drain()
                number += 1
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            writer.close()


def _rewrite_metadata_stream_name(data: bytes, stream_name: str) -> bytes:
    """Ensure onMetaData carries exact camelCase 'streamName' set to ``stream_name``."""
    encoded = stream_name.encode("utf-8")
    replacement = b"\x00\x0astreamName\x02" + struct.pack(">H", len(encoded)) + encoded
    for needle in (b"\x00\x0astreamname\x02", b"\x00\x0astreamName\x02"):
        idx = data.find(needle)
        if idx == -1:
            continue
        val_len_pos = idx + len(needle)
        if val_len_pos + 2 > len(data):
            continue
        old_len = struct.unpack(">H", data[val_len_pos : val_len_pos + 2])[0]
        end = val_len_pos + 2 + old_len
        if end <= len(data):
            return data[:idx] + replacement + data[end:]
    return _amf0_string("onMetaData") + encode_amf0_object({"streamName": stream_name})


@dataclass
class _FlvChannelSink:
    """Independent Protect :7550 TCP sink sharing one camera's RTSP -> FLV feed."""

    channel: str
    destination: str
    stream_name: str
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    initialized: bool = False
    initialized_mono: float = 0.0
    last_write_mono: float = 0.0
    last_sync_mono: float = 0.0
    bytes_sent: int = 0
    session_bytes_sent: int = 0
    next_connect_mono: float = 0.0
    backoff: float = _SINK_INITIAL_BACKOFF_SECONDS
    stalled_since_mono: float = 0.0
    connect_task: asyncio.Task[None] | None = None
    closed: bool = False


def _sink_close_reason(sink: _FlvChannelSink) -> str:
    exc = sink.reader.exception() if sink.reader is not None else None
    if exc is not None:
        reason = f"FLV ingest socket reset by Protect: {type(exc).__name__}: {exc}"
    else:
        reason = "FLV ingest socket closed by Protect"
    if sink.initialized and sink.initialized_mono > 0.0:
        elapsed = max(0.0, sink.last_write_mono - sink.initialized_mono)
        reason += f" after {elapsed:.1f}s, {sink.session_bytes_sent} bytes"
    return reason


def _local_header(tag_type: int) -> bytes:
    return b"FLV\x01" + bytes([0x01 if tag_type == _FLV_VIDEO else 0x04]) + b"\0\0\0\x09\0\0\0\0"


class LocalFlvSubscription:
    """A bounded, single-track FLV input for one local decoder."""

    def __init__(self, relay: FlvStreamRelay, tag_type: int) -> None:
        self._relay = relay
        self.tag_type = tag_type
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=256)
        self._queued_bytes = 0
        self._stdin: asyncio.StreamWriter | None = None
        self.initialized = False
        self.closed = False
        self.source_ended = False
        self.audio_upgraded = False
        self.overflowed = False  # The decoder fell behind and its queue filled up.
        self.live = False  # The relay sent tags after the cached bootstrap.
        self.camera_clock: CameraClock | None = None
        # FLV time of the first video tag this decoder received, and of the newest tag with its
        # monotonic arrival time.
        self.first_ts_ms: int | None = None
        self.live_ts_ms = 0
        self.live_mono = 0.0
        # Frames after late_from_ms reached the decoder no earlier than late_until_ms: the cached
        # GOP it started from, or the frames FFmpeg repeats to fill a gap in the camera's video,
        # which it can emit only once video resumes.
        self.late_from_ms = 0
        self.late_until_ms = 0
        self._clock_anchors: deque[tuple[int, int]] = deque(maxlen=512)

    def frame_timing(self, media_ms: float, now_mono: float) -> tuple[int, int] | None:
        """Return a decoded frame's FLV time and how long it waited to be decoded.

        ``media_ms`` is the frame's offset from the first video tag of this subscription.
        """
        if self.first_ts_ms is None:
            return None
        frame_ms = self.first_ts_ms + round(media_ms)
        ready_ms = max(frame_ms, self.late_until_ms) if frame_ms > self.late_from_ms else frame_ms
        live_ms = self.live_ts_ms + round((now_mono - self.live_mono) * 1000)
        return frame_ms, max(0, live_ms - ready_ms)

    def record_wall_anchor(self, ts_ms: int, wall_ms: int) -> None:
        """Sample the video wall clock and retain changes in its offset from FLV time."""
        if self._clock_anchors:
            last_ts, last_wall = self._clock_anchors[-1]
            if ts_ms < last_ts:
                self._clock_anchors.clear()
            elif ts_ms - last_ts < 500 and abs((wall_ms - ts_ms) - (last_wall - last_ts)) < 50:
                return
        self._clock_anchors.append((ts_ms, wall_ms))

    def frame_wall_ms(self, frame_ms: int) -> int | None:
        """Map a decoded frame's FLV timestamp to the recording wall clock."""
        if not self._clock_anchors:
            return None
        next_wall = None
        for ts_ms, wall_ms in reversed(self._clock_anchors):
            if ts_ms <= frame_ms:
                wall = wall_ms + frame_ms - ts_ms
                return min(wall, next_wall) if next_wall is not None else wall
            next_wall = wall_ms
        first_ts, first_wall = self._clock_anchors[0]
        return max(0, first_wall - (first_ts - frame_ms))

    def mark_live(self, ts_ms: int, *, wall_ms: int | None = None) -> None:
        if ts_ms - self.live_ts_ms > _LOCAL_GAP_MS:
            self.late_from_ms, self.late_until_ms = self.live_ts_ms, ts_ms
        self.live_ts_ms = ts_ms
        self.live_mono = time.monotonic()
        if wall_ms is not None:
            self.record_wall_anchor(ts_ms, wall_ms)

    def push(self, data: bytes) -> None:
        if self.closed:
            return
        if self._queued_bytes + len(data) > _LOCAL_QUEUE_BYTES or self._queue.full():
            self.overflowed = True
            self.close(source_ended=True)
            return
        self._queue.put_nowait(data)
        self._queued_bytes += len(data)

    async def read(self) -> bytes | None:
        if self.closed:
            return None
        data = await self._queue.get()
        if data is not None:
            self._queued_bytes -= len(data)
        return data

    async def feed(self, stdin: asyncio.StreamWriter) -> None:
        self._stdin = stdin
        try:
            while (data := await self.read()) is not None:
                stdin.write(data)
                await stdin.drain()
        except (ConnectionError, OSError):
            pass  # The decoder closed its input.
        finally:
            self.close()
            stdin.close()
            self._stdin = None

    def close(self, *, source_ended: bool = False, audio_upgraded: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        self.source_ended = source_ended
        self.audio_upgraded = audio_upgraded
        self._relay._local_subscribers.discard(self)
        while not self._queue.empty():
            self._queue.get_nowait()
        self._queued_bytes = 0
        self._queue.put_nowait(None)
        if self._stdin is not None and not self._stdin.is_closing():
            # Wake even a feeder blocked on drain() by a stalled decoder.
            transport = self._stdin.transport
            if transport is not None:
                transport.abort()


@dataclass(frozen=True)
class VaapiTranscode:
    device: str
    hardware_decode: bool
    cqp: int | None
    fallback_cqp: int | None = None


class FlvStreamRelay:
    """RTSP -> multi-channel extendedFlv TCP fan-out with onClockSync.

    A single ``ffmpeg`` process reads the camera's RTSP stream once and fans out the FLV byte
    stream to every active Protect ingest channel (``video1`` High/recording, ``video2``
    Medium/live-view, ``video3`` Low) concurrently. Each sink receives its own AMF0
    ``onMetaData`` ``streamName``, cached AVC/AAC sequence headers, ``onClockSync``, and the
    current GOP starting at the latest IDR keyframe so mid-stream joins open immediately without
    interrupting recording.
    """

    def __init__(
        self,
        *,
        ffmpeg_path: str,
        device_id: str,
        rtsp_url: str,
        destination: str = "",
        stream_name: str = "",
        channel: str = "video1",
        include_audio: bool = True,
        audio_wanted: Callable[[], bool] | None = None,
        audio_header_timeout: float = DEFAULT_AUDIO_HEADER_TIMEOUT,
        video_header_timeout: float = DEFAULT_VIDEO_HEADER_TIMEOUT,
        audio_retry_cooldown: float = DEFAULT_AUDIO_RETRY_COOLDOWN,
        audio_retry_max_cooldown: float = DEFAULT_AUDIO_RETRY_MAX_COOLDOWN,
        client_ssl_context: ssl.SSLContext | None = None,
        expected_fingerprint: str | None = None,
        clock_offset_ms: Callable[[], int] | None = None,
        camera_clock: bool = False,
        local_consumers_wanted: Callable[[], bool] | None = None,
        local_only: bool = False,
        vaapi_transcode: VaapiTranscode | None = None,
        max_consecutive_failures: int = 0,
        on_unavailable: Callable[[], None] | None = None,
    ) -> None:
        self.ffmpeg_path = ffmpeg_path
        self._vaapi_transcode = vaapi_transcode
        self.transcoding = False
        self._transcode_verified = False  # True once a re-encoded stream has reached Protect
        self._cqp_fallback_needed = False
        self.device_id = device_id
        self.rtsp_url = rtsp_url
        self.destination = destination
        self.stream_name = stream_name
        self.include_audio = include_audio
        self._use_audio = include_audio
        self._audio_wanted = audio_wanted
        self._stream_has_audio: bool = False
        self._audio_upgrade_pending = False
        self.audio_header_timeout = max(0.05, float(audio_header_timeout))
        self.video_header_timeout = max(0.05, float(video_header_timeout))
        self.audio_retry_cooldown = max(0.0, float(audio_retry_cooldown))
        self.audio_retry_max_cooldown = max(
            self.audio_retry_cooldown, float(audio_retry_max_cooldown)
        )
        self._audio_header_failures = 0
        self._next_audio_retry_mono = 0.0
        self._last_format_restart_mono: float | None = None
        self.client_ssl_context = client_ssl_context
        self.expected_fingerprint = (
            normalize_fingerprint(expected_fingerprint) if expected_fingerprint else None
        )
        self._clock_offset_ms = clock_offset_ms or (lambda: 0)
        self._local_consumers_wanted = local_consumers_wanted or (lambda: False)
        self.local_only = bool(local_only)
        self._local_subscribers: set[LocalFlvSubscription] = set()
        self._avc_sequence: bytes | None = None
        self._aac_sequence: bytes | None = None
        self._keyframe: tuple[int, bytes] | None = None
        self._keyframe_at = 0.0
        self._gop: list[tuple[int, bytes]] = []
        self._gop_anchors: list[tuple[int, int]] = []
        self._media_changed = asyncio.Event()
        self._snapshot_waiters = 0
        self._probe_waiters = 0
        self.max_consecutive_failures = max(0, int(max_consecutive_failures))
        self._on_unavailable = on_unavailable
        self._camera_clock_enabled = camera_clock
        self._camera_clock: CameraClock | None = None
        self._clock_retry_at = 0.0
        self._clock_backoff = 1.0
        self._clock_startup_failed = False
        self.avc_incompatible = False
        self._avc_protect_error: str | None = None
        self.unavailable = False

        self._sinks: dict[str, _FlvChannelSink] = {}
        if destination:
            self._sinks[channel] = _FlvChannelSink(
                channel=channel,
                destination=destination,
                stream_name=stream_name or f"{device_id}_0",
            )

        self._task: asyncio.Task[None] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._stopped = False
        self._stopping = False
        self._sinks_closed = False
        self._sink_close_lock = asyncio.Lock()
        self._stream_established = False
        self._last_stderr = ""
        self._consecutive_failures = 0

        self.running = False
        self.last_stream_clock_ms = 0
        self.last_wall_clock_ms = 0
        self.last_video_stream_clock_ms: int = 0
        self.last_video_wall_clock_ms: int = 0
        self.bytes_sent = 0
        self.restarts = 0
        self.last_error: str | None = None
        self.motion_video: MotionVideoBuffer | None = None

    def _refresh_primary_attrs(self) -> None:
        sink = self._sinks.get("video1") or next(iter(self._sinks.values()), None)
        self.destination = sink.destination if sink is not None else ""
        self.stream_name = sink.stream_name if sink is not None else ""

    @property
    def active_channels(self) -> list[str]:
        return list(self._sinks.keys())

    @property
    def _requires_protect_avc(self) -> bool:
        return not self.local_only or bool(self._sinks)

    @property
    def protect_avc_incompatible(self) -> bool:
        return self.avc_incompatible and self._requires_protect_avc

    @property
    def protect_avc_error(self) -> str | None:
        if not self.protect_avc_incompatible:
            return None
        return self._avc_protect_error or self.last_error

    @property
    def audio_active(self) -> bool:
        return bool(self._use_audio)

    def _should_transcode_audio(self) -> bool:
        return self.include_audio and self._use_audio and (
            self._audio_wanted is None or bool(self._sinks) or self._audio_wanted()
        )

    def refresh_audio(self) -> None:
        """Reconnect a video-only upstream when a consumer starts requiring audio."""
        proc = self._proc
        if (
            proc is None or proc.returncode is not None or self._stopped
            or self._stream_has_audio or self._audio_upgrade_pending
            or not self._should_transcode_audio()
        ):
            return
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
            self._audio_upgrade_pending = True

    def _live_audio_retry_due(self, now_mono: float) -> bool:
        """A healthy video-only stream never reconnects, so it has to retry audio itself (#408)."""
        return (
            self.include_audio
            and not self._use_audio
            and 0 < self._audio_header_failures <= _LIVE_AUDIO_RETRY_LIMIT
            and now_mono >= self._next_audio_retry_mono
            and (self._audio_wanted is None or bool(self._sinks) or self._audio_wanted())
        )

    @property
    def has_local_consumers(self) -> bool:
        return bool(
            self._local_subscribers
            or self._snapshot_waiters
            or self._probe_waiters
            or self._local_consumers_wanted()
        )

    def subscribe_local(self, *, video: bool = True, audio: bool = False) -> LocalFlvSubscription:
        if video == audio:
            raise ValueError("A local FLV subscriber must select one track")
        subscription = LocalFlvSubscription(self, _FLV_VIDEO if video else _FLV_AUDIO)
        if self._stopped or self.avc_incompatible:
            subscription.close(source_ended=True)
            return subscription
        self._local_subscribers.add(subscription)
        self._bootstrap_local(subscription)
        self.start()
        return subscription

    def _bootstrap_local(self, subscription: LocalFlvSubscription) -> None:
        tag_type = subscription.tag_type
        if tag_type == _FLV_VIDEO and self._avc_sequence is not None and self._gop:
            video = [(ts_ms, wire) for ts_ms, wire in self._gop if wire[0] == tag_type]
            sequence = build_flv_tag(tag_type, self._avc_sequence, video[0][0], extended=False)
            tags = [wire[:-_EXTENDED_TRAILER.size] for _, wire in video]
            subscription.first_ts_ms = video[0][0]
            if self._gop_anchors and self._gop_anchors[0][0] == video[0][0]:
                for ts_ms, wall_ms in self._gop_anchors:
                    subscription.record_wall_anchor(ts_ms, wall_ms)
            subscription.mark_live(video[-1][0])
            subscription.late_until_ms = video[-1][0]
        elif tag_type == _FLV_AUDIO and self._use_audio and self._aac_sequence is not None:
            sequence = build_flv_tag(tag_type, self._aac_sequence, 0, extended=False)
            tags = []
        else:
            return
        subscription.camera_clock = self._camera_clock
        subscription.initialized = True
        subscription.push(b"".join([_local_header(tag_type), sequence, *tags]))

    def _publish_local(
        self, tag_type: int, standard_wire: bytes, ts_ms: int, *, wall_ms: int | None = None,
    ) -> None:
        for subscription in tuple(self._local_subscribers):
            if subscription.tag_type != tag_type:
                continue
            if subscription.initialized:
                subscription.live = True
                subscription.mark_live(ts_ms, wall_ms=wall_ms)
                subscription.push(standard_wire)
            else:
                # The updated GOP or AAC configuration already includes this tag.
                self._bootstrap_local(subscription)

    def _reset_local_media(self, *, audio_upgraded: bool = False) -> None:
        for subscription in tuple(self._local_subscribers):
            subscription.close(source_ended=True, audio_upgraded=audio_upgraded)
        self._avc_sequence = self._aac_sequence = None
        self._keyframe = None
        self._keyframe_at = 0.0
        self._gop = []
        self._gop_anchors.clear()
        self._media_changed.set()

    async def snapshot_keyframe_flv(
        self, timeout: float = 2.0, *, max_age: float = 10.0,
    ) -> bytes | None:
        """Return a fresh IDR and AVC configuration as a video-only FLV."""
        self._snapshot_waiters += 1
        try:
            if not self._stopped:
                self.start()
            async with asyncio.timeout(timeout):
                while not self._stopped and not self.avc_incompatible:
                    if (
                        self._keyframe is not None
                        and self._avc_sequence is not None
                        and time.monotonic() - self._keyframe_at <= max_age
                    ):
                        ts_ms, wire = self._keyframe
                        return (
                            _local_header(_FLV_VIDEO)
                            + build_flv_tag(_FLV_VIDEO, self._avc_sequence, ts_ms, extended=False)
                            + wire[:-_EXTENDED_TRAILER.size]
                        )
                    self._media_changed.clear()
                    await self._media_changed.wait()
        except TimeoutError:
            pass
        finally:
            self._snapshot_waiters -= 1
        return None

    @contextlib.contextmanager
    def hold_probe(self) -> Iterator[None]:
        """Keep the relay's upstream active while probing and handing off sinks."""
        self._probe_waiters += 1
        try:
            yield
        finally:
            self._probe_waiters -= 1

    @property
    def stream_established(self) -> bool:
        return self._stream_established

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    async def wait_until_established(self) -> bool:
        """Wait passively until the current stream session delivers an AVC sequence header and keyframe."""
        while not self._stopped and not self.avc_incompatible and not self.unavailable:
            if self._stream_established:
                return True
            self._media_changed.clear()
            await self._media_changed.wait()
        return False

    async def wait_until_ready(
        self, *, timeout: float = 15.0, max_failures: int = 2
    ) -> bool:
        """Wait until the relay emits an AVC sequence header and keyframe, or fails."""
        with self.hold_probe():
            if not self._stopped:
                self.start()
            try:
                async with asyncio.timeout(timeout):
                    while not self._stopped and not self.avc_incompatible and not self.unavailable:
                        if self._keyframe is not None and self._avc_sequence is not None:
                            return True
                        if max_failures > 0 and self._consecutive_failures >= max_failures:
                            return False
                        self._media_changed.clear()
                        await self._media_changed.wait()
            except TimeoutError:
                pass
        return False

    def channel_status(self) -> dict[str, dict[str, object]]:
        return {
            ch: {
                "streamName": sink.stream_name,
                "connected": bool(
                    sink.initialized and sink.writer is not None and not sink.writer.is_closing()
                ),
                "bytesSent": sink.bytes_sent,
            }
            for ch, sink in self._sinks.items()
        }

    def set_channel(self, channel: str, destination: str, stream_name: str) -> bool:
        """Add or update a Protect ingest channel sink, enabling upstream audio if needed."""
        if self._sinks_closed:
            return False
        existing = self._sinks.get(channel)
        if (
            existing is not None
            and not existing.closed
            and existing.destination == destination
            and existing.stream_name == stream_name
        ):
            return False
        if existing is not None:
            self._teardown_sink_nowait(existing)
        sink = _FlvChannelSink(
            channel=channel,
            destination=destination,
            stream_name=stream_name,
        )
        self._sinks[channel] = sink
        self._refresh_primary_attrs()
        if self.avc_incompatible and self._avc_protect_error and self.last_error != self._avc_protect_error:
            self.last_error = self._avc_protect_error
            LOG.warning("FLV relay for %s unavailable (%s)", self.device_id, self.last_error)
        self.refresh_audio()
        if not self._audio_upgrade_pending and self._task is not None and not self._task.done():
            self._maybe_start_sink_connect(sink)
        return True

    def remove_channel(self, channel: str) -> bool:
        """Stop and remove a single channel sink; other active channels keep streaming."""
        sink = self._sinks.pop(channel, None)
        if sink is None:
            return False
        self._teardown_sink_nowait(sink)
        self._refresh_primary_attrs()
        if not self._sinks:
            self.running = False
            self.bytes_sent = 0
        return True

    def _teardown_sink_nowait(self, sink: _FlvChannelSink) -> None:
        sink.closed = True
        self._detach_sink(sink)

    @staticmethod
    def _detach_sink(
        sink: _FlvChannelSink,
    ) -> tuple[asyncio.Task[None] | None, asyncio.StreamWriter | None]:
        connect_task = sink.connect_task
        if connect_task is not None and not connect_task.done():
            connect_task.cancel()
        sink.connect_task = None
        writer = sink.writer
        sink.writer = None
        sink.reader = None
        sink.initialized = False
        sink.initialized_mono = 0.0
        sink.last_write_mono = 0.0
        sink.last_sync_mono = 0.0
        sink.session_bytes_sent = 0
        sink.stalled_since_mono = 0.0
        if writer is not None and not writer.is_closing():
            with contextlib.suppress(Exception):
                writer.close()
        return connect_task, writer

    def _detach_sinks(
        self, *, close_permanently: bool
    ) -> tuple[list[asyncio.Task[None]], list[asyncio.StreamWriter]]:
        connect_tasks = []
        writers = []
        for sink in self._sinks.values():
            if close_permanently:
                sink.closed = True
            else:
                sink.next_connect_mono = 0.0
                sink.backoff = _SINK_INITIAL_BACKOFF_SECONDS
            connect_task, writer = self._detach_sink(sink)
            if connect_task is not None:
                connect_tasks.append(connect_task)
            if writer is not None:
                writers.append(writer)
        return connect_tasks, writers

    def _drop_sink_connection(self, sink: _FlvChannelSink, *, reason: str) -> None:
        wait = sink.backoff
        sink.next_connect_mono = time.monotonic() + wait
        sink.backoff = min(_SINK_MAX_BACKOFF_SECONDS, wait * 2)

        writer = sink.writer
        sink.writer = None
        sink.reader = None
        sink.initialized = False
        sink.initialized_mono = 0.0
        sink.last_write_mono = 0.0
        sink.session_bytes_sent = 0
        sink.stalled_since_mono = 0.0
        if writer is not None and not writer.is_closing():
            with contextlib.suppress(Exception):
                writer.close()
        self.last_error = redact_credentials(reason)
        LOG.warning(
            "FLV sink %s[%s] (%s) disconnected (%s); retrying in %.1fs",
            self.device_id,
            sink.channel,
            sink.stream_name,
            self.last_error,
            wait,
        )

    def _maybe_start_sink_connect(self, sink: _FlvChannelSink) -> None:
        if sink.closed or self._sinks_closed:
            return
        if sink.writer is not None:
            return
        if sink.connect_task is not None and not sink.connect_task.done():
            return
        if time.monotonic() < sink.next_connect_mono:
            return
        sink.connect_task = asyncio.create_task(
            self._connect_sink(sink),
            name=f"keystone-flv-sink-{self.device_id}-{sink.channel}",
        )

    async def _connect_sink(self, sink: _FlvChannelSink) -> None:
        writer: asyncio.StreamWriter | None = None
        try:
            if sink.closed or self._sinks_closed:
                return
            host, port, encrypted = parse_flv_destination(sink.destination)
            ssl_ctx = self.client_ssl_context if encrypted else None
            if encrypted and (ssl_ctx is None or not self.expected_fingerprint):
                raise ssl.SSLError(
                    "Encrypted FLV relay requires client_ssl_context and expected_fingerprint"
                )
            async with asyncio.timeout(10.0):
                reader, writer = await asyncio.open_connection(host, port, ssl=ssl_ctx)
            if encrypted:
                ssl_obj = writer.get_extra_info("ssl_object")
                der = ssl_obj.getpeercert(binary_form=True) if ssl_obj is not None else None
                if not der:
                    raise ssl.SSLError("Encrypted FLV peer presented no TLS certificate")
                actual = cert_fingerprint_sha256(der)
                assert self.expected_fingerprint is not None
                if not hmac.compare_digest(actual, self.expected_fingerprint):
                    raise ssl.SSLError(
                        f"Encrypted FLV peer certificate pin mismatch: expected "
                        f"{self.expected_fingerprint[:16]}..., got {actual[:16]}..."
                    )
            if sink.closed or self._sinks_closed or self._sinks.get(sink.channel) is not sink:
                await _close_writers([writer])
                return
            sink.reader = reader
            sink.writer = writer
            sink.initialized = False
            sink.stalled_since_mono = 0.0
        except asyncio.CancelledError:
            if writer is not None:
                _abort_writer(writer)
            raise
        except Exception as exc:
            if writer is not None:
                await _close_writers([writer])
            if not (sink.closed or self._sinks_closed) and self._sinks.get(sink.channel) is sink:
                self._drop_sink_connection(sink, reason=f"{type(exc).__name__}: {exc}")
        finally:
            if sink.connect_task is asyncio.current_task():
                sink.connect_task = None

    async def _reset_all_sinks(self) -> None:
        """Close all sink sockets cleanly (called before restarting ffmpeg with fresh timestamps)."""
        async with self._sink_close_lock:
            await _finish_sink_close(*self._detach_sinks(close_permanently=False))

    async def close_sinks(self, *, timeout: float = _SINK_CLOSE_TIMEOUT_SECONDS) -> None:
        """Permanently close Protect ingest sockets while local media stays available."""
        self._sinks_closed = True
        self.running = False
        async with self._sink_close_lock:
            await _finish_sink_close(*self._detach_sinks(close_permanently=True), timeout=timeout)

    def current_clocks(self) -> tuple[int, int]:
        """Return synchronized (wall_ms, stream_ms) for EventSmartDetect payloads."""
        return self._clocks_since(self.last_wall_clock_ms, self.last_stream_clock_ms)

    def current_video_clocks(self) -> tuple[int, int]:
        """Return (wall_ms, stream_ms) based on the latest video media tag."""
        if self.last_video_wall_clock_ms <= 0:
            return self.current_clocks()
        return self._clocks_since(self.last_video_wall_clock_ms, self.last_video_stream_clock_ms)

    def _clocks_since(self, wall_ms: int, stream_ms: int) -> tuple[int, int]:
        now_wall = int(time.time() * 1000) + self._clock_offset_ms()
        if wall_ms > 0:
            stream_ms += max(0, now_wall - wall_ms)
        return now_wall, stream_ms

    def start(self) -> None:
        if (
            self._stopping
            or self._sinks_closed
            or self.avc_incompatible
            or self.unavailable
            or (self._task is not None and not self._task.done())
        ):
            return
        self._stopped = False
        self._stream_established = False
        self._last_stderr = ""
        self._consecutive_failures = 0
        self._use_audio = self.include_audio
        self._audio_header_failures = 0
        self._next_audio_retry_mono = 0.0
        self._task = asyncio.create_task(self._run_loop(), name=f"keystone-flv-{self.device_id}")

    async def stop(self) -> None:
        self._stopped = True
        self._stopping = True
        self._sinks_closed = True
        self.running = False
        try:
            self._reset_local_media()
            task = self._task
            if task is not None:
                task.cancel()
            proc = self._proc
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()

            async def stop_upstream() -> None:
                if task is not None:
                    await join_cancelled_task(task)
                    if self._task is task:
                        self._task = None
                await terminate_process(proc)
                self._proc = None

            async with asyncio.TaskGroup() as cleanup:
                cleanup.create_task(stop_upstream())
                await self.close_sinks()
            await self._reset_all_sinks()
        finally:
            self._stopping = False

    async def _run_loop(self) -> None:
        backoff = 1.0
        just_fell_back_to_video = False
        last_warn_mono = 0.0
        last_warn_key = ""
        while not self._stopped:
            if not self._sinks and not self.has_local_consumers:
                self.running = False
                await asyncio.sleep(0.2)
                continue
            if (
                self.include_audio
                and not self._use_audio
                and not just_fell_back_to_video
                and time.monotonic() >= self._next_audio_retry_mono
            ):
                self._use_audio = True
                LOG.info(
                    "FLV relay retrying audio on reconnect for %s (%s)",
                    self.device_id,
                    self.stream_name or ",".join(self._sinks),
                )
            just_fell_back_to_video = False
            self._stream_established = False
            self._last_stderr = ""
            self._cqp_fallback_needed = False
            self._clock_startup_failed = False
            delay = 1.0
            try:
                await self._stream_once()
                if self._audio_upgrade_pending:
                    delay = 0.0
                else:
                    backoff = 1.0
                    self._consecutive_failures = 0
                    last_warn_key = ""
            except asyncio.CancelledError:
                raise
            except _ClockProbeStartupError:
                delay = 0.0  # Reconnect without the probe during its cooldown.
            except _TranscodeSwitch:
                delay = 0.0
            except _VideoFormatChange as exc:
                if self._stopped:
                    break
                LOG.info(
                    "FLV relay for %s (%s): %s; reconnecting so Protect re-initializes live view",
                    self.device_id,
                    self.stream_name or ",".join(self._sinks),
                    exc,
                )
                delay = 0.0
                backoff = 1.0
                self._consecutive_failures = 0
            except _AudioHeaderError as exc:
                if self._stopped:
                    break
                self._use_audio = False
                just_fell_back_to_video = True
                self._audio_header_failures += 1
                retry_wait = min(
                    self.audio_retry_max_cooldown,
                    self.audio_retry_cooldown * (2 ** min(self._audio_header_failures - 1, 4)),
                )
                self._next_audio_retry_mono = time.monotonic() + retry_wait
                self.last_error = (
                    f"{exc}. Using video-only and retrying audio on reconnect after {retry_wait:.0f}s"
                )
                LOG.info(
                    "FLV relay for %s (%s). %s",
                    self.device_id,
                    self.stream_name or ",".join(self._sinks),
                    self.last_error,
                )
                delay = 0.5
                backoff = 1.0
            except Exception as exc:
                if self._stopped:
                    break
                transcode = self._vaapi_transcode
                if (
                    self.transcoding
                    and not self._transcode_verified
                    and self._cqp_fallback_needed
                    and transcode is not None
                    and transcode.cqp is None
                    and transcode.fallback_cqp is not None
                ):
                    self._vaapi_transcode = replace(transcode, cqp=transcode.fallback_cqp)
                    LOG.info(
                        "FLV relay for %s: VA-API bitrate rate control is unsupported on %s, "
                        "retrying with CQP (qp=%d)",
                        self.device_id, transcode.device, transcode.fallback_cqp,
                    )
                    continue  # Retry immediately without outage backoff.
                if self._stream_established:
                    # Streaming succeeded before this drop; start reconnect backoff fresh.
                    backoff = 1.0
                    self._consecutive_failures = 0
                    last_warn_key = ""
                delay = backoff
                backoff = min(15.0, backoff * 2)
                detail = f"{type(exc).__name__}: {exc}"
                if self._last_stderr:
                    detail = f"{detail} (ffmpeg: {self._last_stderr})"
                self.last_error = redact_stream_urls(detail, stream_url=self.rtsp_url)
                vaapi_failed = self.transcoding and not self._transcode_verified
                if vaapi_failed:
                    # The VA-API encode has never worked here; give up as for a plain H.265
                    # rejection so analysis falls back to direct RTSP.
                    self.avc_incompatible = True
                if self.avc_incompatible:
                    if vaapi_failed:
                        protect_error = (
                            f"Re-encoding the camera stream to H.264 with VA-API failed, and "
                            f"{_H264_REQUIRED_MESSAGE} ({self.last_error})"
                        )
                        local_error = (
                            "Falling back to direct RTSP for local consumers "
                            f"(Re-encoding the camera stream to H.264 with VA-API failed ({self.last_error}))"
                        )
                    else:
                        suffix = f" (ffmpeg: {self._last_stderr})" if self._last_stderr else ""
                        protect_error = redact_stream_urls(
                            f"RuntimeError: {_H264_REQUIRED_MESSAGE}{suffix}",
                            stream_url=self.rtsp_url,
                        )
                        local_error = f"Falling back to direct RTSP for local consumers ({self.last_error})"
                    self._avc_protect_error = protect_error
                    if self._requires_protect_avc:
                        self.last_error = protect_error
                        LOG.warning("FLV relay for %s unavailable (%s)", self.device_id, self.last_error)
                    else:
                        self.last_error = local_error
                        LOG.info("FLV relay for %s unavailable. %s", self.device_id, self.last_error)
                    self.unavailable = True
                    break
                self._consecutive_failures += 1
                if (
                    self.max_consecutive_failures > 0
                    and self._consecutive_failures >= self.max_consecutive_failures
                ):
                    LOG.warning(
                        "FLV relay for %s (%s) unavailable after %d consecutive failures (%s)",
                        self.device_id,
                        self.stream_name or ",".join(self._sinks),
                        self._consecutive_failures,
                        self.last_error,
                    )
                    self.unavailable = True
                    break
                error_key = _HEX_ADDR_RE.sub("0x", self.last_error)
                now_mono = time.monotonic()
                should_warn = (
                    self._consecutive_failures == 1
                    or error_key != last_warn_key
                    or (now_mono - last_warn_mono) >= _OUTAGE_WARN_INTERVAL_SECONDS
                )
                if should_warn:
                    suffix = (
                        f" ({self._consecutive_failures} consecutive failures)"
                        if self._consecutive_failures > 1
                        else ""
                    )
                    LOG.warning(
                        "FLV relay for %s (%s) interrupted (%s)%s; retrying in %.0fs",
                        self.device_id,
                        self.stream_name or ",".join(self._sinks),
                        self.last_error,
                        suffix,
                        delay,
                    )
                    last_warn_mono = now_mono
                    last_warn_key = error_key
                else:
                    LOG.debug(
                        "FLV relay for %s (%s) still interrupted (%s; attempt %d); retrying in %.0fs",
                        self.device_id,
                        self.stream_name or ",".join(self._sinks),
                        self.last_error,
                        self._consecutive_failures,
                        delay,
                    )
            finally:
                self.running = False
                self._stream_established = False
                self._stream_has_audio = False
                audio_upgraded = self._audio_upgrade_pending
                self._audio_upgrade_pending = False
                self._reset_local_media(audio_upgraded=audio_upgraded)
                if not self._stopped:
                    self.restarts += 1
            if not self._stopped:
                await asyncio.sleep(delay)
        self._media_changed.set()
        if self.unavailable and not self._stopped and self._on_unavailable is not None:
            self._on_unavailable()

    def _write_to_sink(self, sink: _FlvChannelSink, data: bytes) -> bool:
        writer = sink.writer
        if writer is None or sink.closed:
            return False
        reader = sink.reader
        transport = writer.transport
        if (
            writer.is_closing()
            or (reader is not None and (reader.at_eof() or reader.exception() is not None))
            or transport is None
        ):
            self._drop_sink_connection(sink, reason=_sink_close_reason(sink))
            return False
        if transport.get_write_buffer_size() > MAX_SINK_WRITE_BUFFER:
            self._drop_sink_connection(sink, reason="FLV ingest socket stalled (write buffer full)")
            return False
        try:
            writer.write(data)
            sink.bytes_sent += len(data)
            sink.session_bytes_sent += len(data)
            self.bytes_sent += len(data)
            buffered = transport.get_write_buffer_size()
            if buffered > MAX_SINK_WRITE_BUFFER:
                self._drop_sink_connection(sink, reason="FLV ingest socket stalled (write buffer full)")
                return False
            now = time.monotonic()
            if buffered >= 65536:
                if sink.stalled_since_mono == 0.0:
                    sink.stalled_since_mono = now
                elif now - sink.stalled_since_mono >= 2.0:
                    self._drop_sink_connection(sink, reason="FLV ingest socket stalled (write buffer full)")
                    return False
            else:
                sink.stalled_since_mono = 0.0
            if sink.initialized:
                sink.last_write_mono = now
                if (
                    sink.backoff > _SINK_INITIAL_BACKOFF_SECONDS
                    and sink.initialized_mono > 0.0
                    and now - sink.initialized_mono >= _SINK_STABLE_SECONDS
                ):
                    sink.backoff = _SINK_INITIAL_BACKOFF_SECONDS
            return True
        except Exception as exc:
            self._drop_sink_connection(sink, reason=f"{type(exc).__name__}: {exc}")
            return False

    def _bootstrap_sink(
        self,
        sink: _FlvChannelSink,
        *,
        ext_head: bytes,
        cached_metadata: bytes | None,
        cached_avc_seq: bytes,
        cached_aac_seq: bytes | None,
        gop_tags: list[tuple[int, bytes]],
        ts_ms: int,
        now_mono: float,
        last_audio_dts: int | None = None,
    ) -> bool:
        bootstrap_ts = gop_tags[0][0] if gop_tags else ts_ms
        wall_ms = int(time.time() * 1000) + self._clock_offset_ms()
        bootstrap_wall_ms = max(0, wall_ms - max(0, ts_ms - bootstrap_ts))

        meta_data = (
            _rewrite_metadata_stream_name(cached_metadata, sink.stream_name)
            if cached_metadata is not None
            else _amf0_string("onMetaData") + encode_amf0_object({"streamName": sink.stream_name})
        )
        chunks = [
            ext_head,
            build_flv_tag(_FLV_SCRIPT, meta_data, bootstrap_ts),
            build_flv_tag(_FLV_VIDEO, cached_avc_seq, bootstrap_ts),
        ]
        if cached_aac_seq is not None:
            # Keep the AAC header on the sample clock and within half of Protect's 1 s A/V sync window,
            # but never after the audio that follows it: Protect drops connections whose audio goes backward (#426).
            default_audio_dts = max(0, bootstrap_ts) * _FLV_AUDIO_TICKS_PER_MS
            candidate_dts = next(
                (_EXTENDED_TRAILER.unpack_from(wire, len(wire) - _EXTENDED_TRAILER.size)[2]
                 for _, wire in gop_tags if wire[0] == _FLV_AUDIO),
                last_audio_dts,
            )
            bootstrap_audio_dts = (
                candidate_dts
                if candidate_dts is not None
                and candidate_dts - default_audio_dts <= 500 * _FLV_AUDIO_TICKS_PER_MS
                else default_audio_dts
            )
            chunks.append(build_flv_tag(
                _FLV_AUDIO, cached_aac_seq, bootstrap_audio_dts // _FLV_AUDIO_TICKS_PER_MS, dts=bootstrap_audio_dts,
            ))
        chunks.append(build_clock_sync_tag(bootstrap_ts, bootstrap_wall_ms))
        for _tag_ts, tag_wire in gop_tags:
            chunks.append(tag_wire)

        if not self._write_to_sink(sink, b"".join(chunks)):
            return False
        sink.initialized = True
        sink.initialized_mono = now_mono
        sink.last_write_mono = now_mono
        sink.last_sync_mono = now_mono
        host, port, encrypted = parse_flv_destination(sink.destination)
        LOG.info(
            "FLV relay active for %s [%s] -> %s:%d (streamName=%s, encrypted=%s)",
            self.device_id,
            sink.channel,
            host,
            port,
            sink.stream_name,
            encrypted,
        )
        return True

    async def _stream_once(self) -> None:
        transcode = self._vaapi_transcode if self.transcoding else None
        args = [
            self.ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            # +nobuffer breaks VA-API filtergraph reinit (-38 ENOSYS) on HEVC transcode.
            "+genpts" if transcode is not None else "+genpts+nobuffer",
            "-rtsp_transport",
            "tcp",
            "-probesize",
            "1000000",
            "-analyzeduration",
            "2000000",
        ]
        if transcode is not None:
            if transcode.hardware_decode:
                args.extend([
                    "-hwaccel", "vaapi", "-hwaccel_device", transcode.device,
                    "-hwaccel_output_format", "vaapi",
                ])
            else:
                args.extend(["-vaapi_device", transcode.device])
        args.extend(["-i", self.rtsp_url, "-map", "0:v:0"])
        if transcode is not None:
            if not transcode.hardware_decode:
                args.extend(["-vf", "format=nv12,hwupload"])
            # Keep the camera's keyframes so GOPs line up; no B-frames for Protect's FLV ingest.
            args.extend([
                "-c:v", "h264_vaapi", "-profile:v", "high", "-bf", "0",
            ])
            if transcode.cqp is None:
                args.extend(["-b:v", "8M", "-maxrate", "12M"])
            else:
                args.extend(["-rc_mode", "CQP", "-qp", str(transcode.cqp)])
            args.extend(["-force_key_frames", "source"])
        else:
            args.extend(["-c:v", "copy"])
        args.extend([
            # Protect's relay needs legacy AVC tags even when FFmpeg can mux other codecs.
            "-tag:v",
            str(_FLV_AVC_CODEC_TAG),
        ])
        self._stream_has_audio = self._should_transcode_audio()
        if self._stream_has_audio:
            args.extend([
                "-map", "0:a:0?", "-c:a", "aac", "-ar", str(_FLV_AUDIO_CLOCKRATE), "-ac", "1", "-b:a", "64k",
            ])
        else:
            args.append("-an")
        args.extend(
            [
                "-f",
                "flv",
                "-flvflags",
                "no_duration_filesize",
                "-metadata",
                f"streamName={_STREAM_NAME_PLACEHOLDER}",
                "pipe:1",
            ]
        )

        if not self._camera_clock_enabled or time.monotonic() < self._clock_retry_at:
            await self._stream_flv(args)
            return

        camera_clock = CameraClock()
        read_fd, write_fd = os.pipe()
        probe_read = os.fdopen(read_fd, "rb", buffering=0)
        probe_write = os.fdopen(write_fd, "wb", buffering=0)
        transport: asyncio.ReadTransport | None = None
        probe_task: asyncio.Task[None] | None = None
        try:
            stream = asyncio.StreamReader()
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(stream), probe_read,
            )
            probe_task = asyncio.create_task(camera_clock.read_probe(stream, self.device_id))
            self._camera_clock = camera_clock
            # Both muxers use the same FFmpeg input origin without -copyts.
            await self._stream_flv(
                [*args, *CameraClock.probe_output_args(write_fd)], probe_write=probe_write,
            )
        except Exception as exc:
            if (
                not self._stream_established
                and not self.avc_incompatible
                and not self._cqp_fallback_needed
                and self._clock_startup_failed
            ):
                self._clock_retry_at = time.monotonic() + self._clock_backoff
                self._clock_backoff = min(15.0, self._clock_backoff * 2)
                LOG.warning("AI Port camera clock probe startup failed for %s", self.device_id)
                raise _ClockProbeStartupError from exc
            raise
        finally:
            probe_write.close()
            if probe_task is not None:
                probe_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await probe_task
            if transport is not None:
                transport.close()
            else:
                probe_read.close()
            self._camera_clock = None
            if camera_clock.calibrated:
                self._clock_backoff = 1.0
                self._clock_retry_at = 0.0

    async def _stream_flv(self, args: list[str], *, probe_write: BinaryIO | None = None) -> None:
        # Dial all registered sinks concurrently while ffmpeg starts pulling RTSP
        for sink in list(self._sinks.values()):
            self._maybe_start_sink_connect(sink)

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **({"pass_fds": (probe_write.fileno(),)} if probe_write is not None else {}),
        )
        self._proc = proc
        if probe_write is not None:
            probe_write.close()
        assert proc.stdout is not None
        stderr_task = asyncio.create_task(self._drain_stderr(proc))
        try:
            # Demand may have changed while subprocess creation was in flight.
            self.refresh_audio()
            if self._audio_upgrade_pending:
                return
            # Read 9-byte FLV header + 4-byte PreviousTagSize0; set Protect extendedFormat bit (0x02)
            # Base startup handling on the launched command even if demand has since changed.
            header_timeout = (
                self.audio_header_timeout if self._stream_has_audio else self.video_header_timeout
            )
            try:
                flv_head = await asyncio.wait_for(
                    proc.stdout.readexactly(13),
                    timeout=header_timeout,
                )
            except TimeoutError as exc:
                if self._stream_has_audio:
                    raise _AudioHeaderError(
                        f"FLV header timed out after {header_timeout:.1f}s with audio enabled"
                    ) from exc
                raise
            except asyncio.IncompleteReadError as exc:
                # FFmpeg can close stdout before its startup error arrives on stderr.
                await asyncio.wait({stderr_task}, timeout=_STDERR_DRAIN_TIMEOUT)
                if self._audio_upgrade_pending:
                    return
                if _FLV_AVC_TAG_REJECTION in self._last_stderr:
                    if self._vaapi_transcode is not None and not self.transcoding:
                        self.transcoding = True
                        LOG.info(
                            "FLV relay for %s: source is not H.264, re-encoding with VA-API (%s)",
                            self.device_id, self._vaapi_transcode.device,
                        )
                        raise _TranscodeSwitch from exc
                    self.avc_incompatible = True
                    raise RuntimeError("FFmpeg rejected the camera codec for AVC FLV") from exc
                if self._stream_has_audio and _AUDIO_OUTPUT_INIT_ERROR_RE.match(self._last_stderr):
                    raise _AudioHeaderError(
                        "FFmpeg could not initialize audio before writing the FLV header"
                    ) from exc
                raise
            if not flv_head.startswith(b"FLV"):
                raise RuntimeError(f"FFmpeg did not emit FLV header: {flv_head[:4]!r}")
            if self._stream_has_audio:
                self._audio_header_failures = 0
                self._next_audio_retry_mono = 0.0
            ext_head = bytes([*flv_head[:4], (flv_head[4] & 0x05) | 0x02, *flv_head[5:]])
            self.last_error = None

            cached_metadata: bytes | None = None
            cached_avc_seq: bytes | None = None
            cached_aac_seq: bytes | None = None
            audio_clock = _AacSampleClock()
            sequence_dims: tuple[int, int] | None = None
            avc_nal_length_size = 4
            logged_nal_strip = False
            gop_tags: list[tuple[int, bytes]] = []
            gop_bytes = 0
            local_gop_tags: list[tuple[int, bytes]] = []
            local_gop_bytes = 0
            last_video_mono = time.monotonic()

            while not (self._stopped or self._audio_upgrade_pending) and (
                self._sinks or self.has_local_consumers
            ):
                tag_hdr = await asyncio.wait_for(proc.stdout.readexactly(11), timeout=20.0)
                tag_type = tag_hdr[0]
                data_size = (tag_hdr[1] << 16) | (tag_hdr[2] << 8) | tag_hdr[3]
                ts_ms = (
                    (tag_hdr[7] << 24)
                    | (tag_hdr[4] << 16)
                    | (tag_hdr[5] << 8)
                    | tag_hdr[6]
                )
                body_and_prev = await asyncio.wait_for(
                    proc.stdout.readexactly(data_size + 4), timeout=20.0
                )
                data = body_and_prev[:-4]

                if tag_type == _FLV_VIDEO:
                    last_video_mono = time.monotonic()
                elif self._stream_established and time.monotonic() - last_video_mono > _VIDEO_STALL_TIMEOUT_SECONDS:
                    raise TimeoutError(f"no video for {_VIDEO_STALL_TIMEOUT_SECONDS:.0f}s while audio continues")

                if tag_type == _FLV_SCRIPT:
                    cached_metadata = data
                    for sink in list(self._sinks.values()):
                        if sink.initialized:
                            fixed = _rewrite_metadata_stream_name(data, sink.stream_name)
                            self._write_to_sink(
                                sink, build_flv_tag(_FLV_SCRIPT, fixed, ts_ms)
                            )
                    continue

                if tag_type == _FLV_VIDEO and data_size >= 2 and data[0] == 0x17 and data[1] == 0x00:
                    if data_size >= 10 and data[5] == 0x01:
                        avc_nal_length_size = (data[9] & 0x03) + 1
                    cached_avc_seq = normalize_avc_sequence_header(data)
                    sequence_dims = avc_sequence_dimensions(cached_avc_seq)
                    if data != self._avc_sequence:
                        self._keyframe = None
                        self._keyframe_at = 0.0
                        gop_tags = []
                        gop_bytes = 0
                        local_gop_tags = []
                        local_gop_bytes = 0
                        self._gop = []
                        self._gop_anchors.clear()
                    self._avc_sequence = data
                    self._publish_local(tag_type, build_flv_tag(_FLV_VIDEO, data, ts_ms, extended=False), ts_ms)
                    seq_wire = build_flv_tag(_FLV_VIDEO, cached_avc_seq, ts_ms)
                    for sink in list(self._sinks.values()):
                        if sink.initialized:
                            self._write_to_sink(sink, seq_wire)
                    continue

                if (
                    tag_type == _FLV_AUDIO
                    and data_size >= 2
                    and (data[0] >> 4) == 10
                    and data[1] == 0x00
                ):
                    cached_aac_seq = data
                    self._aac_sequence = data
                    seq_wire = build_flv_tag(_FLV_AUDIO, cached_aac_seq, ts_ms, dts=audio_clock.config_dts(ts_ms))
                    self._publish_local(tag_type, seq_wire[:-_EXTENDED_TRAILER.size], ts_ms)
                    for sink in list(self._sinks.values()):
                        if sink.initialized:
                            self._write_to_sink(sink, seq_wire)
                    continue

                protect_data: bytes | None = data
                if tag_type == _FLV_VIDEO:
                    protect_data = strip_avc_aux_nalus(data, nal_length_size=avc_nal_length_size)
                    if protect_data is not data and not logged_nal_strip:
                        LOG.debug("Stripped H.264 AUD/SEI for %s", self.device_id)
                        logged_nal_strip = True

                now_mono = time.monotonic()
                is_keyframe = (
                    tag_type == _FLV_VIDEO
                    and data_size >= 2
                    and data[0] == 0x17
                    and data[1] == 0x01
                    and protect_data is not None
                )
                # Swap in audio at a GOP boundary once Protect has the video-only stream.
                if is_keyframe and self._stream_established and self._live_audio_retry_due(now_mono):
                    LOG.info(
                        "FLV relay retrying audio for %s (%s) on its video-only stream",
                        self.device_id,
                        self.stream_name or ",".join(self._sinks),
                    )
                    self._use_audio = True
                    self._audio_upgrade_pending = True
                    break
                if is_keyframe and sequence_dims is not None:
                    # Protect initializes live view from the sequence header sent at connect and
                    # ignores later in-band SPS changes. Sources that ramp resolution at startup
                    # (e.g. Nest WebRTC through Scrypted, 640x360 -> 1920x1080) would otherwise
                    # leave live view failing until the next reconnect, while recording continues.
                    inband_dims = inband_sps_dimensions(data, nal_length_size=avc_nal_length_size)
                    if inband_dims is not None and inband_dims != sequence_dims:
                        last = self._last_format_restart_mono
                        if last is None or now_mono - last >= _FORMAT_RESTART_MIN_INTERVAL_SECONDS:
                            self._last_format_restart_mono = now_mono
                            raise _VideoFormatChange(
                                "video size changed from {}x{} to {}x{}".format(*sequence_dims, *inband_dims)
                            )
                std_wire = tag_hdr + body_and_prev
                clockrate = _FLV_CLOCKRATES.get(tag_type, _FLV_SCRIPT_CLOCKRATE)
                dts = (audio_clock.advance(ts_ms) if tag_type == _FLV_AUDIO
                       else ts_ms * clockrate // _FLV_SCRIPT_CLOCKRATE)
                raw_wire = std_wire + build_extended_trailer(dts, clockrate=clockrate)
                if (self.motion_video is not None and self.motion_video.enabled and self._avc_sequence
                        and tag_type == _FLV_VIDEO and data[1:2] == b"\x01"):
                    self.motion_video.append(self._avc_sequence, raw_wire, is_keyframe, ts_ms, int(now_mono * 1000))
                wall_ms = int(time.time() * 1000) + self._clock_offset_ms()

                if tag_type in (_FLV_VIDEO, _FLV_AUDIO):
                    if not self._stream_established and cached_avc_seq is not None and is_keyframe:
                        self._stream_established = True
                        self._transcode_verified |= self.transcoding
                        if self._consecutive_failures > 0:
                            LOG.info(
                                "FLV relay for %s (%s) recovered after %d failed attempt(s)",
                                self.device_id,
                                self.stream_name or ",".join(self._sinks),
                                self._consecutive_failures,
                            )
                            self._consecutive_failures = 0
                    self.last_stream_clock_ms = ts_ms
                    self.last_wall_clock_ms = wall_ms
                if tag_type == _FLV_VIDEO:
                    self.last_video_stream_clock_ms = ts_ms
                    self.last_video_wall_clock_ms = wall_ms

                # Keep raw video tags (including recovery-point SEI on open-GOP streams) for local decoders.
                local_gop_tags, local_gop_bytes = _update_gop_cache(
                    local_gop_tags, local_gop_bytes, ts_ms, raw_wire, is_keyframe=is_keyframe
                )
                if is_keyframe:
                    self._keyframe = local_gop_tags[0]
                    self._keyframe_at = now_mono
                    self._media_changed.set()
                if is_keyframe or not local_gop_tags:
                    self._gop_anchors.clear()
                self._gop = local_gop_tags
                if tag_type == _FLV_VIDEO:
                    if local_gop_tags:
                        self._gop_anchors.append((ts_ms, wall_ms))
                    self._publish_local(tag_type, std_wire, ts_ms, wall_ms=wall_ms)
                elif tag_type == _FLV_AUDIO:
                    self._publish_local(tag_type, std_wire, ts_ms)

                if protect_data is None:
                    continue

                protect_wire = (
                    raw_wire
                    if protect_data is data
                    else build_flv_tag(_FLV_VIDEO, protect_data, ts_ms)
                )
                gop_tags, gop_bytes = _update_gop_cache(
                    gop_tags, gop_bytes, ts_ms, protect_wire, is_keyframe=is_keyframe
                )

                any_active = False
                for sink in list(self._sinks.values()):
                    if sink.closed:
                        continue
                    if sink.writer is None:
                        self._maybe_start_sink_connect(sink)
                        continue
                    if not sink.initialized:
                        if cached_avc_seq is None or not gop_tags:
                            continue
                        ok = self._bootstrap_sink(
                            sink,
                            ext_head=ext_head,
                            cached_metadata=cached_metadata,
                            cached_avc_seq=cached_avc_seq,
                            cached_aac_seq=cached_aac_seq,
                            gop_tags=gop_tags[:-1],
                            ts_ms=ts_ms,
                            now_mono=now_mono,
                            last_audio_dts=audio_clock.last_dts,
                        )
                        if not ok:
                            continue
                    elif is_keyframe and now_mono - sink.last_sync_mono >= 2.0:
                        sync_wire = build_clock_sync_tag(ts_ms, wall_ms)
                        if not self._write_to_sink(sink, sync_wire):
                            continue
                        sink.last_sync_mono = now_mono

                    if self._write_to_sink(sink, protect_wire):
                        any_active = True

                self.running = any_active and bool(self._sinks)
        except (asyncio.IncompleteReadError, TimeoutError):
            if not self._audio_upgrade_pending:
                raise
        finally:
            if self.motion_video is not None:
                self.motion_video.reset(int(time.monotonic() * 1000))
            await terminate_process(proc)
            self._proc = None
            if self._stopped:
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stderr_task
            else:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stderr_task, timeout=_STDERR_DRAIN_TIMEOUT)
            await self._reset_all_sinks()

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stderr is None:
            return
        last_priority = -1
        while True:
            line = await proc.stderr.readline()
            if not line:
                return
            text = redact_stream_urls(
                line.decode("utf-8", errors="replace").strip(),
                stream_url=self.rtsp_url,
            )
            if not text:
                continue
            if self._camera_clock is not None and _CLOCK_STARTUP_ERROR.search(text):
                self._clock_startup_failed = True

            priority = 1  # Ordinary stderr, updated until a specific error is found.
            if _FLV_AVC_TAG_REJECTION in text:
                priority = 5
            elif _CQP_FALLBACK_ERROR_RE.search(text):
                self._cqp_fallback_needed = True
                priority = 4
            elif _AUDIO_OUTPUT_INIT_ERROR_RE.match(text):
                priority = 3
            elif _VIDEO_ENCODER_ERROR_RE.match(text):
                priority = 2
            elif _FFMPEG_SUMMARY_RE.search(text):
                priority = 0

            clipped = text[:240]
            if priority > last_priority or priority == last_priority == 1:
                self._last_stderr = clipped
                last_priority = priority
            LOG.debug("ffmpeg[%s]: %s", self.device_id, clipped)
