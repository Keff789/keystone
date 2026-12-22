"""Unit and synthetic loopback tests for Keystone virtual AI Port X (0xa5f5)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shlex
import shutil
import socket
import ssl
import struct
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from PIL import Image
from yarl import URL

from keystone import aiport, aiport_flv, hw_probe
from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_basic_motion import BasicMotionPolicy
from keystone.aiport_detector import (
    Detection,
    MotionGate,
    SmartDetectTracker,
    SnapshotRingBuffer,
)
from keystone.aiport_flv import (
    MotionVideoBuffer,
    build_clock_sync_tag,
    build_flv_tag,
    normalize_avc_sequence_header,
    parse_flv_destination,
    redact_credentials,
)
from keystone.config import Config, OnvifMotionSource, load_config
from keystone.discovery import build_discovery_response, parse_discovery_query
from keystone.lpr import PlateDetection
from keystone.tls import (
    build_server_ssl_context,
    cert_fingerprint_sha256,
    ensure_device_certificate,
)


def _encode_jpeg(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_jpeg(color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    return _encode_jpeg(Image.new("RGB", (320, 180), color))


def _person_entry_frames() -> tuple[bytes, bytes]:
    scene = Image.new("RGB", (320, 180), "gray")
    empty = _encode_jpeg(scene)
    scene.paste("white", (32, 36, 96, 144))
    return empty, _encode_jpeg(scene)


def _standard_flv_tags(
    flv: bytes, *, extended: bool = False, trailers: list[tuple[int, int, int]] | None = None,
) -> list[tuple[int, int, bytes]]:
    assert flv[:4] == b"FLV\x01" and bool(flv[4] & 0x02) is extended
    tags = []
    offset = 13
    while offset < len(flv):
        header = flv[offset:offset + 11]
        size = int.from_bytes(header[1:4], "big")
        timestamp = int.from_bytes(header[7:8] + header[4:7], "big")
        end = offset + 11 + size
        assert int.from_bytes(flv[end:end + 4], "big") == size + 11
        offset = end + 4
        if extended:
            clockrate, cts, dts = struct.unpack_from(">IIq", flv, offset)
            assert clockrate == {8: 48000, 9: 90000}.get(header[0], 1000)
            assert cts == 0
            if header[0] != 8:
                assert dts == timestamp * clockrate // 1000
            if trailers is not None:
                trailers.append((clockrate, cts, dts))
            offset += 16
        tags.append((header[0], timestamp, flv[end - size:end]))
    assert offset == len(flv)
    return tags


async def _encode_test_flv(ffmpeg: str, size: str, frames: int) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        ffmpeg, "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=blue:s={size}:r=8",
        "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", "-tune", "zerolatency",
        "-g", "8", "-frames:v", str(frames), "-f", "flv", "pipe:1",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        encoded, error = await asyncio.wait_for(proc.communicate(), 10)
    finally:
        await aiport_flv.terminate_process(proc)
    if b"Unknown encoder" in error and b"libx264" in error:
        pytest.skip("FFmpeg has no libx264 encoder")
    assert proc.returncode == 0, error.decode()
    return encoded


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _FakeDetector:
    async def prepare(self) -> None:
        return None

    async def detect(
        self, image_bytes: bytes, *, confidence_threshold: float | None = None
    ) -> list[Detection]:
        return []


async def test_aiport_start_warns_once_for_unavailable_explicit_decode(tmp_path, monkeypatch, caplog):
    cfg = Config(state_dir=tmp_path)
    cfg.device.bind_host = cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.aiport.mgmt_port = 0
    cfg.acceleration.ffmpeg_hwaccel = "videotoolbox"
    cfg.resolve_defaults()
    monkeypatch.setattr(hw_probe, "probe_video_decode", lambda *_: (None, None))
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())

    await svc.start()
    try:
        await svc.start()
        warnings = [
            record.getMessage() for record in caplog.records
            if record.name == aiport.__name__ and record.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "acceleration.ffmpeg_hwaccel=videotoolbox" in warnings[0]
        assert "decode video in software" in warnings[0]
    finally:
        await svc.stop()


def test_flv_clock_sync_and_destination_parser():
    import struct

    tag = build_clock_sync_tag(12500, 1796144558972)
    assert tag[0] == 0x12
    assert b"onClockSync" in tag
    assert b"streamClock" in tag
    assert b"streamClockBase" in tag
    assert b"wallClock" in tag
    # Verify 16-byte Protect extendedFlv trailer: (clockrate=1000, cts=0, dts=12500)
    data_size = (tag[1] << 16) | (tag[2] << 8) | tag[3]
    assert len(tag) == 11 + data_size + 4 + 16
    assert struct.unpack(">IIq", tag[-16:]) == (1000, 0, 12500)

    host, port, enc = parse_flv_destination("tcp://192.168.1.1:7550?retryInterval=1&connectTimeout=5")
    assert (host, port, enc) == ("192.168.1.1", 7550, False)

    host2, port2, enc2 = parse_flv_destination("tcp://192.168.1.1:7551?encrypted=true")
    assert (host2, port2, enc2) == ("192.168.1.1", 7551, True)

    assert (
        redact_credentials("Error opening rtsp://camera:examplepass@192.0.2.50:554/stream")
        == "Error opening rtsp://camera:***@192.0.2.50:554/stream"
    )

    # Multi-SPS / multi-PPS AVC sequence header (as emitted by Scrypted Nest ONVIF)
    dup_avc = bytes.fromhex(
        "170000000001640028ffe2"
        "001067640028acd201e0089f9601b4284d40"
        "001067640028acd201e0089f9601b4284d40"
        "02000568ee06e0c0000668ee06e0c000fdf8f800"
    )
    canon = normalize_avc_sequence_header(dup_avc)
    assert len(canon) == 37
    assert canon[10] == 0xE1  # single SPS
    assert canon[29] == 0x01  # single PPS
    assert normalize_avc_sequence_header(canon) == canon


@pytest.mark.parametrize(("tag_type", "clockrate", "dts"), [(9, 90000, 1890), (8, 48000, 1008), (18, 1000, 21)])
def test_build_flv_tag_defaults_to_native_clockrate(tag_type, clockrate, dts):
    tag = build_flv_tag(tag_type, b"payload", 21)
    assert tag[:-16] == build_flv_tag(tag_type, b"payload", 21, extended=False)
    assert struct.unpack(">IIq", tag[-16:]) == (clockrate, 0, dts)


def test_build_flv_tag_accepts_explicit_clockrate_and_dts():
    tag = build_flv_tag(8, b"payload", 21, dts=1024)
    assert struct.unpack(">IIq", tag[-16:]) == (48000, 0, 1024)
    tag = build_flv_tag(8, b"payload", 21, clockrate=8000)
    assert struct.unpack(">IIq", tag[-16:]) == (8000, 0, 168)
    assert aiport_flv.build_extended_trailer(21) == struct.pack(">IIq", 1000, 0, 21)


@pytest.mark.parametrize(
    ("timestamps", "expected"),
    [
        ([0, 21, 42, 64, 85, 106, 128], [0, 1024, 2048, 3072, 4096, 5120, 6144]),
        ([0, 21, 43, 64, 85, 107, 128], [0, 1024, 2048, 3072, 4096, 5120, 6144]),
        ([5000, 5021, 5043, 5064], [240000, 241024, 242048, 243072]),
        ([0, 21, 500, 521, 521, 520, 542], [0, 1024, 24000, 25024, 25024, 25024, 26048]),
        ([2147483628, 1, 22, 44], [2147483628 * 48, 48, 1072, 2096]),
    ],
)
def test_flv_aac_sample_clock(timestamps, expected):
    clock = aiport_flv._AacSampleClock()
    assert [clock.advance(ts) for ts in timestamps] == expected
    assert clock.config_dts(timestamps[-1]) >= expected[-1]
    if timestamps[0] == 2147483628:
        wrap_clock = aiport_flv._AacSampleClock()
        wrap_clock.advance(2147483628)
        assert wrap_clock.config_dts(1) == 48


def test_bootstrap_sink_aac_sequence_header_dts():
    from keystone.aiport_flv import FlvStreamRelay, _FlvChannelSink

    ext_head = b"FLV\x01\x07\x00\x00\x00\x09\x00\x00\x00\x00"
    avc_seq = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x04\x67\x42\x00\x1e\x01\x00\x01\x68"
    aac_seq = b"\xaf\x00\x11\x88"

    def bootstrap_audio_dts(gop_tags, ts_ms, last_audio_dts):
        relay = FlvStreamRelay(
            ffmpeg_path="ffmpeg",
            device_id="CAM_BOOT",
            rtsp_url="rtsp://192.0.2.10/stream",
            destination="tcp://192.0.2.1:7550",
            stream_name="CAM_BOOT_0",
        )
        written = bytearray()
        relay._write_to_sink = lambda _sink, data: (written.extend(data), True)[1]  # type: ignore[method-assign]
        sink = _FlvChannelSink(channel="video2", destination="tcp://192.0.2.1:7550", stream_name="CAM_BOOT_1")
        assert relay._bootstrap_sink(
            sink,
            ext_head=ext_head,
            cached_metadata=None,
            cached_avc_seq=avc_seq,
            cached_aac_seq=aac_seq,
            gop_tags=gop_tags,
            ts_ms=ts_ms,
            now_mono=10.0,
            last_audio_dts=last_audio_dts,
        )
        trailers: list[tuple[int, int, int]] = []
        tags = _standard_flv_tags(bytes(written), extended=True, trailers=trailers)
        return next(dts for (kind, _, _), (_, _, dts) in zip(tags, trailers, strict=True) if kind == 8)

    cached_gop = [
        (5000, build_flv_tag(9, b"\x17\x01\x00\x00\x00\x00\x00\x00\x01\x65", 5000)),
        (5010, build_flv_tag(8, b"\xaf\x01\xaa", 5010, dts=240512)),
    ]
    assert bootstrap_audio_dts(cached_gop, ts_ms=5040, last_audio_dts=241536) == 240512
    # Delayed audio in the cached GOP falls back to bootstrap_ts so the IDR stays inside the 1 s sync window.
    delayed_gop = [
        (0, build_flv_tag(9, b"\x17\x01\x00\x00\x00\x00\x00\x00\x01\x65", 0)),
        (1479, build_flv_tag(8, b"\xaf\x01\xaa", 1479, dts=1479 * 48)),
    ]
    assert bootstrap_audio_dts(delayed_gop, ts_ms=1500, last_audio_dts=1479 * 48) == 0
    # At a fresh keyframe boundary (empty cached GOP), inherit recent last_audio_dts.
    assert bootstrap_audio_dts([], ts_ms=5000, last_audio_dts=239488) == 239488
    # Fall back to bootstrap_ts * 48 when last_audio_dts is missing.
    assert bootstrap_audio_dts([], ts_ms=5000, last_audio_dts=None) == 240000
    # Audio lagging video keeps the header at or before the next audio tag, which Protect requires (#426).
    assert bootstrap_audio_dts([], ts_ms=5000, last_audio_dts=200000) == 200000
    # #426: camera video clock one 90 kHz wrap ahead, audio ~10 s behind in ffmpeg's output order.
    lagging_gop = [
        (47_724_959, build_flv_tag(9, b"\x17\x01\x00\x00\x00\x00\x00\x00\x01\x65", 47_724_959)),
        (13_122, build_flv_tag(8, b"\xaf\x01\xaa", 13_122, dts=13_122 * 48)),
    ]
    assert bootstrap_audio_dts(lagging_gop, ts_ms=47_724_999, last_audio_dts=13_122 * 48) == 13_122 * 48


def _avcc_nalus(*nals: bytes, length_size: int = 4) -> bytes:
    return b"".join(len(nal).to_bytes(length_size, "big") + nal for nal in nals)


@pytest.mark.parametrize(
    ("video_header", "length_size", "nals", "expected"),
    [
        (0x17, 4, (b"\x09", b"\x67\x42", b"\x68", b"\x06\x80", b"\x65"),
         (b"\x67\x42", b"\x68", b"\x65")),
        (0x27, 4, (b"\x09", b"\x06", b"\x41"), (b"\x41",)),
        (0x37, 4, (b"\x09", b"\x01", b"\x06"), (b"\x01",)),
        (0x17, 2, (b"\x09", b"\x65\xaa", b"\x06"), (b"\x65\xaa",)),
        (0x17, 4, (b"\x09", b"\x06"), ()),
    ],
)
def test_strip_avc_aux_nalus(video_header, length_size, nals, expected):
    header = bytes([video_header, 1, 0, 0, 3])
    data = header + _avcc_nalus(*nals, length_size=length_size)
    stripped = aiport_flv.strip_avc_aux_nalus(data, nal_length_size=length_size)
    assert stripped == (header + _avcc_nalus(*expected, length_size=length_size) if expected else None)


@pytest.mark.parametrize(
    ("header", "body", "length_size"),
    [
        ("2701000000", _avcc_nalus(b"\x41", b"\x0c"), 4),
        ("2701000000", b"\x41", 4),
        ("2701000000", _avcc_nalus(b"\x09") + b"\x00\x00", 4),
        ("2701000000", _avcc_nalus(b"\x06") + b"\x00\x00\x00\x00", 4),
        ("2701000000", _avcc_nalus(b"\x09") + b"\x00\x00\x00\x02\x41", 4),
        ("1700000000", _avcc_nalus(b"\x09"), 4),
        ("1702000000", _avcc_nalus(b"\x09"), 4),
        ("1201000000", _avcc_nalus(b"\x09"), 4),
        ("1701000000", _avcc_nalus(b"\x09", length_size=5), 5),
        ("1701", b"", 4),
    ],
)
def test_strip_avc_aux_nalus_leaves_other_payloads_untouched(header, body, length_size):
    data = bytes.fromhex(header) + body
    assert aiport_flv.strip_avc_aux_nalus(data, nal_length_size=length_size) is data


@pytest.mark.parametrize(
    ("first_ms", "second_ms", "first_epoch", "second_epoch"),
    [
        (40_000, 8_000, None, None),
        (40_000, 8_000, None, object()),
        (8_000, 40_333, object(), None),
        (16_000, 37_000, object(), object()),
    ],
)
def test_tracker_preserves_tracks_across_clock_changes(
    first_ms, second_ms, first_epoch, second_epoch,
):
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (first,) = tracker.update(
        [person], frame, wall_ms=1_000_000 + first_ms, stream_ms=first_ms,
        clock_epoch=first_epoch, frame_timeline_ms=10_000,
    )
    leave, second = tracker.update(
        [person], frame, wall_ms=1_000_000 + second_ms, stream_ms=second_ms,
        clock_epoch=second_epoch, frame_timeline_ms=10_333,
        box_motion_fn=lambda _: False,
    )
    assert tracker.active
    assert second["descriptors"][0]["trackerID"] == first["descriptors"][0]["trackerID"]
    assert first["edgeType"] == second["edgeType"] == "enter"
    assert leave["edgeType"] == "leave"
    assert leave["clockWall"] == first["clockWall"] == 1_000_000 + first_ms
    assert leave["clockStream"] == first["clockStream"] == first_ms
    (end,) = tracker.update(
        [], frame, wall_ms=1_004_000 + second_ms, stream_ms=second_ms + 4_000,
        clock_epoch=second_epoch,
    )
    assert end["edgeType"] == "leave"
    assert end["clockWall"] >= second["clockWall"]


def test_tracker_expires_missing_track_after_outage_during_clock_switch():
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (enter,) = tracker.update(
        [person], frame, wall_ms=1_008_000, stream_ms=8_000,
        clock_epoch=object(), frame_timeline_ms=40_000,
    )

    (leave,) = tracker.update(
        [], frame, wall_ms=1_070_000, stream_ms=70_000, frame_timeline_ms=70_000,
    )
    assert leave["edgeType"] == "leave"
    assert leave["clockWall"] == enter["clockWall"]
    assert not tracker.active


def test_tracker_ignores_small_backward_wall_clock_adjustment():
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer(), allowed_types={"vehicle", "licensePlate"},
    )
    frame = _make_jpeg()
    vehicle = Detection("vehicle", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (enter,) = tracker.update([vehicle], frame, wall_ms=1_000_000, stream_ms=1000)
    assert enter["edgeType"] == "enter"
    assert tracker.update([vehicle], frame, wall_ms=999_995, stream_ms=995) == []
    assert tracker.active
    assert tracker.last_frame_wall_ms == 1_000_000
    assert tracker.lpr_candidates(tracker.last_frame_wall_ms, lock_conf=0.99)
    # A subsequent forced leave must still use the original clock floor.
    tracker._tracks.clear()
    (leave,) = tracker.update([], frame, wall_ms=999_996, stream_ms=996)
    assert (leave["clockWall"], leave["clockStream"]) == (1_000_000, 1000)


def test_tracker_clamps_small_stream_regression_when_wall_time_advances():
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (enter,) = tracker.update([person], frame, wall_ms=1_000_000, stream_ms=1000)
    (moving,) = tracker.update([person], frame, wall_ms=1_000_500, stream_ms=995)
    assert moving["edgeType"] == "moving"
    assert moving["clockWall"] == 1_000_500
    assert moving["clockStream"] == enter["clockStream"] == 1000


def test_motion_gate_and_smart_detect_tracker_lifecycle():
    gate = MotionGate(threshold=3.0)
    dark = _make_jpeg((10, 10, 10))
    bright = _make_jpeg((180, 180, 180))
    assert gate.has_motion(dark) is True  # first frame initializes baseline
    assert gate.has_motion(dark) is False  # static scene
    assert gate.has_motion(bright) is True  # motion

    snaps = SnapshotRingBuffer(max_items=16)
    tracker = SmartDetectTracker(
        device_id="AABBCCDDEEFF",
        snapshots=snaps,
        confirm_hits=2,
        leave_grace_ms=2000,
        moving_interval_ms=400,
    )
    det = Detection(
        object_type="vehicle",
        confidence=0.62,
        box_1000=(200, 200, 300, 250),
        box_norm=(0.2, 0.2, 0.5, 0.45),
        vehicle_type="car",
    )

    # First hit (below instant_confirm) does not emit enter yet
    assert tracker.update([det], bright, wall_ms=1000, stream_ms=100) == []

    # Second hit confirms track and emits enter
    ev_enter = tracker.update([det], bright, wall_ms=1500, stream_ms=600)
    assert len(ev_enter) == 1
    assert ev_enter[0]["edgeType"] == "enter"
    assert ev_enter[0]["deviceID"] == "AABBCCDDEEFF"
    assert ev_enter[0]["zonesStatus"] == {"1": {"level": 62, "status": "enter"}}
    desc = ev_enter[0]["descriptors"][0]
    assert desc["trackerID"] == 1000
    assert desc["confidenceLevel"] == 62
    assert "id" not in desc and "confidence" not in desc
    assert all(type(v) is int for v in desc["coord"])
    assert all(type(v) is int for v in desc["coord3d"])

    # Moving update after interval
    ev_move = tracker.update([det], bright, wall_ms=2100, stream_ms=1200)
    assert len(ev_move) == 1
    assert ev_move[0]["edgeType"] == "moving"

    # Object disappears past leave_grace_ms -> emits leave with cached crop + full-FoV JPEGs
    ev_leave = tracker.update([], bright, wall_ms=4500, stream_ms=3600)
    assert len(ev_leave) == 1
    leave = ev_leave[0]
    assert leave["edgeType"] == "leave"
    assert leave["zonesStatus"] == {"1": {"level": 62, "status": "leave"}}
    assert len(leave["smartDetectSnapshots"]) == 1
    snap_entry = leave["smartDetectSnapshots"][0]
    assert snap_entry["trackerID"] == 1000
    assert "trackerId" not in snap_entry
    assert snap_entry["smartDetectSnapshotType"] == "vehicle"
    assert snap_entry["boundingBox"] == [200, 200, 300, 250]
    assert "smartDetectSnapshotName" not in snap_entry
    assert leave["trackerIDAttrMap"]["1000"]["trackerId"] == 1000
    assert leave["trackerIDAttrMap"]["1000"]["confidence"] == 62
    assert leave["trackerIDAttrMap"]["1000"]["zone"] == [1]
    assert "trackerIdAttrMap" not in leave
    assert leave["smartDetectSnapshotFullFoVWidth"] == 320
    assert leave["smartDetectSnapshotFullFoVHeight"] == 180
    crop_jpg = snaps.get(snap_entry["smartDetectSnapshot"])
    assert crop_jpg is not None and crop_jpg.startswith(b"\xff\xd8\xff")
    full_jpg = snaps.get(leave["smartDetectSnapshotFullFoV"])
    assert full_jpg is not None and full_jpg.startswith(b"\xff\xd8\xff")


def test_aiport_discovery_tlv():
    mac = "02AABBCCDDEE"
    assert parse_discovery_query(b"\x01\x00\x00\x00", mac) == 0
    pkt = build_discovery_response(
        {"mac": mac, "type": "UP AI PORT X", "sysid": "0xa5f5", "version": "5.0.0", "uptime": 12},
        ip="192.0.2.10",
        hostname="keystone-aiport",
        adopted=False,
    )
    assert b"UP AI PORT X" in pkt
    assert b"\xf5\xa5" in pkt  # 0xa5f5 little-endian


async def test_aiport_adopt_pair_and_snapshot_upload(tmp_path: Path):
    ctrl_dir = tmp_path / "ctrl"
    ctrl_cert, ctrl_key = ensure_device_certificate(ctrl_dir, "021122334455", "127.0.0.1")
    ctrl_ssl = build_server_ssl_context(ctrl_cert, ctrl_key)
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    ctrl_der = x509.load_pem_x509_certificate(ctrl_cert.read_bytes()).public_bytes(
        serialization.Encoding.DER
    )
    ctrl_fp = cert_fingerprint_sha256(ctrl_der)

    ctrl_port = _free_port()
    upload_port = _free_port()
    mgmt_port = _free_port()

    hello_seen = asyncio.Event()
    ready_seen = asyncio.Event()
    flags_seen = asyncio.Event()
    flags_payloads: list[dict] = []
    upload_seen = asyncio.Event()
    uploaded_bytes: list[bytes] = []
    ws_holder: dict[str, web.WebSocketResponse] = {}
    responses: dict[int, dict] = {}

    async def ws_avclient(request: web.Request) -> web.WebSocketResponse:
        assert request.headers.get("camera-model") == "0xa5f5"
        assert request.query.get("token") == "aiport-adopt-token"
        ws = web.WebSocketResponse(protocols=("secure_transfer",))
        await ws.prepare(request)
        ws_holder["ws"] = ws
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            fn = data.get("functionName")
            in_resp = int(data.get("inResponseTo") or 0)
            if in_resp:
                responses[in_resp] = data
                continue
            if fn == "ubnt_avclient_hello":
                await ws.send_bytes(
                    json.dumps(
                        {
                            "from": "UniFiVideo",
                            "to": "ubnt_avclient",
                            "responseExpected": False,
                            "functionName": "ubnt_avclient_hello",
                            "inResponseTo": data["messageId"],
                            "messageId": 100,
                            "payload": {"controllerName": "MockHome", "controllerVersion": "7.3.74"},
                        }
                    ).encode("utf-8")
                )
                await ws.send_bytes(
                    json.dumps(
                        {
                            "from": "UniFiVideo",
                            "to": "ubnt_avclient",
                            "responseExpected": True,
                            "functionName": "ubnt_avclient_paramAgreement",
                            "inResponseTo": 0,
                            "messageId": 101,
                            "payload": {"enableStatusCodes": True},
                        }
                    ).encode("utf-8")
                )
                hello_seen.set()
            elif fn == "EventFeatureFlagsUpdated":
                flags_payloads.append(data["payload"])
                flags_seen.set()
            elif fn == "EventAIPortStatus":
                if data["payload"].get("isStreaming") and data["payload"].get("isSmartDetectReady"):
                    ready_seen.set()
        return ws

    async def snapshot_upload(request: web.Request) -> web.Response:
        reader = await request.multipart()
        part = await reader.next()
        assert part is not None and part.name == "payload"
        uploaded_bytes.append(await part.read())
        upload_seen.set()
        return web.json_response({"success": True})

    ctrl_app = web.Application()
    ctrl_app.router.add_get("/camera/1.0/ws", ws_avclient)
    up_app = web.Application()
    up_app.router.add_post("/upload/snap1", snapshot_upload)

    runners = []
    for app, port in ((ctrl_app, ctrl_port), (up_app, upload_port)):
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port, ssl_context=ctrl_ssl).start()
        runners.append(runner)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = ctrl_port
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.aiport.mgmt_port = mgmt_port
    cfg.resolve_defaults()

    svc = AiPortService(cfg, expected_fingerprint=ctrl_fp, detector=_FakeDetector())  # type: ignore[arg-type]
    await svc.start()

    try:
        insecure_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        insecure_ctx.check_hostname = False
        insecure_ctx.verify_mode = ssl.CERT_NONE
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=insecure_ctx)) as sess:
            # Unauthenticated /api/1.2/manage without cookie or credentials must be rejected
            async with sess.post(
                f"https://127.0.0.1:{mgmt_port}/api/1.2/manage",
                json={
                    "mgmt": {
                        "token": "unauth-token",
                        "hosts": [f"127.0.0.1:{ctrl_port}"],
                        "protocol": "wss",
                    }
                },
            ) as r_unauth:
                assert r_unauth.status == 401

            async with sess.post(
                f"https://127.0.0.1:{mgmt_port}/api/1.2/manage",
                json={
                    "username": "ubnt",
                    "password": "ubnt",
                    "mgmt": {
                        "token": "aiport-adopt-token",
                        "hosts": [f"127.0.0.1:{ctrl_port}"],
                        "protocol": "wss",
                    },
                },
            ) as r:
                assert r.status == 200

        await asyncio.wait_for(hello_seen.wait(), timeout=10)
        for _ in range(40):
            if 101 in responses:
                break
            await asyncio.sleep(0.05)
        assert 101 in responses
        assert svc.adopted is True
        assert svc.authenticated is True

        # Verify GetStreamList & ChangeVideoSettings provisioning responses
        ws = ws_holder["ws"]
        for mid, fn in ((199, "GetStreamList"), (200, "ChangeVideoSettings")):
            await ws.send_bytes(
                json.dumps(
                    {
                        "from": "UniFiVideo",
                        "to": "ubnt_avclient",
                        "responseExpected": True,
                        "functionName": fn,
                        "inResponseTo": 0,
                        "messageId": mid,
                        "payload": {},
                    }
                ).encode("utf-8")
            )
        for _ in range(40):
            if 199 in responses and 200 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[199]["payload"] == {"list": []}
        assert "audio" in responses[200]["payload"]
        assert set(responses[200]["payload"]["video"].keys()) == {"video1", "video2", "video3"}

        # Pair a mock ONVIF camera
        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "OnvifStreamControl",
                    "inResponseTo": 0,
                    "messageId": 201,
                    "payload": {
                        "streamUrl": "rtsp://127.0.0.1:1/unused",
                        "width": 1920,
                        "height": 1080,
                        "fps": 25,
                        "audio": False,
                        "streaming": True,
                        "deviceID": "AABBCCDDEEFF",
                    },
                }
            ).encode("utf-8")
        )
        await asyncio.wait_for(flags_seen.wait(), timeout=10)
        await asyncio.wait_for(ready_seen.wait(), timeout=10)
        assert responses[201]["payload"]["status"] == "started"
        assert responses[201]["payload"]["usedPoints"] == 3
        assert flags_payloads[0]["deviceID"] == "AABBCCDDEEFF"
        assert flags_payloads[0]["smartDetect"] == [
            "person",
            "vehicle",
            "animal",
            "lineCrossing",
            "lineCrossingCounting",
            "package",
            "packageMaincam",
        ]
        assert flags_payloads[0]["audio"] == []

        # GetStreamList now lists the paired camera, and ResetAIPortStreams clears it
        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "GetStreamList",
                    "inResponseTo": 0,
                    "messageId": 203,
                    "payload": {},
                }
            ).encode("utf-8")
        )
        for _ in range(40):
            if 203 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[203]["payload"]["list"][0]["deviceID"] == "AABBCCDDEEFF"

        # Trigger GetRequest snapshot upload
        sample_jpg = _make_jpeg((40, 120, 220))
        svc.snapshots.put("smartdetectsnap_zone_1000_1234.jpg", sample_jpg)
        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "GetRequest",
                    "inResponseTo": 0,
                    "messageId": 202,
                    "payload": {
                        "what": "smartDetectZoneSnapshot",
                        "filename": "smartdetectsnap_zone_1000_1234.jpg",
                        "uri": f"https://127.0.0.1:{upload_port}/upload/snap1",
                        "deviceID": "AABBCCDDEEFF",
                    },
                }
            ).encode("utf-8")
        )
        await asyncio.wait_for(upload_seen.wait(), timeout=10)
        assert uploaded_bytes[0] == sample_jpg
        for _ in range(40):
            if 202 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[202]["payload"]["statusCode"] == 200

        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "ResetAIPortStreams",
                    "inResponseTo": 0,
                    "messageId": 204,
                    "payload": {},
                }
            ).encode("utf-8")
        )
        for _ in range(40):
            if 204 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[204]["payload"]["status"] == "ok"
        assert svc._cameras == {}
    finally:
        await svc.stop()
        for runner in runners:
            await runner.cleanup()


async def test_aiport_review_hardening_edge_cases(tmp_path: Path):
    """Regression coverage for auth, token redaction, video channels, zones, snapshots, rollover."""
    from keystone.aiport import PairedCameraState
    from keystone.aiport_detector import parse_protect_zones

    # Token redaction (#6)
    assert (
        redact_credentials("WSServerHandshakeError: wss://192.0.2.1:7442/camera/1.0/ws?token=secret123")
        == "WSServerHandshakeError: wss://192.0.2.1:7442/camera/1.0/ws?token=***"
    )

    # Zone polygon filtering & 60s rollover snapshot reset (#11, #18)
    snaps = SnapshotRingBuffer()
    zones = parse_protect_zones(
        {
            "2": {
                "coord": [500, 0, 1000, 0, 1000, 1000, 500, 1000],
                "objectTypes": ["person"],
            }
        }
    )
    tracker = SmartDetectTracker(
        device_id="AABBCCDDEEFF",
        snapshots=snaps,
        zones=zones,
        confirm_hits=1,
        max_event_ms=5_000,
    )
    frame_a = _make_jpeg((10, 20, 30))
    frame_b = _make_jpeg((200, 210, 220))
    # Person on left half (outside zone 2) -> ignored
    det_outside = Detection("person", 0.9, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    assert tracker.update([det_outside], frame_a, wall_ms=1_000, stream_ms=100) == []

    # Person on right half (inside zone 2) -> enters zone 2 with high conf
    det_in_hi = Detection("person", 0.95, (600, 200, 200, 600), (0.6, 0.2, 0.8, 0.8))
    ev1 = tracker.update([det_in_hi], frame_a, wall_ms=2_000, stream_ms=1_100)
    assert len(ev1) == 1 and ev1[0]["edgeType"] == "enter"
    assert ev1[0]["descriptors"][0]["zones"] == [2]
    assert "2" in ev1[0]["zonesStatus"]

    # Rollover at +6s with lower confidence -> leave uses t=2000, new event resets best to t=8000
    det_in_lo = Detection("person", 0.72, (600, 200, 200, 600), (0.6, 0.2, 0.8, 0.8))
    ev2 = tracker.update([det_in_lo], frame_b, wall_ms=8_000, stream_ms=7_100)
    assert [e["edgeType"] for e in ev2] == ["leave", "enter"]
    assert ev2[0]["smartDetectSnapshots"][0]["clockBestWall"] == 2_000

    # End second event -> must use t=8000, NOT t=2000 from first event
    ev3 = tracker.update([], frame_b, wall_ms=13_000, stream_ms=12_100)
    assert len(ev3) == 1 and ev3[0]["edgeType"] == "leave"
    assert ev3[0]["smartDetectSnapshots"][0]["clockBestWall"] == 8_000

    # Custom enrollment password disables factory ubnt/ubnt fallback (#4)
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.password = "CustomSecret99!"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    assert svc._password_matches("ubnt", "CustomSecret99!") is True
    assert svc._password_matches("ubnt", "ubnt") is False
    assert svc._password_matches("ui", "ui") is False

    # Empty objectTypes genuinely disables detections (#12)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = tracker
    svc._cameras["CAM1"] = cam
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": []})
    assert cam.enabled_types == set()
    assert tracker.allowed_types == set()

    # Missing named snapshot or empty requested camera returns 404, not another camera's frame (#8)
    cam.latest_frame = frame_a
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://127.0.0.1/s2")
    svc._cameras["CAM2"] = cam2
    miss_named = await svc._handle_get_request(
        {"what": "smartDetectZoneSnapshot", "filename": "missing.jpg", "uri": "https://127.0.0.1/u", "deviceID": "CAM1"}
    )
    assert miss_named["statusCode"] == 404
    miss_cam2 = await svc._handle_get_request(
        {"what": "snapshot", "filename": "", "uri": "https://127.0.0.1/u", "deviceID": "CAM2"}
    )
    assert miss_cam2["statusCode"] == 404

    # Secondary video2 disable must not stop active video1 destination (#9)
    res = await svc._handle_change_video_settings(
        {
            "deviceID": "CAM1",
            "video": {
                "video1": {
                    "avSerializer": {
                        "destinations": ["tcp://127.0.0.1:7550"],
                        "parameters": {"streamName": "CAM1_high"},
                    }
                },
                "video2": {
                    "avSerializer": {
                        "destinations": ["file:///dev/null"],
                        "parameters": {"streamName": "CAM1_med"},
                    }
                },
            },
        }
    )
    assert cam.destination == "tcp://127.0.0.1:7550"
    assert res["video"]["video1"]["avSerializer"]["destinations"] == ["tcp://127.0.0.1:7550"]
    await svc._stop_camera_pipelines(cam)


def test_stationary_parked_vehicle_suppression_and_wakeup():
    """Parked vehicles must close cleanly once stationary and stay silent until they move."""
    snaps = SnapshotRingBuffer(max_items=16)
    tracker = SmartDetectTracker(
        device_id="AABBCCDDEEFF",
        snapshots=snaps,
        confirm_hits=1,
        leave_grace_ms=3_500,
        max_event_ms=60_000,
        moving_interval_ms=2_000,
        stationary_timeout_ms=10_000,
    )
    frame_a = _make_jpeg((40, 80, 120))
    frame_b = _make_jpeg((160, 180, 200))

    # Car drives down the driveway (box moves across frames)
    det_arrive_1 = Detection("vehicle", 0.91, (400, 100, 250, 200), (0.40, 0.10, 0.65, 0.30), "car")
    det_arrive_2 = Detection("vehicle", 0.95, (250, 150, 270, 220), (0.25, 0.15, 0.52, 0.37), "car")
    det_parked = Detection("vehicle", 0.95, (108, 190, 285, 235), (0.108, 0.190, 0.393, 0.425), "car")
    det_parked_jitter = Detection("vehicle", 0.95, (109, 190, 285, 235), (0.109, 0.190, 0.394, 0.425), "car")

    ev_enter = tracker.update([det_arrive_1], frame_a, wall_ms=1_000, stream_ms=1_000)
    assert [e["edgeType"] for e in ev_enter] == ["enter"]
    assert tracker.active is True

    # Moves into parking spot at t=4s (best arrival frame)
    tracker.update([det_arrive_2], frame_a, wall_ms=2_500, stream_ms=2_500)
    tracker.update([det_parked], frame_a, wall_ms=4_000, stream_ms=4_000)

    # Sits stationary until t=14s (10s motionless) -> closes arrival event with arrival timestamp
    tracker.update([det_parked_jitter], frame_b, wall_ms=9_000, stream_ms=9_000)
    ev_leave = tracker.update([det_parked], frame_b, wall_ms=14_000, stream_ms=14_000)
    assert [e["edgeType"] for e in ev_leave] == ["leave"]
    assert ev_leave[0]["smartDetectSnapshots"][0]["clockBestWall"] == 4_000
    assert ev_leave[0]["descriptors"][0]["timestamp"] == 4_000
    assert tracker.active is False

    # Stays silent past 60s+ and across brief 1-frame occlusion (no 60s rollover spam!)
    assert tracker.update([det_parked_jitter], frame_b, wall_ms=75_000, stream_ms=75_000) == []
    assert tracker.update([], frame_b, wall_ms=76_000, stream_ms=76_000) == []
    assert tracker.update([det_parked], frame_b, wall_ms=135_000, stream_ms=135_000) == []
    assert tracker.active is False

    # Car starts backing out -> wakes up with a fresh trackerID and emits enter
    det_backing_1 = Detection("vehicle", 0.92, (210, 175, 280, 230), (0.210, 0.175, 0.490, 0.405), "car")
    det_backing_2 = Detection("vehicle", 0.92, (320, 150, 270, 220), (0.320, 0.150, 0.590, 0.370), "car")
    ev_wake_1 = tracker.update([det_backing_1], frame_a, wall_ms=200_000, stream_ms=200_000)
    ev_wake_2 = tracker.update([det_backing_2], frame_a, wall_ms=201_000, stream_ms=201_000)
    woke = ev_wake_1 + ev_wake_2
    assert any(e["edgeType"] == "enter" for e in woke)
    enter_ev = next(e for e in woke if e["edgeType"] == "enter")
    assert enter_ev["descriptors"][0]["trackerID"] != 1000

    # Startup baseline seeding suppresses an already-parked vehicle on restart
    fresh = SmartDetectTracker(device_id="AABBCCDDEEFF", snapshots=snaps, confirm_hits=1)
    fresh.seed_baseline([det_parked], wall_ms=1_000)
    assert fresh.active is False
    assert fresh.update([det_parked_jitter], frame_b, wall_ms=2_000, stream_ms=2_000) == []
    assert fresh.active is False


def test_inbox_motion_gate_blocks_static_ir_false_positives():
    """Uniform IR/exposure shift must not confirm static background boxes; real local motion passes."""
    from PIL import ImageDraw

    def _jpeg_with_box(bg: int, rect: tuple[int, int, int, int] | None = None, fg: int = 220) -> bytes:
        img = Image.new("RGB", (320, 180), (bg, bg, bg))
        if rect is not None:
            ImageDraw.Draw(img).rectangle(rect, fill=(fg, fg, fg))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    gate = MotionGate(threshold=2.0)
    base = _jpeg_with_box(50)
    ir_brighter = _jpeg_with_box(85)  # uniform +35 exposure/IR shift, nothing moved locally
    person_frame = _jpeg_with_box(85, rect=(220, 40, 290, 160), fg=230)

    assert gate.has_motion(base) is True
    assert gate.has_motion(ir_brighter) is True
    # Exposure-compensated box_has_motion rejects static background regions
    assert gate.box_has_motion((0.35, 0.08, 0.50, 0.28)) is False

    snaps = SnapshotRingBuffer(max_items=8)
    tracker = SmartDetectTracker(device_id="AABBCCDDEEFF", snapshots=snaps, confirm_hits=2)
    static_shed = Detection("vehicle", 0.59, (368, 83, 131, 195), (0.368, 0.083, 0.499, 0.278), "car")
    static_tree = Detection("person", 0.71, (749, 284, 56, 301), (0.749, 0.284, 0.805, 0.585))
    assert tracker.update(
        [static_shed, static_tree], ir_brighter, wall_ms=1000, stream_ms=1000, box_motion_fn=gate.box_has_motion
    ) == []
    assert tracker.active is False

    # Real person walks into right side of frame -> local motion inside person box passes, static shed still blocked
    assert gate.has_motion(person_frame) is True
    assert gate.box_has_motion((0.68, 0.20, 0.92, 0.90)) is True
    assert gate.box_has_motion((0.35, 0.08, 0.50, 0.28)) is False

    real_person = Detection("person", 0.88, (690, 220, 210, 670), (0.69, 0.22, 0.90, 0.89))
    ev = tracker.update(
        [static_shed, real_person], person_frame, wall_ms=2000, stream_ms=2000, box_motion_fn=gate.box_has_motion
    )
    assert [e["edgeType"] for e in ev] == ["enter"]
    assert [d["objectType"] for d in ev[0]["descriptors"]] == ["person"]

    # Once confirmed, pausing briefly motionless keeps the active track alive
    assert gate.has_motion(person_frame) is False
    assert gate.box_has_motion((0.69, 0.22, 0.90, 0.89)) is False
    ev_move = tracker.update(
        [real_person], person_frame, wall_ms=3000, stream_ms=3000, box_motion_fn=gate.box_has_motion
    )
    assert [e["edgeType"] for e in ev_move] == ["moving"]


def test_weak_person_needs_consecutive_evidence_before_enter():
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.71, (600, 600, 200, 350), (0.6, 0.6, 0.8, 0.95))

    # Motion in the same patch can coincide with intermittent weak person boxes.
    samples = [
        ([person], True),
        ([], True),
        ([person], True),
        ([person], True),
        ([person], False),
        ([person], True),
        ([person], True),
    ]
    for i, (detections, motion) in enumerate(samples):
        assert tracker.update(
            detections, frame, wall_ms=1000 + i * 500, stream_ms=i * 500,
            box_motion_fn=Mock(return_value=motion),
        ) == []

    # A sustained observation still confirms a person standing in place.
    events = tracker.update([person], frame, wall_ms=4500, stream_ms=3500, box_motion_fn=lambda _: True)
    assert [event["edgeType"] for event in events] == ["enter"]
    assert events[0]["descriptors"][0]["firstShownTimeMs"] == 3500


def test_weak_person_moving_between_samples_confirms_on_second_hit():
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    first = Detection("person", 0.65, (300, 300, 200, 500), (0.3, 0.3, 0.5, 0.8))
    moved = Detection("person", 0.67, (360, 300, 200, 500), (0.36, 0.3, 0.56, 0.8))
    assert tracker.update([first], frame, wall_ms=1000, stream_ms=0) == []
    events = tracker.update([moved], frame, wall_ms=1500, stream_ms=500)
    assert [event["edgeType"] for event in events] == ["enter"]


@pytest.mark.parametrize("object_type", ["vehicle", "animal"])
def test_tentative_non_person_track_requires_consecutive_hits(object_type):
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    det = Detection(object_type, 0.65, (300, 300, 200, 300), (0.3, 0.3, 0.5, 0.6))
    assert tracker.update([det], frame, wall_ms=1000, stream_ms=0) == []
    assert tracker.needs_inference
    assert tracker.update([], frame, wall_ms=1500, stream_ms=500) == []
    assert not tracker.needs_inference
    assert tracker.update([det], frame, wall_ms=2000, stream_ms=1000) == []
    events = tracker.update([det], frame, wall_ms=2500, stream_ms=1500)
    assert [event["edgeType"] for event in events] == ["enter"]
    descriptor = events[0]["descriptors"][0]
    assert descriptor["firstShownTimeMs"] == 2000

    # Once confirmed, the same gap preserves the ID.
    tracker.update([], frame, wall_ms=3000, stream_ms=2000)
    events = tracker.update([det], frame, wall_ms=3500, stream_ms=2500)
    assert [event["edgeType"] for event in events] == ["moving"]
    assert events[0]["descriptors"][0]["trackerID"] == descriptor["trackerID"]


@pytest.fixture
def exposure_scene() -> np.ndarray:
    y, x = np.indices((180, 320))
    scene = 35 + (17 * (x // 16) + 29 * (y // 12)) % 65
    scene[30:80, 30:95] = 112
    return scene


def _scene_jpeg(pixels: np.ndarray) -> bytes:
    return _encode_jpeg(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)))


def test_exposure_ramp_removes_gain_and_offset_but_preserves_an_arrival(exposure_scene):
    gate = MotionGate()
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    static = Detection("vehicle", 0.9, (100, 180, 190, 260), (0.10, 0.18, 0.29, 0.44))
    person = Detection("person", 0.88, (600, 300, 200, 550), (0.60, 0.30, 0.80, 0.85))
    gate.has_motion(_scene_jpeg(exposure_scene))
    for i, (gain, offset) in enumerate(((1.35, 3), (1.65, -5), (1.95, 5), (1.40, -5), (0.95, 8)), start=1):
        frame = _scene_jpeg(exposure_scene * gain + offset)
        assert gate.has_motion(frame)
        assert not gate.scene_transition
        assert not gate.box_has_motion(static.box_norm)
        assert not gate.box_has_foreground(static.box_norm)
        assert tracker.update(
            [static], frame, wall_ms=1000 + i * 500, stream_ms=i * 500,
            box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
        ) == []

    arriving = exposure_scene * 1.20 + 10
    arriving[54:153, 192:256] = 210
    frame = _scene_jpeg(arriving)
    assert gate.has_motion(frame)
    assert gate.box_has_motion(person.box_norm)
    assert gate.box_has_foreground(person.box_norm)
    events = tracker.update(
        [static, person], frame, wall_ms=4000, stream_ms=3000,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    )
    assert [event["edgeType"] for event in events] == ["enter"]
    assert [d["objectType"] for d in events[0]["descriptors"]] == ["person"]


def test_arrival_during_brief_blackout_still_confirms_on_recovery(exposure_scene):
    gate = MotionGate()
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    for _ in range(6):
        gate.has_motion(_scene_jpeg(exposure_scene))

    assert gate.has_motion(_scene_jpeg(exposure_scene * 0.05))
    assert gate.scene_transition

    # Person arrives during the brief blackout and stands still in the first clear frame.
    person_scene = exposure_scene.copy()
    person_scene[54:153, 192:256] = 220
    frame = _scene_jpeg(person_scene)
    person = Detection("person", 0.90, (600, 300, 200, 550), (0.60, 0.30, 0.80, 0.85))
    assert gate.has_motion(frame)
    assert not gate.scene_transition
    assert gate.box_has_motion(person.box_norm)
    assert gate.box_has_foreground(person.box_norm)
    events = tracker.update(
        [person], frame, wall_ms=2000, stream_ms=1000,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    )
    assert [event["edgeType"] for event in events] == ["enter"]


def test_sustained_dark_scene_exits_blackout_and_detects_small_arrival(exposure_scene):
    gate = MotionGate()
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    for _ in range(4):
        gate.has_motion(_scene_jpeg(exposure_scene))

    dark = np.full_like(exposure_scene, 5)
    dark_jpeg = _scene_jpeg(dark)
    # Initial darkness is suppressed as a blackout, then settles onto the dark background.
    for _ in range(5):
        gate.has_motion(dark_jpeg)
    assert not gate.scene_transition

    # A small luma-55 object (~3% of frame -> mean ~6.5, std ~8.5) must still trigger detection.
    entrant = dark.copy()
    entrant[60:114, 180:212] = 55
    frame = _scene_jpeg(entrant)
    person = Detection("person", 0.90, (562, 333, 100, 300), (180 / 320, 60 / 180, 212 / 320, 114 / 180))
    assert gate.has_motion(frame)
    assert not gate.scene_transition
    assert gate.box_has_motion(person.box_norm)
    assert gate.box_has_foreground(person.box_norm)
    events = tracker.update(
        [person], frame, wall_ms=5000, stream_ms=4000,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    )
    assert [event["edgeType"] for event in events] == ["enter"]


def test_saturating_exposure_ramp_after_additive_shift_stays_silent():
    y, x = np.indices((180, 320))
    scene = 28 + (17 * (x // 10) + 29 * (y // 10)) % 65
    scene[60:105, 80:120] = 195  # bright static highlight that saturates under gain
    gate = MotionGate()
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    highlight = Detection("vehicle", 0.90, (250, 333, 125, 250), (0.25, 60 / 180, 0.375, 105 / 180))

    for _ in range(7):
        gate.has_motion(_scene_jpeg(scene))

    shifted = _scene_jpeg(scene + 20)
    gate.has_motion(shifted)
    assert tracker.update(
        [highlight], shifted, wall_ms=1000, stream_ms=0,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    ) == []

    ramped = _scene_jpeg(np.clip((scene + 20) * 1.5, 0, 255))
    assert gate.has_motion(ramped)
    assert not gate.scene_transition
    assert not gate.box_has_foreground(highlight.box_norm)
    assert tracker.update(
        [highlight], ramped, wall_ms=1500, stream_ms=500,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    ) == []


@pytest.mark.parametrize("blackout", [False, True])
@pytest.mark.parametrize("to_night", [False, True])
def test_ir_mode_change_blocks_instant_confirmation_and_rebases_background(exposure_scene, blackout, to_night):
    day = np.stack((exposure_scene + 26, exposure_scene, exposure_scene - 22), axis=-1)
    ir = exposure_scene.copy()
    ir[:, :110] -= 26
    ir[:, 210:] += 34
    start, settled = (day, ir) if to_night else (ir, day)
    gate = MotionGate()
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    static = Detection("vehicle", 0.90, (100, 180, 190, 260), (0.10, 0.18, 0.29, 0.44))
    for _ in range(6):
        gate.has_motion(_scene_jpeg(start))
    transition = [_scene_jpeg(start * 0.05)] * 2 if blackout else []
    transition.append(_scene_jpeg(settled))
    for i, frame in enumerate(transition, start=1):
        assert gate.has_motion(frame)
        assert gate.scene_transition
        assert not gate.box_has_motion(static.box_norm)
        assert not gate.box_has_foreground(static.box_norm)
        assert tracker.update(
            [static], frame, wall_ms=1000 + i * 500, stream_ms=i * 500,
            box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
        ) == []

    entrant = settled.copy()
    entrant[54:153, 192:256] = 220
    frame = _scene_jpeg(entrant)
    assert gate.has_motion(frame)
    assert not gate.scene_transition
    assert not gate.box_has_foreground(static.box_norm)
    person = Detection("person", 0.88, (600, 300, 200, 550), (0.60, 0.30, 0.80, 0.85))
    events = tracker.update(
        [static, person], frame, wall_ms=3000, stream_ms=2000,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    )
    assert [event["edgeType"] for event in events] == ["enter"]
    assert [d["objectType"] for d in events[0]["descriptors"]] == ["person"]


@pytest.mark.parametrize("object_type", ["vehicle", "person"], ids=["headlights", "floodlight"])
def test_broad_light_change_with_foreground_still_confirms(exposure_scene, object_type):
    gate = MotionGate()
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    night = exposure_scene // 3
    for _ in range(6):
        gate.has_motion(_scene_jpeg(night))

    # The light reaches over half the frame, and the object adds its own local contrast.
    lit = night.copy()
    lit[:, 140:] += 55
    lit[54:153, 192:256] = 220 if object_type == "vehicle" else 30
    frame = _scene_jpeg(lit)
    det = Detection(object_type, 0.86, (600, 300, 200, 550), (0.60, 0.30, 0.80, 0.85))
    assert gate.has_motion(frame)
    assert not gate.scene_transition
    assert gate.box_has_motion(det.box_norm)
    assert gate.box_has_foreground(det.box_norm)
    events = tracker.update(
        [det], frame, wall_ms=1000, stream_ms=0,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    )
    assert [event["edgeType"] for event in events] == ["enter"]
    assert events[0]["descriptors"][0]["objectType"] == object_type


def test_local_light_over_texture_does_not_reclassify_a_parked_vehicle(exposure_scene):
    gate = MotionGate()
    tracker = SmartDetectTracker("camera", SnapshotRingBuffer())
    car = Detection("vehicle", 0.92, (500, 200, 400, 600), (0.5, 0.2, 0.9, 0.8))
    region = np.s_[36:144, 160:288]
    # The camera sees the parked car before the detector recognizes it.
    for _ in range(6):
        gate.has_motion(_scene_jpeg(exposure_scene))

    for ms, gain in [(1000, 1.4), (1500, 1.8)]:
        lit = exposure_scene.copy()
        lit[region] = lit[region] * gain + 10
        frame = _scene_jpeg(lit)
        gate.has_motion(frame)
        assert gate.box_has_motion(car.box_norm)
        assert not gate.box_has_foreground(car.box_norm)
        assert tracker.update(
            [car], frame, wall_ms=ms, stream_ms=ms,
            box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
        ) == []

    # An arrival at the same spot replaces the texture even under the same light.
    lit[region] = np.flipud(lit[region])
    frame = _scene_jpeg(lit)
    gate.has_motion(frame)
    assert gate.box_has_foreground(car.box_norm)
    (arrival,) = tracker.update(
        [car], frame, wall_ms=2000, stream_ms=2000,
        box_motion_fn=gate.box_has_motion, box_foreground_fn=gate.box_has_foreground,
    )
    assert arrival["edgeType"] == "enter"


def test_unchanged_bright_detail_cannot_hide_a_real_foreground_change():
    gate = MotionGate()
    scene = np.full((180, 320), 40)
    scene[40:140, 170:215] = 230
    for _ in range(6):
        gate.has_motion(_scene_jpeg(scene))
    # A dark object covers half the interior next to a static highlight.
    scene[40:140, 100:168] = 68
    gate.has_motion(_scene_jpeg(scene))
    assert gate.box_has_foreground((0.2, 0.2, 0.8, 0.8))


def test_motion_gate_box_has_foreground_rejects_streak_over_static_patch():
    from PIL import ImageDraw

    def _scene(
        *,
        bg: int = 35,
        streak_x: int | None = None,
        person_rect: tuple[int, int, int, int] | None = None,
        person_color: tuple[int, int, int] = (215, 215, 215),
        lit_right: bool = False,
    ) -> bytes:
        img = Image.new("RGB", (320, 180), (bg, bg, bg))
        draw = ImageDraw.Draw(img)
        if lit_right:
            draw.rectangle((140, 0, 319, 179), fill=(120, 120, 120))
        # Static object permanently present in the bottom-right corner
        draw.rectangle((276, 134, 316, 178), fill=(150, 150, 150))
        if streak_x is not None:
            # Diagonal IR spiderweb strand across the scene clipping the top-right edge of the static patch
            draw.line((streak_x - 180, 0, streak_x + 15, 165), fill=(245, 245, 245), width=5)
        if person_rect is not None:
            draw.rectangle(person_rect, fill=person_color)
        return _encode_jpeg(img)

    static_box = (0.86, 0.74, 0.99, 0.99)
    person_box = (0.20, 0.25, 0.40, 0.85)
    gate = MotionGate(threshold=1.8)
    base = _scene()
    for _ in range(6):
        gate.has_motion(base)

    # Oscillating bright streak crosses the static object -> motion fires, foreground stays False
    for streak_x in (304, 310, 304, 310):
        assert gate.has_motion(_scene(streak_x=streak_x)) is True
        assert gate.box_has_motion(static_box) is True
        assert gate.box_has_foreground(static_box) is False

    # Newly arrived person passes foreground even after pausing motionless
    with_person = _scene(person_rect=(64, 45, 128, 153))
    assert gate.has_motion(with_person) is True
    assert gate.box_has_foreground(person_box) is True
    assert gate.has_motion(with_person) is False
    assert gate.box_has_motion(person_box) is False
    assert gate.box_has_foreground(person_box) is True

    # Non-uniform lighting switch that settles fast-adapts the background model
    lit = _scene(lit_right=True)
    gate.has_motion(lit)
    for _ in range(8):
        gate.has_motion(lit)
    assert gate.box_has_foreground(static_box) is False

    # Close object covering >50% of the frame must not cancel its own foreground contrast,
    # while a uniform global exposure shift still reports False.
    close_gate = MotionGate(threshold=1.8)
    empty = _scene(bg=40)
    for _ in range(6):
        close_gate.has_motion(empty)
    uniform_shift = _scene(bg=75)
    close_gate.has_motion(uniform_shift)
    assert close_gate.box_has_foreground((0.0, 0.0, 1.0, 1.0)) is False
    assert close_gate.box_has_foreground((0.10, 0.10, 0.85, 0.90)) is False

    close_gate = MotionGate(threshold=1.8)
    for _ in range(6):
        close_gate.has_motion(empty)
    close_box = (0.05, 0.05, 0.90, 0.95)  # ~76% of the frame
    close_person_frame = _scene(bg=40, person_rect=(16, 9, 288, 171), person_color=(225, 120, 40))
    assert close_gate.has_motion(close_person_frame) is True
    assert not close_gate.scene_transition
    assert close_gate.box_has_motion(close_box) is True
    assert close_gate.box_has_foreground(close_box) is True
    assert close_gate.box_has_foreground((0.0, 0.0, 1.0, 1.0)) is True

    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    close_det = Detection("person", 0.90, (50, 50, 850, 900), close_box)
    ev = tracker.update(
        [close_det],
        close_person_frame,
        wall_ms=1000,
        stream_ms=0,
        box_motion_fn=close_gate.box_has_motion,
        box_foreground_fn=close_gate.box_has_foreground,
    )
    assert [e["edgeType"] for e in ev] == ["enter"]
    # Pausing motionless after confirmation keeps the track active
    close_gate.has_motion(close_person_frame)
    ev_pause = tracker.update(
        [close_det],
        close_person_frame,
        wall_ms=1500,
        stream_ms=500,
        box_motion_fn=close_gate.box_has_motion,
        box_foreground_fn=close_gate.box_has_foreground,
    )
    assert [e["edgeType"] for e in ev_pause] == ["moving"]


def test_static_background_patch_never_confirms_without_foreground_or_translation():
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    boxes = [
        (0.876, 0.783, 0.999, 0.995),
        (0.876, 0.752, 0.998, 0.995),  # slight top-edge jitter (IoU ~0.86, shift < 0.02)
        (0.875, 0.771, 0.998, 0.996),
    ]
    # Sustained consecutive hits, including a spike above instant_confirm_conf, stay unconfirmed
    for i in range(10):
        box = boxes[i % len(boxes)]
        conf = 0.88 if i == 4 else 0.62
        det = Detection("person", conf, (876, 760, 122, 235), box)
        events = tracker.update(
            [det],
            frame,
            wall_ms=1000 + i * 500,
            stream_ms=i * 500,
            box_motion_fn=lambda _: True,
            box_foreground_fn=lambda _: False,
        )
        assert events == []

    # Intermittent foreground glitches separated by background-matching frames must reset
    # the confirmation streak rather than accumulating into an enter event.
    for offset, fg in enumerate((True, False, False, True, True, False, True, True)):
        transient = Detection("person", 0.64, (876, 760, 122, 235), boxes[0])
        assert (
            tracker.update(
                [transient],
                frame,
                wall_ms=6000 + offset * 500,
                stream_ms=5000 + offset * 500,
                box_motion_fn=lambda _: True,
                box_foreground_fn=lambda _, ok=fg: ok,
            )
            == []
        )

    # Separate single-frame foreground glitches (even separated by motionless frames)
    # cannot confirm a stationary vehicle, and motionless unconfirmed tracks clear active state.
    veh_tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    veh = Detection("vehicle", 0.62, (100, 300, 300, 300), (0.1, 0.3, 0.4, 0.6), "car")
    for offset, (motion, fg) in enumerate(
        (
            (True, False),
            (True, True),
            (True, False),
            (True, True),
            (True, False),
            (False, False),
            (True, True),
        )
    ):
        assert (
            veh_tracker.update(
                [veh],
                frame,
                wall_ms=1000 + offset * 500,
                stream_ms=offset * 500,
                box_motion_fn=lambda _, m=motion: m,
                box_foreground_fn=lambda _, ok=fg: ok,
            )
            == []
        )
        if not motion:
            assert veh_tracker.active is False

    # Foreground-rejected unconfirmed tracks must never transition to stationary after
    # stationary_timeout_ms and bypass foreground checks on minor box-resize jitter.
    timeout_tracker = SmartDetectTracker(
        device_id="camera", snapshots=SnapshotRingBuffer(), stationary_timeout_ms=2_000
    )
    anchor_det = Detection("person", 0.70, (200, 200, 200, 200), (0.20, 0.20, 0.40, 0.40))
    # Resize to IoU ~0.70, center shift 0.03 (triggers wake_iou < 0.72, but below clear_move)
    jitter_det = Detection("person", 0.70, (200, 200, 200, 286), (0.20, 0.20, 0.40, 0.486))
    for i in range(6):
        assert (
            timeout_tracker.update(
                [anchor_det],
                frame,
                wall_ms=1000 + i * 500,
                stream_ms=i * 500,
                box_motion_fn=lambda _: True,
                box_foreground_fn=lambda _: False,
            )
            == []
        )
    for j in range(3):
        assert (
            timeout_tracker.update(
                [jitter_det],
                frame,
                wall_ms=4000 + j * 500,
                stream_ms=3000 + j * 500,
                box_motion_fn=lambda _: True,
                box_foreground_fn=lambda _: False,
            )
            == []
        )


@pytest.mark.parametrize("conf", [0.65, 0.85])
def test_low_contrast_moving_person_confirms_once_box_translates(conf):
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    # Both weak and high-confidence dark-on-dark detections wait for translation before
    # confirming, preserving their initial anchor across sub-threshold steps.
    steps = [
        Detection("person", conf, (100, 480, 200, 480), (0.10, 0.48, 0.30, 0.96)),
        Detection("person", conf, (130, 480, 200, 480), (0.13, 0.48, 0.33, 0.96)),
        Detection("person", conf, (160, 480, 200, 480), (0.16, 0.48, 0.36, 0.96)),
    ]
    assert (
        tracker.update(
            [steps[0]], frame, wall_ms=1000, stream_ms=0,
            box_motion_fn=lambda _: True, box_foreground_fn=lambda _: False,
        )
        == []
    )
    assert (
        tracker.update(
            [steps[1]], frame, wall_ms=1500, stream_ms=500,
            box_motion_fn=lambda _: True, box_foreground_fn=lambda _: False,
        )
        == []
    )
    events = tracker.update(
        [steps[2]], frame, wall_ms=2000, stream_ms=1000,
        box_motion_fn=lambda _: True, box_foreground_fn=lambda _: False,
    )
    assert [event["edgeType"] for event in events] == ["enter"]


def test_stationary_person_with_foreground_and_exempt_types_still_confirm():
    frame = _make_jpeg()
    # Weak stationary person WITH real foreground confirms on the 3rd consecutive hit
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    person = Detection("person", 0.68, (300, 300, 200, 500), (0.3, 0.3, 0.5, 0.8))
    for i in range(2):
        assert (
            tracker.update(
                [person], frame, wall_ms=1000 + i * 500, stream_ms=i * 500,
                box_motion_fn=lambda _: True, box_foreground_fn=lambda _: True,
            )
            == []
        )
    events = tracker.update(
        [person], frame, wall_ms=2000, stream_ms=1000,
        box_motion_fn=lambda _: True, box_foreground_fn=lambda _: True,
    )
    assert [event["edgeType"] for event in events] == ["enter"]

    # High-confidence person WITH real foreground still instant-confirms on hit 1
    instant_tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    strong = Detection("person", 0.85, (300, 300, 200, 500), (0.3, 0.3, 0.5, 0.8))
    instant_events = instant_tracker.update(
        [strong], frame, wall_ms=1000, stream_ms=0,
        box_motion_fn=lambda _: True, box_foreground_fn=lambda _: True,
    )
    assert [event["edgeType"] for event in instant_events] == ["enter"]

    # Packages and license-plate detections bypass foreground gating
    exempt_tracker = SmartDetectTracker(
        device_id="camera",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"package", "vehicle", "licensePlate"},
    )
    pkg = Detection("package", 0.60, (400, 700, 120, 120), (0.4, 0.7, 0.52, 0.82))
    plate = PlateDetection(
        text="ABC1234", confidence=0.9, det_score=0.9,
        box_norm=(0.2, 0.5, 0.3, 0.55), box_1000=(200, 500, 100, 50),
    )
    veh = Detection("vehicle", 0.62, (100, 300, 300, 300), (0.1, 0.3, 0.4, 0.6), "car", plate=plate)
    exempt_events = exempt_tracker.update(
        [pkg, veh], frame, wall_ms=1000, stream_ms=0,
        box_motion_fn=lambda _: False, box_foreground_fn=lambda _: False,
    )
    assert [event["edgeType"] for event in exempt_events] == ["enter"]
    assert {d["objectType"] for d in exempt_events[0]["descriptors"]} == {"package", "vehicle"}


async def test_aiport_send_msg_handles_closing_transport_and_terminate_process(tmp_path: Path):
    import sys

    from keystone.aiport_flv import terminate_process

    # _send_msg must swallow ClientConnectionResetError cleanly when transport closes mid-RPC
    class _ClosingWS:
        closed = False

        async def send_str(self, _data: str) -> None:
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._ws = _ClosingWS()  # type: ignore[assignment]
    assert await svc._send_msg("GetStreamList", {"list": []}) == 0

    # terminate_process must reap a subprocess cleanly without leaving zombies
    proc = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(30)")
    await terminate_process(proc, timeout=0.5)
    assert proc.returncode is not None


@pytest.mark.parametrize("wait_to_cancel", [1, 2], ids=["sigterm", "sigkill"])
async def test_terminate_process_cancels_pending_wait(wait_to_cancel):
    waiting = asyncio.Event()
    pending = asyncio.get_running_loop().create_future()
    proc = Mock(spec=asyncio.subprocess.Process, returncode=None)

    async def wait():
        if proc.wait.await_count == wait_to_cancel:
            waiting.set()
            return await pending
        if proc.wait.await_count == 1:
            await asyncio.get_running_loop().create_future()  # Let SIGTERM time out.
        proc.returncode = -9
        return proc.returncode

    proc.wait = AsyncMock(side_effect=wait)
    timeout = 1.0 if wait_to_cancel == 1 else 0.01
    caller = asyncio.create_task(aiport_flv.terminate_process(proc, timeout=timeout))

    try:
        await asyncio.wait_for(waiting.wait(), timeout=2)
        caller.cancel()
        await asyncio.wait_for(caller, timeout=1)
        assert pending.cancelled()
        assert proc.wait.await_count == 2
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
    finally:
        if not pending.done():
            pending.set_result(-9)


def test_rewrite_metadata_stream_name_handles_arbitrary_lengths():
    import struct

    from keystone.aiport_flv import (
        _STREAM_NAME_PLACEHOLDER,
        _amf0_string,
        _rewrite_metadata_stream_name,
        encode_amf0_object,
    )

    # Simulate ffmpeg's lowercase "streamname" key in onMetaData alongside other keys
    orig = _amf0_string("onMetaData") + encode_amf0_object(
        {"width": 1920.0, "streamname": _STREAM_NAME_PLACEHOLDER, "height": 1080.0}
    )
    for target in ("short", "kZMQtniKeq7jKYtq", "a_much_longer_stream_name_than_placeholder_12345"):
        rewritten = _rewrite_metadata_stream_name(orig, target)
        expected_entry = b"\x00\x0astreamName\x02" + struct.pack(">H", len(target)) + target.encode()
        assert expected_entry in rewritten
        assert b"streamname" not in rewritten
        assert b"width" in rewritten and b"height" in rewritten

    # Fallback when no streamName key exists in metadata
    bare = _amf0_string("onMetaData") + encode_amf0_object({"width": 1920.0})
    fallback = _rewrite_metadata_stream_name(bare, "NEW_STREAM")
    assert b"\x00\x0astreamName\x02\x00\x0aNEW_STREAM" in fallback


async def test_flv_relay_multichannel_fanout_and_isolation(tmp_path: Path, monkeypatch):
    """One ffmpeg RTSP reader fans out to video1 + mid-stream video2 without restarting."""
    import stat
    import sys

    from keystone.aiport_flv import (
        FlvStreamRelay,
        _amf0_string,
        build_flv_tag,
        encode_amf0_object,
    )

    # Tiny fake ffmpeg script emitting a valid FLV stream on stdout
    avc_seq = bytes.fromhex(
        "170000000001640028ffe100046764002801000468ee06e0"
    )
    aac_seq = bytes.fromhex("af001190")
    keyframe = b"\x17\x01\x00\x00\x00\x00\x00\x00\x04\x65\x88\x84\x21"
    pframe = b"\x27\x01\x00\x00\x00\x00\x00\x00\x04\x41\x9a\x22\x10"
    audio_pkt = b"\xaf\x01\xde\xad\xbe\xef"
    meta_body = _amf0_string("onMetaData") + encode_amf0_object(
        {"width": 1920.0, "streamname": "__KEYSTONE_STREAM__"}
    )

    fake_ffmpeg = tmp_path / "fake_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import sys, time",
                "assert sys.argv[sys.argv.index('-c:v') + 1] == 'copy'",
                "assert '-hwaccel' not in sys.argv and '-vaapi_device' not in sys.argv",
                f"meta = {build_flv_tag(0x12, meta_body, 0, extended=False)!r}",
                f"avc = {build_flv_tag(0x09, avc_seq, 0, extended=False)!r}",
                f"aac = {build_flv_tag(0x08, aac_seq, 0, extended=False)!r}",
                f"kf = {keyframe!r}",
                f"pf = {pframe!r}",
                f"au = {audio_pkt!r}",
                "def tag(t, payload, ts):",
                "    sz = len(payload)",
                "    hdr = bytes([t, (sz>>16)&255, (sz>>8)&255, sz&255, (ts>>16)&255, (ts>>8)&255, ts&255, (ts>>24)&255, 0, 0, 0])",
                "    return hdr + payload + (11 + sz).to_bytes(4, 'big')",
                "out = sys.stdout.buffer",
                "out.write(b'FLV\\x01\\x05\\x00\\x00\\x00\\x09\\x00\\x00\\x00\\x00')",
                "out.write(meta + avc + aac)",
                "out.flush()",
                "for i in range(400):",
                "    ts = i * 2048 // 48",
                # Keep one GOP so local decoders always join after the observed P-frame.
                "    out.write(tag(0x09, kf if i == 0 else pf, ts))",
                "    out.write(tag(0x08, au, ts + 10))",
                "    out.write(tag(0x08, au, (i * 2048 + 1024) // 48 + 10))",
                "    out.flush()",
                "    time.sleep(0.02)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)

    received: list[bytearray] = []
    closed_flags: list[asyncio.Event] = []
    data_received = asyncio.Condition()

    async def wait_for_data(predicate) -> None:
        async with asyncio.timeout(5), data_received:
            await data_received.wait_for(predicate)

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        buf = bytearray()
        done = asyncio.Event()
        received.append(buf)
        closed_flags.append(done)
        try:
            while True:
                chunk = await reader.read(8192)
                if not chunk:
                    break
                async with data_received:
                    buf.extend(chunk)
                    data_received.notify_all()
        finally:
            done.set()
            writer.close()

    server = await asyncio.start_server(handle_ingest, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    dest = f"tcp://127.0.0.1:{port}?retryInterval=1"

    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="025219A24DD8",
        rtsp_url="rtsp://127.0.0.1/mock",
        destination=dest,
        stream_name="HIGH_REC_001",
        channel="video1",
        include_audio=True,
        vaapi_transcode=aiport_flv.VaapiTranscode("/dev/dri/renderD128", False, 26),
    )
    try:
        relay.start()
        await wait_for_data(lambda: received and pframe in received[0])
        assert len(received) == 1
        assert bytes(received[0][:4]) == b"FLV\x01"
        assert received[0][4] & 0x02  # Protect extendedFormat bit
        assert b"HIGH_REC_001" in received[0]
        assert b"onClockSync" in received[0]
        assert avc_seq in received[0]
        assert aac_seq in received[0]
        assert keyframe in received[0]

        # Local decoders join the current GOP and receive only their selected track.
        video = relay.subscribe_local()
        audio = relay.subscribe_local(video=False, audio=True)
        bootstrap = await asyncio.wait_for(video.read(), 1)
        assert bootstrap[4] == 0x01
        tags = _standard_flv_tags(bootstrap)
        assert len(tags) >= 3 and {kind for kind, _, _ in tags} == {9}
        assert [payload for _, _, payload in tags[:2]] == [avc_seq, keyframe]
        assert tags[2][2] == pframe
        audio_bootstrap = await asyncio.wait_for(audio.read(), 1)
        assert audio_bootstrap[4] == 0x04
        assert _standard_flv_tags(audio_bootstrap) == [(8, 0, aac_seq)]
        live_audio = await asyncio.wait_for(audio.read(), 1)
        assert _standard_flv_tags(audio_bootstrap[:13] + live_audio)[0][::2] == (8, audio_pkt)
        audio.close()

        # Stop draining video while Protect is still recording.
        monkeypatch.setattr(aiport_flv, "_LOCAL_QUEUE_BYTES", 100)
        before_overflow = len(received[0])
        async with asyncio.timeout(2):
            while not video.closed:
                await asyncio.sleep(0.02)
        assert video.source_ended and await video.read() is None
        await wait_for_data(lambda: len(received[0]) > before_overflow)
        assert not closed_flags[0].is_set()
        assert relay.restarts == 0

        # Mid-stream: Protect opens video2 (live view) while video1 is recording!
        v1_bytes_before = len(received[0])
        assert relay.set_channel("video2", dest, "MED_LIVE_002_LONGER") is True
        # Identical set_channel is a no-op
        assert relay.set_channel("video2", dest, "MED_LIVE_002_LONGER") is False

        await wait_for_data(lambda: len(received) >= 2 and received[1].count(audio_pkt) >= 3)
        await wait_for_data(lambda: len(received[0]) > v1_bytes_before)

        assert len(received) == 2
        assert relay.restarts == 0  # ffmpeg was NEVER restarted!
        assert not closed_flags[0].is_set()  # video1 NEVER disconnected!
        # video2 received its own streamName, extended header, seq headers, clock sync & IDR GOP
        assert bytes(received[1][:4]) == b"FLV\x01"
        assert received[1][4] & 0x02
        assert b"MED_LIVE_002_LONGER" in received[1]
        assert b"HIGH_REC_001" not in received[1]
        assert b"onClockSync" in received[1]
        assert avc_seq in received[1]
        assert aac_seq in received[1]
        assert keyframe in received[1]
        # Closing video2 must NOT disrupt video1
        assert relay.remove_channel("video2") is True
        await asyncio.wait_for(closed_flags[1].wait(), timeout=2.0)
        assert not closed_flags[0].is_set()
        v1_after_remove = len(received[0])
        await wait_for_data(lambda: len(received[0]) > v1_after_remove)
        assert relay.restarts == 0

        await relay.stop()
        await asyncio.wait_for(closed_flags[0].wait(), timeout=2.0)
        for stream in received:
            trailers: list[tuple[int, int, int]] = []
            tags = _standard_flv_tags(bytes(stream), extended=True, trailers=trailers)
            assert {rate for rate, _, _ in trailers} == {1000, 48000, 90000}
            audio_times = [dts for (kind, _, _), (_, _, dts) in zip(tags, trailers, strict=True) if kind == 8]
            config_dts, *media_dts = audio_times
            assert len(media_dts) >= 3
            assert config_dts <= media_dts[0]
            assert all(b - a == 1024 for a, b in zip(media_dts, media_dts[1:], strict=False))
            if stream is received[1]:
                # Mid-GOP join matches media_dts[0]; keyframe-boundary join trails by one AAC frame.
                assert media_dts[0] - config_dts <= 1024
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize("with_local_subscriber", [False, True])
async def test_aiport_change_video_settings_keeps_multichannel_sinks_alive(
    tmp_path: Path, with_local_subscriber: bool,
):
    """Separate ChangeVideoSettings RPCs for video1/video2/video3 share one relay without thrashing."""
    from keystone.aiport import PairedCameraState

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_NEST", stream_url="rtsp://127.0.0.1/nest")
    svc._cameras["CAM_NEST"] = cam

    try:
        # 1. Protect opens video1 (High / recording)
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video1": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "stream_high"},
                        }
                    }
                },
            }
        )
        relay_obj = cam.relay
        assert relay_obj is not None
        assert cam.channels == {"video1": ("tcp://127.0.0.1:7550", "stream_high")}
        assert relay_obj.active_channels == ["video1"]

        # 2. Protect opens video2 (Medium / live grid) in a separate RPC -> must NOT replace relay or drop video1
        res2 = await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video2": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "stream_med"},
                        }
                    }
                },
            }
        )
        assert cam.relay is relay_obj
        assert set(relay_obj.active_channels) == {"video1", "video2"}
        assert res2["video"]["video1"]["avSerializer"]["parameters"]["streamName"] == "stream_high"
        assert res2["video"]["video2"]["avSerializer"]["parameters"]["streamName"] == "stream_med"

        # 3. Protect opens video3 (Low) -> all 3 channels live concurrently on the same relay
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video3": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "stream_low"},
                        }
                    }
                },
            }
        )
        assert cam.relay is relay_obj
        assert set(relay_obj.active_channels) == {"video1", "video2", "video3"}

        # 4. Protect closes video2 -> video1 and video3 remain untouched on the same relay
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video2": {
                        "avSerializer": {
                            "destinations": ["file:///dev/null"],
                            "parameters": {"streamName": "stream_med"},
                        }
                    }
                },
            }
        )
        assert cam.relay is relay_obj
        assert set(relay_obj.active_channels) == {"video1", "video3"}

        subscriber = relay_obj.subscribe_local() if with_local_subscriber else None
        relay_obj.bytes_sent = 512
        relay_obj.running = True
        # 5. Closing the last Protect channel only stops an unused relay.
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video1": {"avSerializer": {"destinations": ["file:///dev/null"]}},
                    "video3": {"avSerializer": {"destinations": ["file:///dev/null"]}},
                },
            }
        )
        assert cam.channels == {}
        assert cam.relay is (relay_obj if with_local_subscriber else None)
        assert relay_obj.bytes_sent == 0 and not relay_obj.running
        if subscriber is not None:
            assert not subscriber.closed
            camera_status = svc.status()["pairedCameras"][0]
            assert (camera_status["relayRunning"], camera_status["channels"], camera_status["bytesSent"]) == (
                False, {}, 0,
            )
    finally:
        await svc._stop_camera_pipelines(cam)


def _analyzer_camera(tmp_path, lpr=None, *, device_id="GATE", camera_motion_events="off"):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.enabled = True
    cfg.aiport.camera_motion_events = camera_motion_events
    cfg.lpr.enabled = cfg.lpr.native_protect = True
    cfg.acceleration.ffmpeg_hwaccel = "vaapi"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector(), lpr=lpr)
    cam = PairedCameraState(device_id=device_id, stream_url="rtsp://localhost/gate")
    cam.tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots)
    svc._cameras[cam.device_id] = cam
    return svc, cam


async def test_analyzer_status_warns_after_three_minutes_without_a_frame(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.stream_requested_at = 100.0
    now = 279.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now))
    assert not svc.status()["pairedCameras"][0]["analyzerStalled"]
    now += 1
    assert svc.status()["pairedCameras"][0]["analyzerStalled"]

    cam.frames_analyzed = 1
    cam.latest_frame_at = now
    assert not svc.status()["pairedCameras"][0]["analyzerStalled"]
    now += 180
    assert svc.status()["pairedCameras"][0]["analyzerStalled"]
    # An interrupted replacement can leave this flag set on an active pairing.
    cam.stopping_pipelines = True
    assert svc.status()["pairedCameras"][0]["analyzerStalled"]
    await svc._retire_camera(cam.device_id)
    assert svc.status()["pairedCameras"] == []


@pytest.mark.parametrize("enabled_in_protect", [True, False])
async def test_analyzer_filters_animals_before_baseline_and_tracking(tmp_path, monkeypatch, enabled_in_protect):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.animal_clip_verify = True
    if not enabled_in_protect:
        svc._handle_smart_detect_settings({"deviceID": cam.device_id, "objectTypes": ["person"]})
    person = Detection("person", .95, (100, 100, 250, 500), (.1, .1, .35, .6))
    animal = Detection("animal", .7, (500, 200, 100, 200), (.5, .2, .6, .4))
    monkeypatch.setattr(svc.detector, "detect", AsyncMock(return_value=[person, animal]))
    guard = AsyncMock(return_value=[person])
    monkeypatch.setattr(svc.animal_verifier, "filter", guard)
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(svc, "_maybe_scan_faces", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "_maybe_scan_packages", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "_lpr_ready_for", lambda _cam: False)
    monkeypatch.setattr(svc, "_emit_smart_event", AsyncMock())
    frames = iter([_make_jpeg("black"), _make_jpeg("white")])

    async def read(_size):
        frame = next(frames, None)
        if frame is None:
            svc._cameras.clear()
        return frame or b""

    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0,
                           wait=AsyncMock(return_value=0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    baseline = Mock(wraps=cam.tracker.seed_baseline)
    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "seed_baseline", baseline)
    monkeypatch.setattr(cam.tracker, "update", update)
    await svc._analyze_camera_loop(cam)
    if enabled_in_protect:
        assert [call.args[1] for call in guard.await_args_list] == [[person, animal], [person, animal]]
    else:
        guard.assert_not_awaited()
    assert baseline.call_args.args[0] == update.call_args.args[0] == ([person] if enabled_in_protect else [person, animal])


def test_motion_video_keeps_whole_keyframe_groups_and_rejects_clock_jumps(monkeypatch):
    from keystone import aiport_flv

    video = MotionVideoBuffer()
    wire = build_flv_tag(9, b"\x17\x01\x00\x00\x00sample", 0)
    monkeypatch.setattr(aiport_flv, "MAX_GOP_CACHE_BYTES", len(wire) * 4)
    for i in range(6):
        video.append(b"config", wire, i % 2 == 0, i * 40, 1000 + i * 40)
    assert video.keyframe(1000).mono_ms == 1080
    assert video.keyframe(1200).mono_ms == 1160
    epoch = video.epoch
    video.append(b"config", wire, False, 120_000, 1240)
    assert video.epoch is not epoch and video.keyframe(1240) is None


async def _motion_clip(ffmpeg, fps, box_start, box_end, *, duration=6, gop_seconds=2, parameter_id=None):
    encoder = await asyncio.create_subprocess_exec(
        ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"color=black:s=160x96:r={fps}:d={duration},"
        f"drawbox=x=24:y=16:w=60:h=64:c=red:t=fill:enable='between(t,{box_start},{box_end})'",
        "-c:v", "libx264", "-threads", "1", "-g", str(gop_seconds * fps), "-bf", "0",
        *(["-x264-params", f"sps-id={parameter_id}:repeat-headers=0"] if parameter_id is not None else []),
        "-f", "flv", "pipe:1",
        stdout=asyncio.subprocess.PIPE,
    )
    clip, _ = await encoder.communicate()
    assert encoder.returncode == 0
    config = b""
    pictures = []
    for kind, ts, body in _standard_flv_tags(clip):
        if kind == 9:
            if body[1] == 0:
                config = body
            elif body[1] == 1:
                pictures.append((config, ts, body))
    return pictures


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize("split", [False, True])
async def test_motion_replay_starts_with_inband_parameter_sets(split):
    original = await _motion_clip("ffmpeg", 10, 0, 1, duration=1, parameter_id=0)
    pictures = await _motion_clip("ffmpeg", 10, 0, 1, duration=3, gop_seconds=6, parameter_id=1)
    old_config, config = original[0][0], pictures[0][0]
    # x264's second recording uses SPS/PPS 1. Its slices cannot use the original avcC with ID 0.
    sps_end = 13 + int.from_bytes(config[11:13], "big")
    assert old_config != config and config[10] & 31 == 1 and config[sps_end] == 1
    pps_start = sps_end + 3
    pps_end = pps_start + int.from_bytes(config[sps_end + 1:pps_start], "big")
    sps, pps = config[13:sps_end], config[pps_start:pps_end]
    groups = [(sps,), (pps,)] if split else [(sps, pps)]
    video = MotionVideoBuffer()
    for i, group in enumerate(groups):
        body = bytes([0x27 if split else 0x17, 1, 0, 0, 0]) + _avcc_nalus(*group)
        video.append(old_config, build_flv_tag(9, body, i), not split, i, i)
    assert video.replay(0, detect_fps=1) is None
    for _, ts, body in pictures:
        video.append(old_config, build_flv_tag(9, body, ts + 100), body[0] == 0x17, ts + 100, ts + 100)
    replay = video.replay(0, detect_fps=1)
    assert replay.first.stream_ms == 100
    _, last_ts, last_body = pictures[-1]
    last = build_flv_tag(9, last_body, last_ts + 100, extended=False)
    chunks = []

    def write(chunk):
        chunks.append(bytes(chunk))
        if chunk == last:
            raise BrokenPipeError

    await asyncio.wait_for(replay.feed(SimpleNamespace(write=write, drain=AsyncMock(), close=Mock())), 2)
    args = aiport.build_analyzer_ffmpeg_args(ffmpeg_path="ffmpeg", stream_url="pipe:0", detect_fps=1, analyze_max_width=160)
    decoder = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    decoded, errors = await asyncio.wait_for(decoder.communicate(b"".join(chunks)), 5)
    assert decoder.returncode == 0, errors
    assert len(list(aiport.iter_jpeg_frames(bytearray(decoded)))) == 3
    assert replay.frame_timing(0, 3000)[0] == 500


@pytest.mark.parametrize("cut", ["source", "config", "clock"])
def test_motion_video_discards_startup_parameters_on_reset(cut):
    video = MotionVideoBuffer()
    prefix = build_flv_tag(9, b"\x17\x01\0\0\0" + _avcc_nalus(b"\x67", b"\x68"), 0)
    video.append(b"config A", prefix, True, 0, 0)
    assert video.keyframe(0) is None and video.stream_time(100) == 0
    epoch = video.epoch
    if cut == "source":
        video.reset(100)
    ts = 20_000 if cut == "clock" else 100
    picture = build_flv_tag(9, b"\x17\x01\0\0\0" + _avcc_nalus(b"\x65"), ts)
    video.append(b"config B" if cut == "config" else b"config A", picture, True, ts, 100)
    assert video.epoch is not epoch
    assert [p.wire for p in video._packets] == [picture]


def test_motion_video_bounds_startup_parameters_before_and_after_first_idr(monkeypatch):
    video = MotionVideoBuffer()
    prefix = build_flv_tag(9, b"\x17\x01\0\0\0" + _avcc_nalus(b"\x67", b"\x68"), 0)
    picture = build_flv_tag(9, b"\x17\x01\0\0\0" + _avcc_nalus(b"\x65"), 100)
    monkeypatch.setattr(aiport_flv, "MAX_GOP_CACHE_BYTES", len(prefix) * 2)
    for i in range(8):
        video.append(b"config", prefix, True, i, i)
        assert video._bytes == sum(len(p.wire) for p in video._packets) <= len(prefix) * 2
        assert video.keyframe(i) is None
    # The keyframe plus both pending tags no longer fit. The next complete GOP can start clean.
    video.append(b"config", picture, True, 100, 100)
    assert video._bytes == 0 and not video._packets and video.keyframe(100) is None
    video.append(b"config", picture, True, 200, 200)
    assert video._bytes == len(picture) and video.keyframe(200).mono_ms == 200


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize(("classification", "restart", "stop"), [
    (False, False, False), (True, False, False), (False, True, False), (True, False, True),
])
async def test_sleeping_camera_replays_a_short_alarm(tmp_path, monkeypatch, classification, restart, stop):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.detect_fps = 4
    svc.config.aiport.analyze_max_width = 80
    svc.config.aiport.snapshot_max_width = 160
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    # The red box appears for half a second and has already vanished when the alarm arrives.
    clip = await _motion_clip(svc.config.ffmpeg_path, 8, 1.25, 1.70)
    video = cam.motion_video = MotionVideoBuffer()
    waiting_for_packets = asyncio.Event()
    wait_for_packets = video._arrived.wait

    async def wait_for_more_video():
        waiting_for_packets.set()
        await wait_for_packets()

    monkeypatch.setattr(video._arrived, "wait", wait_for_more_video)
    cam.camera_motion_selected = cam.motion_uses_relay_clock = True
    cam.motion_listener = asyncio.create_task(asyncio.Event().wait())
    svc._motion_policies[cam.device_id] = BasicMotionPolicy((1,))
    cam.motion_subscription = "subscribed"
    loop = asyncio.get_running_loop()
    start = int(loop.time() * 1000) - 6000
    base_wall = int(aiport.time.time() * 1000) - (int(loop.time() * 1000) - start)
    def clock_fn():
        return (
            base_wall + int(loop.time() * 1000) - start, int(loop.time() * 1000) - start,
        )

    cam.relay = SimpleNamespace(running=True, restarts=0, current_clocks=clock_fn, current_video_clocks=clock_fn)
    frames = [(config, build_flv_tag(9, body, ts), body[0] == 0x17, ts, start + ts) for config, ts, body in clip]
    hits = []

    async def detect(jpeg, **_kwargs):
        with Image.open(BytesIO(jpeg)) as sample:
            red = sample.getpixel((20, 20))[0] > 170
        hits.append(red)
        return [Detection("person", .99, (150, 160, 525, 830), (.15, .16, .525, .83))] if red and classification else []

    monkeypatch.setattr(svc.detector, "detect", detect)
    sent = []

    async def publish(fn, payload):
        sent.append((fn, payload))
        return True

    monkeypatch.setattr(svc, "_send_msg", publish)
    launch = asyncio.create_subprocess_exec
    opened = []

    async def spawn(*args, **kwargs):
        assert cam.stream_url not in args  # the recorder is the only camera connection
        opened.append(args)
        return await launch(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cleaning = asyncio.Event()
    reaped = asyncio.Event()
    if stop:
        terminate = aiport.terminate_process

        async def reap(proc):
            await terminate(proc)
            cleaning.set()
            # The subprocess reaper can absorb cancellation while finishing its wait.
            with contextlib.suppress(asyncio.CancelledError):
                await reaped.wait()

        monkeypatch.setattr(aiport, "terminate_process", reap)
    previous = 10_000 if restart else 0
    cam.motion_edges.append((False, start + 1150 - previous))
    for config, wire, key, ts, mono in frames[:24]:
        video.append(config, wire, key, ts, mono - previous)
    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        await asyncio.sleep(.02)
        assert cam.tracker.camera_motion is False and not opened
        if restart:
            cam.motion_edges.append((True, start + 1250 - previous))
            video.motion_changed.set()
            for config, wire, key, ts, mono in frames[24:]:
                video.append(config, wire, key, ts, mono - previous)
            async with asyncio.timeout(6):
                while not hits:
                    await asyncio.sleep(.01)
            cam.relay.running = False
            video.reset(start - 25)
            cam.motion_edges.append((False, start))  # Fresh idle on the new recording.
            async with asyncio.timeout(6):
                while cam.tracker.camera_motion is not False or not cam.motion_resync.is_set():
                    await asyncio.sleep(.01)
            assert not sent
            opened.clear()
            hits.clear()
            cam.relay.running = True
            for packet in frames[:24]:
                video.append(*packet)
        waiting_for_packets.clear()
        cam.motion_edges.extend([(True, start + 1250), (False, start + 2000)])
        video.motion_changed.set()
        async with asyncio.timeout(6):
            # Advancing the recording can evict its first GOP before FFmpeg receives it.
            await waiting_for_packets.wait()
            for packet in frames[24:]:
                video.append(*packet)
            while not any(p.get("edgeType") in {"leave", "stop"} for _, p in sent):
                await asyncio.sleep(.02)
            if stop:
                await cleaning.wait()
                task.cancel()
                await asyncio.sleep(0)
                reaped.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.shield(task)
                return
            while cam.snapshot_frames is not None:
                await asyncio.sleep(.02)
        assert len(opened) == 1 and any(hits)
        edges = [p for fn, p in sent if fn == ("EventSmartDetect" if classification else "EventSmartMotion")]
        if classification:
            assert [p["edgeType"] for p in edges if p["edgeType"] in {"enter", "leave"}] == ["enter", "leave"]
            assert edges[-1]["smartDetectSnapshots"]
        else:
            assert [p["edgeType"] for p in edges] == ["start", "stop"]
            assert svc.snapshots.get(edges[-1]["motionSnapshot"])
        assert abs(edges[0]["clockWall"] - (base_wall + 1250)) <= 2
        assert abs(edges[-1]["clockWall"] - (base_wall + 2000)) <= 2
        count = cam.frames_analyzed
        await asyncio.sleep(.03)
        assert cam.frames_analyzed == count
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await svc._stop_motion_listener(cam)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize(("fps", "on_ms", "picture_ms", "off_ms", "pause_ms", "aud"), [
    pytest.param(1, 900, 1400, 1480, 0, False, id="continuous"),
    pytest.param(1, 900, 1000, 1280, 1800, False, id="pause"),
    pytest.param(1, 900, 1400, 1480, 0, True, id="continuous-aud"),
    pytest.param(1, 900, 1000, 1280, 1800, True, id="pause-aud"),
    pytest.param(4.1, 14800, 14900, 14980, 0, False, id="fractional-half-tick"),
])
async def test_replay_classifies_picture_before_delayed_clear(
    tmp_path, monkeypatch, fps, on_ms, picture_ms, off_ms, pause_ms, aud,
):
    svc, cam = _analyzer_camera(tmp_path, camera_motion_events="auto")
    svc.config.aiport.detect_fps = fps
    svc.config.aiport.analyze_max_width = 160
    svc.config.aiport.snapshot_max_width = 0
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    duration = off_ms // 1000 + 3
    clip = await _motion_clip(
        svc.config.ffmpeg_path, 10, (picture_ms - 50) / 1000, (picture_ms + 50) / 1000,
        duration=duration, gop_seconds=duration,
    )
    start = int(asyncio.get_running_loop().time() * 1000) - duration * 1000 - pause_ms
    video = cam.motion_video = MotionVideoBuffer()
    cam.camera_motion_selected = cam.motion_uses_relay_clock = True
    cam.motion_subscription = "subscribed"
    cam.relay = svc._create_camera_relay(cam)
    svc._motion_policies[cam.device_id] = BasicMotionPolicy((1,))
    for config, ts, body in clip:
        if ts >= 1100:
            ts += pause_ms
        video.append(config, build_flv_tag(9, body, ts), body[0] == 0x17, ts, start + ts)
        if aud and ts == picture_ms:
            delimiter = b"\x27\x01\0\0\0" + _avcc_nalus(b"\x09\xf0")
            video.append(config, build_flv_tag(9, delimiter, off_ms + 10), False, off_ms + 10, start + off_ms + 10)
    cam.motion_edges.append((False, start + 200))

    async def wake_on_alarm():
        assert cam.waiting_for_motion
        cam.motion_edges.extend([(True, start + on_ms), (False, start + off_ms)])

    monkeypatch.setattr(video.motion_changed, "wait", wake_on_alarm)
    seen = []

    async def detect(jpeg, **_kwargs):
        with Image.open(BytesIO(jpeg)) as image:
            if image.getpixel((40, 40))[0] > 170:
                seen.append(cam.motion_frame_clocks[1])
                return [Detection("person", .99, (150, 160, 525, 830), (.15, .16, .525, .83))]
        return []

    monkeypatch.setattr(svc.detector, "detect", detect)
    events = []

    async def send(fn, payload):
        events.append((fn, payload["edgeType"], payload["clockStream"]))
        if payload["edgeType"] in {"leave", "stop"}:
            svc._cameras.clear()
        return True

    monkeypatch.setattr(svc, "_send_msg", send)
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=6)
    assert seen == [picture_ms]
    assert events == [("EventSmartDetect", "enter", on_ms), ("EventSmartDetect", "leave", off_ms)]


async def test_camera_clock_retries_after_transient_rtsp_failure(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.camera_clock = "ALL"
    launch = asyncio.create_subprocess_exec
    used_probe = []

    async def fake_exec(*args, **kwargs):
        used_probe.append("-write_prft" in args)
        if len(used_probe) == 1:
            raise TimeoutError
        if len(used_probe) == 2:
            return await launch(
                sys.executable, "-c", "import sys; sys.exit('Connection refused')", **kwargs
            )
        if len(used_probe) == 3:
            return await launch(
                sys.executable, "-c", "import sys; sys.exit('Unrecognized option stats_mux_pre')", **kwargs
            )
        svc._cameras.clear()
        raise OSError("test finished")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=10)
    assert used_probe == [True, True, True, False]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize("restart_reader", [False, True], ids=["jpeg-restart", "source-restart"])
async def test_shared_camera_clock_keeps_absolute_pts_after_analyzer_rejoin(tmp_path, monkeypatch, restart_reader):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    svc.config.acceleration.enabled = False
    svc.config.aiport.camera_clock = "ALL"
    svc.config.aiport.detect_fps = 4
    svc.config.aiport.snapshot_max_width = 0
    cam.width, cam.height = 160, 96
    cam.relay = svc._create_camera_relay(cam)
    cam.motion_uses_relay_clock = True
    svc._motion_policies[cam.device_id] = BasicMotionPolicy((1,))
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    encoded = await _encode_test_flv(svc.config.ffmpeg_path, "160x96", 24)
    video_tags = [(ts, data) for kind, ts, data in _standard_flv_tags(encoded) if kind == 9 and data[1] != 2]
    launch = asyncio.create_subprocess_exec
    upstreams = []
    decoders = []
    decoder_pts = []
    lookup = None
    ready = asyncio.get_running_loop().create_future()
    camera_clock = aiport.CameraClock

    def capture_decoder_pts():
        clock = camera_clock()
        pts = Mock(wraps=clock.frame_times.put_nowait)
        monkeypatch.setattr(clock.frame_times, "put_nowait", pts)
        decoder_pts.append(pts)
        return clock

    async def listen(_endpoint, observe, *, on_status, **_kwargs):
        on_status("subscribed")
        ready.set_result(observe)
        await asyncio.Event().wait()

    async def synthetic_camera(*args, **kwargs):
        nonlocal lookup
        if "-rtsp_transport" in args:
            upstream = asyncio.StreamReader()
            upstreams.append(upstream)
            assert len(upstreams) <= (2 if restart_reader else 1)
            clock = cam.relay._camera_clock
            assert clock is not None and args[args.index("-write_prft") + 1] == "wallclock"
            lookup = Mock(wraps=clock._calibration_for_pts)
            monkeypatch.setattr(clock, "_calibration_for_pts", lookup)
            (probe_fd,) = kwargs["pass_fds"]
            for second in (17, 18, 19):
                os.write(probe_fd, struct.pack(
                    ">I4sIIQQ", 32, b"prft", 1 << 24, 1,
                    (2_208_988_800 + 3600 + second) << 32, second * 90_000,
                ))
            stderr = asyncio.StreamReader()
            stderr.feed_eof()
            return SimpleNamespace(stdout=upstream, stderr=stderr, returncode=0)
        assert "-copyts" in args and "-write_prft" not in args
        assert args[args.index("-i") + 1] == "pipe:0"
        proc = await launch(*args, **kwargs)
        decoders.append(proc)
        return proc

    def publish_clip(start_ms):
        upstreams[-1].feed_data(b"".join(
            aiport_flv.build_flv_tag(9, payload, start_ms + pts, extended=False)
            for pts, payload in video_tags
        ))

    async def until(predicate):
        async with asyncio.timeout(8):
            while not predicate():
                await asyncio.sleep(0.02)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", synthetic_camera)
    monkeypatch.setattr(aiport, "listen_motion", listen)
    monkeypatch.setattr(aiport, "CameraClock", capture_decoder_pts)
    cam.relay.start()
    svc._ensure_analyzer(cam)
    svc._start_motion_listener(cam)
    try:
        observe = await asyncio.wait_for(ready, 1)
        await until(lambda: lookup is not None and cam.relay._camera_clock.calibrated)
        upstreams[-1].feed_data(encoded[:13])
        await observe(True, None)
        publish_clip(20_000)
        await until(lambda: cam.frames_analyzed > 0 and cam.tracker.camera_motion is True)
        assert decoder_pts[0].call_args_list[0].args[0] == 20_000
        assert not cam.relay.running  # The shared reader has no Protect sink.
        if restart_reader:
            upstreams[-1].feed_eof()
            await until(lambda: len(upstreams) == 2 and cam.relay._camera_clock.calibrated)
            upstreams[-1].feed_data(encoded[:13])
        else:
            decoders[0].kill()
        await until(lambda: len(decoders) == 2)
        before_rejoin = len(lookup.call_args_list)
        publish_clip(23_000)
        await until(lambda: len(lookup.call_args_list) > before_rejoin and decoder_pts[1].call_count >= 2)
        # FFmpeg can skip early frames while probing. Its first output still belongs
        # to the cached 22-second GOP. The analyzer may skip some of that output.
        sampled = [call.args[0] for call in decoder_pts[1].call_args_list]
        first, second = sampled[:2]
        assert all(call.args[0] in sampled for call in lookup.call_args_list[before_rejoin:])
        if restart_reader:
            assert 23_000 <= first < 24_000
            assert cam.tracker.camera_motion is None
        else:
            assert 22_000 <= first < 23_000
            assert cam.tracker.camera_motion is True
        assert second - first == 250
        assert cam.relay.restarts == int(restart_reader)
        await observe(False, None)
        publish_clip(26_000)
        await until(lambda: cam.tracker.camera_motion is False)
        edges = [c.args[1]["edgeType"] for c in send.await_args_list if c.args[0] == "EventSmartMotion"]
        assert edges == ([] if restart_reader else ["start", "stop"])
    finally:
        await svc._stop_camera_pipelines(cam)


async def test_camera_clock_retries_local_startup_with_backoff(tmp_path, monkeypatch, caplog):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.camera_clock = cam.device_id
    launch = asyncio.create_subprocess_exec
    now = 100.0
    def clock_fn():
        return (int(now * 1000), int(now * 1000) - 90_000)

    cam.relay = SimpleNamespace(current_clocks=clock_fn, current_video_clocks=clock_fn)
    attempts = []
    corrected_epoch = object()
    timestamp = AsyncMock(return_value=(102_500, corrected_epoch))
    monkeypatch.setattr(aiport.CameraClock, "frame_timestamp", timestamp)
    monkeypatch.setattr(aiport.MotionGate, "has_motion", lambda *_: True)
    monkeypatch.setattr(cam.tracker, "update", Mock(return_value=[]))
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now))

    async def advance(delay):
        nonlocal now
        now += delay

    async def fake_exec(*args, **kwargs):
        attempts.append((now, "-write_prft" in args))
        match len(attempts):
            case 1 | 3:
                script = "import sys; sys.exit('Unrecognized option stats_mux_pre rtsp://example.test/private')"
            case 7:
                raise OSError("startup failed for rtsp://example.test/private")
            case 9:
                svc._cameras.clear()
                raise OSError("test finished")
            case _:
                script = "import os; os.write(1, bytes.fromhex('ffd8ffd9'))"
        return await launch(sys.executable, "-c", script, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", advance)
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=10)

    assert attempts == [
        (100, True), (100, False),
        (101, True), (101, False), (102, False),
        (103, True), (104, True), (104, False), (105, True),
    ]
    timestamp.assert_awaited_once_with(103_000, 103_000)
    fallback, still_fallback, recovered, fallback_again = [
        call.kwargs for call in cam.tracker.update.call_args_list
    ]
    assert (fallback["wall_ms"], fallback["stream_ms"]) == (101_000, 11_000)
    assert (still_fallback["wall_ms"], still_fallback["stream_ms"]) == (102_000, 12_000)
    assert (fallback_again["wall_ms"], fallback_again["stream_ms"]) == (104_000, 14_000)
    assert fallback["clock_epoch"] is still_fallback["clock_epoch"] is fallback_again["clock_epoch"]
    assert (recovered["wall_ms"], recovered["stream_ms"]) == (102_500, 12_500)
    assert recovered["clock_epoch"] is corrected_epoch
    assert "example.test/private" not in caplog.text


async def test_motion_decoder_deadline_survives_idle_notifications():
    schedule = aiport.MotionDecoderSchedule(100)
    changed = asyncio.Event()
    changed.set()
    assert await schedule.wait(changed, 120)
    changed.clear()
    assert await asyncio.wait_for(schedule.wait(changed, 159.999), timeout=1)
    assert not await schedule.wait(changed, 160)
    assert schedule.scan_while_idle(160, tracking=False, package_due=False)
    schedule.checked(161, tracking=True)
    schedule.checked(161.5, camera_active=True, tracking=True)
    assert schedule.scan_while_idle(162, tracking=True, package_due=False)
    assert schedule.scan_while_idle(162, tracking=False, package_due=True)
    assert not schedule.scan_while_idle(162, tracking=False, package_due=False)


@pytest.mark.parametrize("scenario", ["silent-alarm", "brief-alarm", "courier-leaves"])
async def test_parked_analyzer_keeps_smart_detection_and_package_followups(tmp_path, monkeypatch, scenario):
    svc, cam = _analyzer_camera(tmp_path, camera_motion_events="auto")
    package = scenario == "courier-leaves"
    cam.motion_subscription = "subscribed"
    cam.camera_motion_selected = True
    cam.motion_video = MotionVideoBuffer()
    svc._started_at = 90
    now = 100
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    svc._handle_smart_detect_settings({"deviceID": cam.device_id, "objectTypes": ["person", "package"] if package else ["person"]})
    cam.motion_edges.append((package, now * 1000))
    person = Detection("person", .99, (100, 200, 200, 600), (.1, .2, .3, .8))
    box = Detection("package", .95, (400, 600, 200, 200), (.4, .6, .6, .8))
    object_scans, package_scans, parked = [], [], []

    async def objects(_frame, **_kwargs):
        object_scans.append(now)
        return [person] if now == 100 or 160 <= now <= 167 else []

    async def packages(_frame, **_kwargs):
        package_scans.append(now)
        return [box] if now == 109 else []

    async def wait_for_alarm():
        nonlocal now
        parked.append(now)
        if not package and now == 100:
            now = 160  # Advance to the safety deadline without sending an ON.
        else:
            svc._cameras.clear()

    monkeypatch.setattr(cam.motion_video.motion_changed, "wait", wait_for_alarm)
    monkeypatch.setattr(svc.detector, "detect", objects)
    monkeypatch.setattr(svc.package_detector, "detect", packages)
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    samples = iter(range(100, 120) if package else range(160, 180))
    jpeg = _make_jpeg()

    async def read(_size):
        nonlocal now
        now = next(samples, 0)
        if not now:
            svc._cameras.clear()
            return b""
        if package and now == 101:
            cam.motion_edges.append((False, 101_000))
        if scenario == "brief-alarm" and now in (162, 164):
            cam.motion_edges.append((now == 162, now * 1000))
        return jpeg

    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
    launch = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(aiport, "_discard_jpegs", AsyncMock())  # The fake decoder has no pipe to drain.
    await asyncio.wait_for(svc._analyze_camera_loop(cam), 3)
    launch.assert_awaited_once()
    leaves = [p for fn, p in (c.args for c in send.await_args_list) if fn == "EventSmartDetect" and p["edgeType"] == "leave"]
    assert all(p["smartDetectSnapshots"] for p in leaves)
    if package:
        assert package_scans == [100, 104, 109]
        assert [p["descriptors"][0]["objectType"] for p in leaves] == ["person", "package"]
        assert len(parked) == 1 and parked[0] > 109
    else:
        assert object_scans[:8] == list(range(160, 168))
        assert len(leaves) == 1 and leaves[0]["descriptors"][0]["objectType"] == "person"
        assert parked[0] == 100 and len(parked) == 2
        assert all(call.args[0] != "EventSmartMotion" for call in send.await_args_list)


@pytest.mark.parametrize(("selected", "with_linger"), [(False, False), (True, False), (True, True)])
async def test_idle_notifications_preserve_detection_and_motion_delivery(tmp_path, monkeypatch, selected, with_linger):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    cam.camera_motion_selected = selected
    times = []
    now = 100
    svc._started_at = now

    async def detect(frame, **_kwargs):
        times.append(now)
        return []

    monkeypatch.setattr(svc.detector, "detect", detect)
    gate = aiport.MotionGate()
    pixel_checks = []
    compare = gate.has_motion

    def frame_motion(image):
        pixel_checks.append(now)
        return compare(image)

    monkeypatch.setattr(gate, "has_motion", frame_motion)
    monkeypatch.setattr(aiport, "MotionGate", lambda **_kwargs: gate)
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    samples = iter([
        (100, "black", False),       # initial idle, including baseline
        (101, "white", False),       # ignore pixel motion while known idle
        (161, "white", False),       # periodic safety check during idle
        (162, "white", True),        # camera alarm, even without a frame difference
        (163, "white", True),
        (164, "black", False),       # close at the sensor's timestamp
        # No new notifications arrive while waiting for the wire stop. Frames still advance.
        *((i, "black", "no edge") for i in (165, 166, 167) if with_linger),
        (168 if with_linger else 165, "white", None),  # lost subscription; await resynchronization
    ])
    svc.config.aiport.onvif_motion_sources[cam.device_id] = OnvifMotionSource("http://192.0.2.1/events")
    settings = {
        "deviceID": cam.device_id, "enable": True,
        "zones": {"7": {"coord": [0, 0, 0, 1000, 1000, 1000, 1000, 0]}},
    }
    if with_linger:
        settings.update(lingerEventStartMSec=1000, lingerEventStopMSec=3000)
    await svc._dispatch_rpc("ChangeSmartMotionSettings", settings)
    sent_at = []

    async def send_message(function, payload):
        sent_at.append(now * 1000)
        return 1

    send = AsyncMock(side_effect=send_message)
    monkeypatch.setattr(svc, "_send_msg", send)

    callback = asyncio.get_running_loop().create_future()

    async def listen(_endpoint, observed, *, on_status, **_kwargs):
        on_status("subscribed")
        callback.set_result(observed)
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    svc._start_motion_listener(cam)
    observed = await callback

    async def read_frame(_size):
        nonlocal now
        sample = next(samples, None)
        if sample is None:
            svc._cameras.clear()
            return b""
        now, color, state = sample
        if state != "no edge":
            await observed(state, None)
        return _make_jpeg(color)

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=read_frame), stderr=None,
        returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    try:
        await svc._analyze_camera_loop(cam)
    finally:
        await svc._stop_motion_listener(cam)
    assert cam.camera_motion_selected and cam.tracker.camera_motion is None
    assert times == ([161, 162, 163] if selected else [100, 101, 161, 162, 163])
    # On property loss the frame gate compares its last idle reference with the current JPEG.
    lost_at = 168 if with_linger else 165
    assert pixel_checks == ([161, 161, 162, 163] if selected else [100, 101, 161, 162, 163]) + [lost_at, lost_at]
    assert cam.detector_frames == len(times)
    assert cam.frames_analyzed == (10 if with_linger else 7)
    assert sent_at == ([167000, 167000] if with_linger else [164000, 164000])
    messages = [call.args for call in send.await_args_list]
    assert [(fn, p["edgeType"], p["clockWall"], p["levels"]) for fn, p in messages] == [
        ("EventSmartMotion", "start", 163000 if with_linger else 162000, {"7": 1}),
        ("EventSmartMotion", "stop", 167000 if with_linger else 164000, {"7": 1}),
    ]
    assert cam.basic_motion_events == 1


@pytest.mark.parametrize(
    ("camera_clock_enabled", "clock_step_ms"), [(False, 0), (True, 0), (False, -32_000), (True, 32_000)]
)
async def test_onvif_clear_waits_for_the_stamped_frame(tmp_path, monkeypatch, camera_clock_enabled, clock_step_ms):
    """An OFF that arrived before a buffered JPEG is decoded must not close that JPEG's episode."""
    import struct

    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    svc._started_at = 90
    svc._clock_offset_ms = 250
    svc.config.aiport.onvif_motion_sources[cam.device_id] = OnvifMotionSource("http://192.0.2.1/events")
    svc._motion_policies[cam.device_id] = BasicMotionPolicy((7,))
    notify = asyncio.get_running_loop().create_future()

    async def listen(_url, state, *, on_status, **_options):
        on_status("subscribed")
        notify.set_result(state)
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    svc._start_motion_listener(cam)
    on_state = await asyncio.wait_for(notify, 1)
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: 1000 + now))
    clock = aiport.CameraClock()
    if camera_clock_enabled:
        svc.config.aiport.camera_clock = "ALL"
        # A real calibrated CameraClock maps PTS 0, 1, 2 ... to monotonic 100, 101, 102 ... seconds.
        for pts in range(3):
            prft = struct.pack(">IIQQ", 1 << 24, 1, (2_208_988_800 + 100 + pts) << 32, pts * 90_000)
            clock.observe(prft, (100 + pts) * 1000)
        monkeypatch.setattr(aiport, "CameraClock", lambda: clock)
    image = Image.new("RGB", (320, 180), "black")
    image.paste("white", (32, 36, 96, 144))
    buf = BytesIO()
    image.save(buf, "JPEG")
    foreground = buf.getvalue()
    idx = -1
    capture_states = []
    first_synced_frame = 12 if camera_clock_enabled and clock_step_ms else 4

    async def read(_size):
        nonlocal idx, now
        idx += 1
        if idx > first_synced_frame:
            svc._cameras.clear()
            return b""
        now = 100 + idx + (8 if camera_clock_enabled else 0)
        if idx == 2:
            svc._clock_offset_ms += clock_step_ms
        if camera_clock_enabled:
            clock.frame_times.put_nowait(idx * 1000)
        if idx == 1:
            await on_state(True, 1_100_500)
            if camera_clock_enabled:
                await on_state(False, 1_103_500)  # Arrived together, but frame time is still 1_101_000.
        if idx == 3 and clock_step_ms:
            await on_state(True, 1_101_000)  # Delivered after the switch, but observed in the old epoch.
        if idx == 4 and clock_step_ms:
            await on_state(True, None)  # fresh property after resynchronizing on the new clock
        if idx == 4 and not camera_clock_enabled and not clock_step_ms:
            await on_state(False, 1_103_500)
        if not idx or (clock_step_ms and 1 < idx < first_synced_frame):
            return _make_jpeg((0, 0, 0))
        return foreground

    async def detect(_frame, **_kwargs):
        nonlocal now
        capture_states.append((idx, cam.tracker.camera_motion))
        now += .4  # Classification must not advance this frame's reported timestamp.
        if idx == 1 or (idx == first_synced_frame and clock_step_ms):
            return [Detection("person", .95, (100, 200, 200, 600), (.1, .2, .3, .8))]
        return []

    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "update", update)
    try:
        await svc._analyze_camera_loop(cam)
    finally:
        await svc._stop_motion_listener(cam)

    events = [call.args[1] for call in send.await_args_list if call.args[0] == "EventSmartDetect"]
    assert not cam.basic_motion_events
    assert (events[0]["edgeType"], events[0]["clockWall"], events[0]["clockStream"]) == ("enter", 1_100_750, 10_500)
    if clock_step_ms:
        assert capture_states[:2] == [(0, None), (1, True)]
        assert capture_states[2:-1] and all(level is None for _, level in capture_states[2:-1])
        assert capture_states[-1] == (first_synced_frame, True)
        assert [evt["edgeType"] for evt in events[:3]] == ["enter", "leave", "enter"]
        assert (events[1]["clockWall"], events[1]["clockStream"]) == (1_101_250, 11_000)
        assert events[1]["smartDetectSnapshots"][0]["clockBestWall"] == 1_101_250
        assert events[2]["clockWall"] == 1_100_250 + first_synced_frame * 1000 + clock_step_ms
        assert events[2]["descriptors"][0]["firstShownTimeMs"] == events[2]["clockWall"]
        if not camera_clock_enabled:  # short enough for the native leave grace
            assert events[2]["descriptors"][0]["trackerID"] == events[0]["descriptors"][0]["trackerID"]
        first, second = update.call_args_list[:2]
        assert second.kwargs["clock_epoch"] is not first.kwargs["clock_epoch"]
        assert second.kwargs["frame_timeline_ms"] == 2000
        return

    assert capture_states == [(0, None), (1, True), (2, True), (3, True)]
    assert [c.kwargs["frame_timeline_ms"] for c in update.call_args_list] == [1000, 2000, 3000]
    assert all(c.kwargs["clock_epoch"] is update.call_args_list[0].kwargs["clock_epoch"] for c in update.call_args_list)
    assert [c.kwargs["wall_ms"] for c in update.call_args_list] == [1_101_250, 1_102_250, 1_103_250]
    assert [c.args[0] for c in send.await_args_list] == ["EventSmartDetect", "EventSmartDetect"]
    _, leave = events
    assert (leave["edgeType"], leave["clockWall"], leave["clockStream"]) == ("leave", 1_103_750, 13_500)
    assert leave["smartDetectSnapshots"][0]["clockBestWall"] == 1_101_250


async def test_old_motion_listener_cannot_restore_source_after_factory_reset(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    callback = asyncio.get_running_loop().create_future()

    async def listen(_endpoint, observed, **_kwargs):
        callback.set_result(observed)
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    svc._start_motion_listener(cam)
    observed = await callback
    async with svc._cameras_lock:
        reset = asyncio.create_task(svc._factory_reset())
        await asyncio.sleep(0)
        assert not reset.done()
        await observed(True, None)
        assert not cam.camera_motion_selected
    assert await reset == (True, True)
    assert not svc.store.state.get("motion_alarm_cameras")


@pytest.mark.parametrize("reason", ["retrying", "credential-unavailable", "reconnected", "deleted"])
async def test_saved_camera_uses_frame_detection_until_subscription_recovers(tmp_path, monkeypatch, reason):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    svc.store.set_motion_source(cam.device_id, True)
    cam.camera_motion_selected = True
    cam.motion_video = MotionVideoBuffer()
    svc.config.aiport.onvif_motion_sources[cam.device_id] = OnvifMotionSource("https://192.0.2.10/events", "viewer", "TEST_MOTION_PW")
    subscribed = asyncio.get_running_loop().create_future()
    now = 100
    svc._started_at = 90
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))

    async def listen(_endpoint, observed, *, on_status, **_kwargs):
        on_status("subscribed")
        subscribed.set_result((on_status, observed))
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    if reason != "credential-unavailable":
        monkeypatch.setenv("TEST_MOTION_PW", "fixture")
        svc._start_motion_listener(cam)
        notify, observe = await asyncio.wait_for(subscribed, 1)
        await observe(False, None)
    else:
        monkeypatch.delenv("TEST_MOTION_PW", raising=False)
        svc._start_motion_listener(cam)

    # Two frames one second apart: a person enters while the saved alarm is unavailable.
    person = Detection("person", .99, (100, 200, 200, 600), (.1, .2, .3, .8))
    detect = AsyncMock(side_effect=[[], [person]])
    publish = AsyncMock()
    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(svc, "_emit_smart_event", publish)
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    frames = iter(_person_entry_frames())
    sampled = asyncio.Event()

    async def read(_size):
        nonlocal now
        frame = next(frames, b"")
        if not frame:
            sampled.set()
            await asyncio.Event().wait()
        now += 1
        return frame

    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    parked = asyncio.Event()
    wait_for_change = cam.motion_video.motion_changed.wait

    async def wait():
        parked.set()
        await wait_for_change()

    monkeypatch.setattr(cam.motion_video.motion_changed, "wait", wait)
    cam.analyzer_task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        if reason != "credential-unavailable":
            await asyncio.wait_for(parked.wait(), 1)
            assert cam.tracker.camera_motion is False and cam.waiting_for_motion
            if reason != "deleted":
                notify("retrying")
            if reason == "reconnected":
                notify("connecting")
                notify("subscribed")  # No property has arrived on the new subscription.
            else:
                await observe(None, None)
        await asyncio.wait_for(sampled.wait(), 2)
        assert publish.await_count == 1 and publish.await_args.args[1]["edgeType"] == "enter"
        assert detect.await_count == 2 and not cam.waiting_for_motion
        assert cam.motion_subscription == ("subscribed" if reason in ("reconnected", "deleted") else reason)
        assert svc.status()["pairedCameras"][0]["motionSource"] == "frames"
        if reason == "credential-unavailable":
            monkeypatch.setenv("TEST_MOTION_PW", "fixture")
            svc._start_motion_listener(cam)
            notify, observe = await asyncio.wait_for(subscribed, 1)
        elif reason == "retrying":
            notify("subscribed")
        await observe(False, None)
        await svc._apply_motion_edges(cam, wall_ms=now * 1000, stream_ms=(now - 90) * 1000,
                                      frame_mono_ms=now * 1000, read_mono_ms=now * 1000,
                                      clock_epoch=cam.motion_frame_clocks[2] if cam.motion_frame_clocks else cam)
        assert svc.status()["pairedCameras"][0]["motionSource"] == "camera"
    finally:
        await svc._stop_camera_pipelines(cam)


async def _published_person_events(svc, cam, monkeypatch, next_sighting):
    empty, occupied = _person_entry_frames()
    person = Detection("person", .99, (100, 200, 200, 600), (.1, .2, .3, .8))
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    monkeypatch.setattr(svc.detector, "detect", AsyncMock(side_effect=lambda frame, **_kwargs: [person] if frame == occupied else []))
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))

    async def read(_size):
        visible = await next_sighting()
        if visible is None:
            svc._cameras.clear()
            return b""
        return occupied if visible else empty

    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    await asyncio.wait_for(svc._analyze_camera_loop(cam), 2)
    assert all(c.args[0] == "EventSmartDetect" for c in send.await_args_list)
    return [c.args[1] for c in send.await_args_list if c.args[1]["edgeType"] != "moving"]


@pytest.mark.parametrize("source", ["off", "subscribed-without-level", "idle-mid-visit"])
async def test_analyzer_preserves_frame_started_visit_across_split(tmp_path, monkeypatch, source):
    svc, cam = _analyzer_camera(tmp_path, camera_motion_events="off" if source == "off" else "auto")
    cam.tracker = SmartDetectTracker(cam.device_id, svc.snapshots, max_event_ms=10_000, stationary_timeout_ms=0)
    if source != "off":
        cam.motion_subscription = "subscribed"
        cam.camera_motion_selected = True
    now = 98
    svc._started_at = 90
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))

    async def next_sighting():
        nonlocal now
        now += 1
        if now > 118:
            return None
        if now == 105 and source == "idle-mid-visit":
            cam.motion_edges.append((False, now * 1000))
        return 100 <= now < 110 or now in (113, 114)

    edges = await _published_person_events(svc, cam, monkeypatch, next_sighting)
    assert [(e["edgeType"], e["clockWall"]) for e in edges] == [
        ("enter", 100_000), ("leave", 110_000), ("enter", 110_000), ("leave", 118_000),
    ]
    desc, = edges[-1]["descriptors"]
    snap, = edges[-1]["smartDetectSnapshots"]
    assert (desc["firstShownTimeMs"], desc["duration"], snap["clockBestWall"]) == (110_000, 8000, 113_000)


@pytest.mark.parametrize("boundary_frame_ms,second_sighting_ms", [
    (160_000, None), (160_001, None), (160_000, 160_000), (160_000, 160_500),
], ids=["miss-at-deadline", "miss-after-deadline", "seen-at-deadline", "seen-after-deadline"])
async def test_active_alarm_split_publishes_only_a_new_sighting(
    tmp_path, monkeypatch, boundary_frame_ms, second_sighting_ms,
):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    cam.tracker = SmartDetectTracker(cam.device_id, svc.snapshots, stationary_timeout_ms=0)
    now_ms = 99_000
    svc._started_at = 90
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: now_ms / 1000, monotonic=lambda: now_ms / 1000))
    listener = asyncio.get_running_loop().create_future()

    async def listen(_endpoint, observe, *, on_status, **_kwargs):
        on_status("subscribed")
        listener.set_result(observe)
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    svc._start_motion_listener(cam)
    observe = await asyncio.wait_for(listener, 1)
    samples = iter([*range(99_000, 160_000, 1000), boundary_frame_ms, 160_500, 161_000])

    async def next_sighting():
        nonlocal now_ms
        sample = next(samples, None)
        if sample is None:
            return None
        now_ms = sample
        if sample == 100_000 or sample == 161_000:
            await observe(sample == 100_000, None)
        return 100_000 <= sample < 160_000 or sample == second_sighting_ms

    try:
        edges = await _published_person_events(svc, cam, monkeypatch, next_sighting)
    finally:
        await svc._stop_motion_listener(cam)
    trace = [
        (e["edgeType"], e["clockWall"], [s["clockBestWall"] for s in e["smartDetectSnapshots"] or []])
        for e in edges
    ]
    expected = [("enter", 100_000, []), ("leave", 160_000, [100_000])]
    if second_sighting_ms is not None:
        expected.extend([("enter", second_sighting_ms, []), ("leave", 161_000, [second_sighting_ms])])
    assert trace == expected


@pytest.mark.parametrize("reset", [False, True])
async def test_old_stamped_off_cannot_close_a_current_camera_alarm(ordinary_camera, monkeypatch, reset):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", dict(settings, lingerEventStartMSec=0, lingerEventStopMSec=0))
    callback = asyncio.get_running_loop().create_future()

    async def listen(_url, observe, *, on_status, **_kwargs):
        on_status("subscribed")
        callback.set_result(observe)
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    svc._start_motion_listener(cam)
    try:
        observe = await asyncio.wait_for(callback, 1)
        await frame(100_000)
        if reset:
            await svc._interrupt_motion_timeline(cam, 100_000)
            await frame(100_100)
        await observe(True, None)
        await frame(101_000)
        await observe(False, 31_000)
        await frame(102_000)
        assert cam.tracker.camera_motion is True and not send.await_count
        await observe(False, None)
        await frame(103_000)
        assert [c.args[1]["edgeType"] for c in send.await_args_list] == ["start", "stop"]
    finally:
        await svc._stop_motion_listener(cam)


async def test_unpair_stops_pipelines_when_saving_motion_source_fails(tmp_path, monkeypatch, caplog):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    svc.store.set_motion_source(cam.device_id, True)
    other_camera = "00005E005302"
    svc.store.set_motion_source(other_camera, True)
    monkeypatch.setattr(svc.store, "_save_state", Mock(side_effect=OSError("read-only state")))
    cam.motion_listener = listener = asyncio.create_task(asyncio.Event().wait())
    cam.analyzer_task = analyzer = asyncio.create_task(asyncio.Event().wait())
    cam.relay = SimpleNamespace(stop=AsyncMock())
    stop_relay = cam.relay.stop
    reply = await svc._dispatch_rpc("OnvifStreamControl", {"deviceID": cam.device_id, "streaming": False})
    assert reply == {"status": "stopped", "usedPoints": 0} and cam.device_id not in svc._cameras
    assert analyzer.cancelled() and listener.cancelled()
    stop_relay.assert_awaited_once()
    assert f"saved motion source for {cam.device_id}" in caplog.text

    idle = asyncio.Event()

    async def listen(_url, observe, *, on_status, **_kwargs):
        on_status("subscribed")
        await observe(False, None)
        idle.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    monkeypatch.setattr(aiport.FlvStreamRelay, "start", lambda self: None)
    monkeypatch.setattr(svc, "_analyze_camera_loop", lambda _: asyncio.Event().wait())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    await svc._dispatch_rpc("OnvifStreamControl", {"deviceID": cam.device_id, "streamUrl": cam.stream_url, "streaming": True})
    try:
        await asyncio.wait_for(idle.wait(), 1)
        paired = svc._cameras[cam.device_id]
        assert not paired.camera_motion_selected and not paired.waiting_for_motion
        assert svc.store.state["motion_alarm_cameras"] == [other_camera]
    finally:
        await svc._dispatch_rpc("OnvifStreamControl", {"deviceID": cam.device_id, "streaming": False})


@pytest.mark.parametrize("fail_on_cancel", [False, True])
async def test_failed_listener_does_not_block_unpair_or_its_retry(tmp_path, fail_on_cancel):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")

    async def listener():
        if fail_on_cancel:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.Event().wait()
        raise RuntimeError("listener failed")

    cam.motion_listener = asyncio.create_task(listener())
    cam.analyzer_task = analyzer = asyncio.create_task(asyncio.Event().wait())
    cam.relay = SimpleNamespace(stop=AsyncMock())
    stop_relay = cam.relay.stop
    await asyncio.sleep(0)
    try:
        stop = {"deviceID": cam.device_id, "streaming": False}
        first = await svc._dispatch_rpc("OnvifStreamControl", stop)
        retry = await svc._dispatch_rpc("OnvifStreamControl", stop)
        stop_relay.assert_awaited_once()
        assert analyzer.cancelled() and cam.motion_listener is None
        assert first["status"] == retry["status"] == "stopped" and not svc._retiring_cameras
    finally:
        analyzer.cancel()
        await asyncio.gather(analyzer, return_exceptions=True)


def test_off_and_unproven_saved_sources_require_a_new_alarm(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, camera_motion_events="auto")
    svc.store.state["motion_source_cameras"] = [cam.device_id]  # Older preview could have saved only idle.
    svc.store.save()

    def restart():
        return AiPortService(svc.config, expected_fingerprint="0" * 64, detector=_FakeDetector()).store

    store = restart()
    assert not store.state.get("motion_alarm_cameras")
    store.set_motion_source(cam.device_id, True)
    assert restart().state["motion_alarm_cameras"] == [cam.device_id]
    svc.config.aiport.camera_motion_events = "off"
    restart()
    svc.config.aiport.camera_motion_events = "auto"
    assert not restart().state.get("motion_alarm_cameras")


async def test_disqualified_motion_source_returns_to_frames(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    video = cam.motion_video = MotionVideoBuffer()
    epoch = video.epoch

    async def listen(_endpoint, observed, *, on_status, **_kwargs):
        on_status("subscribed")
        await observed(True, None)
        assert cam.camera_motion_selected and video.enabled
        on_status("ambiguous-source")
        await observed(None, None)

    monkeypatch.setattr(aiport, "listen_motion", listen)
    svc._start_motion_listener(cam)
    listener = cam.motion_listener
    await listener
    assert svc.status()["pairedCameras"][0]["motionSource"] == "frames"
    assert cam.device_id not in svc.store.state["motion_alarm_cameras"]
    assert not cam.waiting_for_motion and not video.enabled and video.epoch is not epoch
    assert [level for level, _ in cam.motion_edges] == [None]
    svc._start_motion_listener(cam)
    assert cam.motion_listener is listener


async def test_onvif_pairing_lifecycle_and_controller_zone_scope(tmp_path, monkeypatch):
    svc, _ = _analyzer_camera(tmp_path, camera_motion_events="auto")
    svc._cameras.clear()
    mac = "00005E005301"
    source = OnvifMotionSource("https://192.0.2.10/events", "viewer", "TEST_MOTION_PW", "input-2")
    svc.config.aiport.onvif_motion_sources[mac] = source
    monkeypatch.setattr(svc, "_analyze_camera_loop", lambda cam: asyncio.Event().wait())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    callbacks = []
    subscribed = asyncio.Event()
    unsubscribed = asyncio.Event()

    async def listen(url, callback, **kwargs):
        assert url == source.events_url
        kwargs.pop("on_status")("subscribed")
        assert isinstance(kwargs.pop("resync"), asyncio.Event)
        assert kwargs == dict(username="viewer", password="fixture", source_token="input-2")
        callbacks.append(callback)
        subscribed.set()
        try:
            await asyncio.Event().wait()
        finally:
            unsubscribed.set()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    monkeypatch.delenv("TEST_MOTION_PW", raising=False)
    pair = {"deviceID": mac, "streamUrl": "rtsp://192.0.2.20/test", "streaming": True}
    rpc = svc._dispatch_rpc
    full = [0, 0, 1000, 0, 1000, 1000, 0, 1000]
    partial = [0, 0, 500, 0, 500, 1000, 0, 1000]
    settings = {"deviceID": "00:00:5e:00:53:01", "enable": True, "zones": {
        "7": {"coord": full}, "8": {"coord": partial},
    }}
    await rpc("ChangeSmartMotionSettings", settings)
    await rpc("OnvifStreamControl", pair)
    cam = svc._cameras[mac]
    assert cam.motion_listener is None  # configured credential is missing
    monkeypatch.setenv("TEST_MOTION_PW", "fixture")
    await rpc("OnvifStreamControl", pair)
    await asyncio.wait_for(subscribed.wait(), 1)
    await rpc("OnvifStreamControl", pair)
    assert len(callbacks) == 1
    now = int(aiport.time.time() * 1000)
    monkeypatch.setattr(svc, "_motion_clocks", lambda cam: (now, 10_000, now))
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: now / 1000, monotonic=aiport.time.monotonic))
    send = AsyncMock(return_value=1)
    monkeypatch.setattr(svc, "_send_msg", send)

    async def episode():
        nonlocal now
        now += 3000
        await callbacks[0](True, now - 2000)
        await callbacks[0](False, now - 1000)
        await svc._apply_motion_edges(cam, wall_ms=now, stream_ms=10_000,
                                      frame_mono_ms=now, read_mono_ms=now, clock_epoch=cam)

    assert svc.status()["pairedCameras"][0]["basicMotionZoneIds"] == [7]
    await episode()
    # A fresh service remembers only which camera supplied a verified property.
    restarted = aiport.AiPortService(svc.config, expected_fingerprint="0" * 64, detector=_FakeDetector())
    monkeypatch.setattr(restarted, "_ensure_analyzer", lambda _cam: None)
    monkeypatch.setattr(restarted, "_start_motion_listener", lambda _cam: None)
    monkeypatch.setattr(restarted, "_emit_camera_ready", AsyncMock())
    await restarted._dispatch_rpc("OnvifStreamControl", pair)
    saved = restarted.status()["pairedCameras"][0]
    assert (saved["motionSource"], saved["onvifMotion"]) == ("frames", None)

    assert [c.args[1]["levels"] for c in send.await_args_list] == [{"7": 1}, {"7": 1}]
    assert [c.args[1]["clockStream"] for c in send.await_args_list] == [8000, 9000]
    send.reset_mock()
    await rpc("ChangeSmartMotionSettings", {**settings, "enable": False})
    assert svc.status()["pairedCameras"][0]["basicMotionZoneIds"] == []
    await episode()
    await rpc("ChangeSmartMotionSettings", {**settings, "zones": {"8": {"coord": partial}}})
    await episode()
    send.assert_not_awaited()
    await rpc("OnvifStreamControl", {**pair, "streaming": False})
    assert unsubscribed.is_set()
    assert mac not in svc.store.state["motion_alarm_cameras"]

    assert mac not in svc._motion_policies
    await rpc("UiStreamControl", pair)
    assert svc._cameras[mac].motion_listener is None
    await rpc("UiStreamControl", {**pair, "streaming": False})


@pytest.fixture
def ordinary_camera(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301", camera_motion_events="auto")
    svc.config.aiport.onvif_motion_sources[cam.device_id] = OnvifMotionSource("http://192.0.2.1/events")
    now = 0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now / 1000, time=lambda: now / 1000))
    send = AsyncMock(return_value=1)
    monkeypatch.setattr(svc, "_send_msg", send)
    settings = {"deviceID": cam.device_id, "enable": True, "lingerEventStartMSec": 1000,
                "lingerEventStopMSec": 3000, "zones": {"7": {"coord": [0, 0, 1000, 0, 1000, 1000, 0, 1000]}}}

    async def frame(t, *edges, epoch=cam):
        nonlocal now
        now = t
        cam.motion_edges.extend(edges)
        return await svc._apply_motion_edges(cam, wall_ms=t, stream_ms=t - 1000,
                                             frame_mono_ms=t, read_mono_ms=t, clock_epoch=epoch)

    return svc, cam, settings, send, frame


@pytest.mark.parametrize("change", ["repeat", "disable", "partial", "linger", "exclude", "lost", "epoch", "unpair"])
async def test_pending_ordinary_pair_obeys_current_policy_and_continuity(ordinary_camera, change):
    svc, cam, settings, send, frame = ordinary_camera
    rpc = svc._dispatch_rpc
    await rpc("ChangeSmartMotionSettings", settings)
    await frame(10_000, (True, 10_000))
    await rpc("ChangeSmartMotionSettings", dict(settings))  # An identical RPC also preserves an open interval.
    await frame(13_000, (False, 13_000))
    assert cam.basic_motion.pending
    send.assert_not_awaited()
    partial = {"12": {"coord": [0, 0, 500, 0, 500, 1000, 0, 1000]}}
    if change == "repeat":
        await rpc("ChangeSmartMotionSettings", dict(settings))
    elif change in ("disable", "partial", "linger"):
        delta = {"disable": {"enable": False}, "partial": {"zones": partial}, "linger": {"lingerEventStopMSec": 5000}}
        await rpc("ChangeSmartMotionSettings", {**settings, **delta[change]})
        await rpc("ChangeSmartMotionSettings", settings)
    elif change == "exclude":
        await rpc("UpdateSmartDetectSettings", {"deviceID": cam.device_id, "excludeZones": partial})
        await rpc("UpdateSmartDetectSettings", {"deviceID": cam.device_id, "excludeZones": {}})
    elif change == "lost":
        await frame(14_000, (None, 14_000))
    elif change == "epoch":
        assert await frame(14_000, epoch=object())
    else:
        assert await svc._retire_camera(cam.device_id)
    await frame(16_000)
    assert not cam.basic_motion.pending
    if change == "repeat":
        assert [c.args[1]["clockWall"] for c in send.await_args_list] == [11_000, 16_000]
        assert cam.basic_motion_events == 1
    else:
        send.assert_not_awaited()
        assert cam.basic_motion_events == 0


@pytest.mark.parametrize("failure", ["start", "stop", "socket", "unpair"])
async def test_failed_motion_pair_is_not_replayed(ordinary_camera, failure):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", settings)
    await frame(10_000, (True, 10_000))
    await frame(13_000, (False, 13_000))

    async def fail(function, payload):
        assert function == "EventSmartMotion"
        edge = payload["edgeType"]
        if edge == "start" and failure == "socket":
            svc._ws = object()
        if edge == "start" and failure == "unpair":
            svc._cameras.pop(cam.device_id)
        return edge != failure

    send.side_effect = fail
    await frame(16_000)
    await frame(20_000)
    expected = ["start", "stop"] if failure == "stop" else ["start"]
    assert [c.args[1]["edgeType"] for c in send.await_args_list] == expected
    assert cam.basic_motion_events == 0
    assert not cam.basic_motion.pending
    if failure != "unpair":
        send.reset_mock(side_effect=True)
        await frame(21_000, (True, 21_000))
        await frame(23_000, (False, 23_000))
        await frame(26_000)
        assert [c.args[1]["clockWall"] for c in send.await_args_list] == [22_000, 26_000]
        assert cam.basic_motion_events == 1


async def test_policy_enable_does_not_backdate_a_basic_event(ordinary_camera):
    svc, cam, settings, send, frame = ordinary_camera
    await frame(12_000)
    await svc._dispatch_rpc("ChangeSmartMotionSettings", settings)
    # An ON buffered before enable and a later OFF can still inform the tracker.
    await frame(14_000, (True, 10_000), (False, 14_000))
    await frame(17_000)
    send.assert_not_awaited()
    assert not cam.basic_motion.pending


async def test_a_started_pair_finishes_on_same_connection_after_policy_disable(ordinary_camera):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", settings)
    await frame(10_000, (True, 10_000))
    await frame(13_000, (False, 13_000))

    async def deliver(function, payload):
        if payload["edgeType"] == "start":
            await svc._dispatch_rpc("ChangeSmartMotionSettings", {**settings, "enable": False})
        return 1

    send.side_effect = deliver
    await frame(16_000)
    assert [call.args[1]["edgeType"] for call in send.await_args_list] == ["start", "stop"]
    assert cam.basic_motion_events == 1


async def test_smart_interval_keeps_sensor_clocks_and_never_enqueues_basic(ordinary_camera):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", settings)
    await frame(10_000, (True, 10_000))
    person = Detection("person", .95, (100, 200, 200, 600), (.1, .2, .3, .8))
    (enter,) = cam.tracker.update([person], _make_jpeg(), wall_ms=10_200, stream_ms=9200, clock_epoch=cam)
    await svc._emit_smart_event(cam, enter)
    await frame(10_500, (False, 10_500))  # Shorter than the ordinary-motion start linger.
    assert not cam.basic_motion.pending
    await frame(14_000)
    assert [(c.args[0], c.args[1]["edgeType"], c.args[1]["clockWall"]) for c in send.await_args_list] == [
        ("EventSmartDetect", "enter", 10_000), ("EventSmartDetect", "leave", 10_500)
    ]
    assert cam.basic_motion_events == 0


async def test_stderr_retains_only_last_4k():
    stream = asyncio.StreamReader()
    stream.feed_data(b"a" * 12000 + b"end")
    stream.feed_eof()
    assert await aiport._stderr_tail(stream) == b"a" * 4093 + b"end"


@pytest.mark.parametrize("backend", ["vaapi", "videotoolbox"])
@pytest.mark.parametrize(
    ("diagnostics", "expected"),
    [
        (
            [
                "Connection refused",
                "RTSP timeout",
                "Server returned 503",
                "I/O error",
                "Input/output error",
                "Broken pipe",
                "End of file",
            ],
            True,
        ),
        (["rtsp://camera/vaapi: Connection reset by peer"] * 3, True),
        (["Invalid decoder"] * 2 + ["Server returned 401"] + ["Invalid decoder"] * 2, True),
        (["Invalid decoder"] * 3, False),
        (["Invalid decoder"] * 2 + ["READ_TIMEOUT"] + ["Invalid decoder"] * 2, True),
        (["Cannot load libva"], False),
        (["/dev/dri/renderD128 unavailable"], False),
        (["Device creation failed"], False),
        (["Impossible to convert between the formats"], False),
        (["Failed to initialise VAAPI"], False),
        (["VTDecoder session failed to allocate CVPixelBuffer"], False),
        (["Hardware accelerator failed to decode picture"], False),
        (["Invalid decoder"] * 2 + ["FRAME"] + ["Invalid decoder"] * 2, True),
        (["CLEAN_EOF"] * 3, True),
    ],
)
async def test_analyzer_hardware_reconnect_policy(tmp_path, monkeypatch, backend, diagnostics, expected):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = backend
    if backend == "videotoolbox":
        monkeypatch.setattr(aiport.sys, "platform", "darwin")
        monkeypatch.setattr(hw_probe, "probe_videotoolbox", lambda _path: True)
    else:
        monkeypatch.setattr(aiport.sys, "platform", "linux")
        monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _device: True)
    launch = asyncio.create_subprocess_exec
    hw = []
    script = (
        "import os, sys; "
        "os.write(2, b' ' * 150000 + sys.argv[1].encode()); "
        "os.write(1, bytes.fromhex(sys.argv[2])); sys.exit(int(sys.argv[3]))"
    )

    async def fake_exec(*args, **kwargs):
        hw.append(args[args.index("-hwaccel") + 1] if "-hwaccel" in args else None)
        if len(hw) > len(diagnostics):
            svc._cameras.clear()
            raise OSError("test finished")
        msg = diagnostics[len(hw) - 1]
        if msg == "READ_TIMEOUT":
            raise TimeoutError
        jpeg = _make_jpeg().hex() if msg == "FRAME" else ""
        return await launch(
            sys.executable,
            "-c",
            script,
            msg,
            jpeg,
            "0" if msg in {"FRAME", "CLEAN_EOF"} else "1",
            **kwargs,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=10)
    assert hw == [backend] * len(diagnostics) + [backend if expected else None]
    assert cam.hwaccel_disabled is (not expected)


@pytest.mark.parametrize("prefix", [b"[Parsed_scale_vaapi_1 @ 0x123] ", b""])
async def test_analyzer_vaapi_processing_failure_falls_back(tmp_path, monkeypatch, caplog, prefix):
    svc, cam = _analyzer_camera(tmp_path)
    monkeypatch.setattr(aiport.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda *_: True)
    stderr = asyncio.StreamReader()
    stderr.feed_data(
        prefix + b"Failed to create processing pipeline config: 12 (the requested VAProfile is not supported).\n"
        b"Failed to inject frame into filter network: Input/output error\n"
        b"rtsp://user:password@192.0.2.10/path-key?token=example-token\n"
    )
    stderr.feed_eof()
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=AsyncMock(return_value=b"")),
        stderr=stderr, returncode=1, wait=AsyncMock(return_value=1),
    )
    launch = AsyncMock(side_effect=[proc, asyncio.CancelledError])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)

    with pytest.raises(asyncio.CancelledError):
        await svc._analyze_camera_loop(cam)

    assert launch.await_count == 2
    assert "vaapi" in launch.await_args_list[0].args
    assert "-hwaccel" not in launch.await_args_list[1].args
    assert cam.hwaccel_disabled
    sleep.assert_not_awaited()
    assert len(caplog.messages) == 1
    assert "disabling VA-API" in caplog.text
    assert "the requested VAProfile is not supported" in caplog.text
    assert "rtsp://" not in caplog.text and "password" not in caplog.text


def _vaapi_analyzer_camera(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.snapshot_max_width = 0
    monkeypatch.setattr(aiport.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda *_: True)
    return svc, cam


def _fake_ffmpeg_proc(
    stdout_bytes: bytes = b"", stderr_bytes: bytes = b"", rc: int = 0
) -> SimpleNamespace:
    stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
    if stdout_bytes:
        stdout.feed_data(stdout_bytes)
    stdout.feed_eof()
    if stderr_bytes:
        stderr.feed_data(stderr_bytes)
    stderr.feed_eof()
    return SimpleNamespace(
        stdout=stdout, stderr=stderr, returncode=rc, wait=AsyncMock(return_value=rc)
    )


def test_vaapi_analyzer_filter_modes():
    det_cpu = "scale=w='trunc(min(iw,1600)/2)*2':h=-2"
    snap_cpu = "scale=w='trunc(min(iw,1920)/2)*2':h=-2"
    det_vaapi = "scale_vaapi=w='trunc(min(iw,1600)/2)*2':h=-2:format=nv12,hwdownload,format=nv12"
    snap_vaapi = "scale_vaapi=w='trunc(min(iw,1920)/2)*2':h=-2:format=nv12,hwdownload,format=nv12"

    # Default VA-API path keeps frames on GPU surfaces through fps and scale_vaapi.
    assert aiport.analyzer_video_filter(2.0, 1600, hwaccel="vaapi") == f"fps=2.0,{det_vaapi}"
    assert aiport.analyzer_video_filter(2.0, 1600, hwaccel="vaapi", snapshot_max_width=1920) == (
        f"[0:v:0]fps=2.0,split=2[d][s];[d]{det_vaapi}[det];[s]{snap_vaapi}[snap]"
    )

    # Reactive per-frame download scales/converts to nv12 on GPU and downloads before fps.
    sync_single = aiport.analyzer_video_filter(
        2.0, 1600, hwaccel="vaapi", vaapi_sync_every_surface=True
    )
    assert sync_single == f"{det_vaapi},fps=2.0"
    assert (
        aiport.analyzer_video_filter(2.0, 1601, hwaccel="vaapi", vaapi_sync_every_surface=True)
        == f"{det_vaapi},fps=2.0"
    )

    sync_dual_wider_snap = aiport.analyzer_video_filter(
        2.0, 1600, hwaccel="vaapi", snapshot_max_width=1920, vaapi_sync_every_surface=True
    )
    assert sync_dual_wider_snap == (
        f"[0:v:0]{snap_vaapi},fps=2.0,split=2[d][s];[d]{det_cpu}[det];[s]{snap_cpu}[snap]"
    )

    sync_dual_narrower_snap = aiport.analyzer_video_filter(
        2.0, 1600, hwaccel="vaapi", snapshot_max_width=960, vaapi_sync_every_surface=True
    )
    assert sync_dual_narrower_snap == (
        f"[0:v:0]{det_vaapi},fps=2.0,split=2[d][s];"
        f"[d]{det_cpu}[det];[s]scale=w='trunc(min(iw,960)/2)*2':h=-2[snap]"
    )

    assert (
        aiport.analyzer_video_filter(
            2.0, 1600, hwaccel="vaapi", relative_pts=True, vaapi_sync_every_surface=True
        )
        == f"{det_vaapi},setpts=PTS-STARTPTS,fps=2.0"
    )
    assert (
        aiport.analyzer_video_filter(
            2.0,
            1600,
            hwaccel="vaapi",
            snapshot_max_width=1920,
            relative_pts=True,
            vaapi_sync_every_surface=True,
        )
        == f"[0:v:0]{snap_vaapi},setpts=PTS-STARTPTS,fps=2.0,split=2[d][s];"
        f"[d]{det_cpu}[det];[s]{snap_cpu}[snap]"
    )

    # Non-VA-API backends ignore vaapi_sync_every_surface.
    for backend in (None, "videotoolbox"):
        for snap_w in (0, 1920):
            assert aiport.analyzer_video_filter(
                2.0, 1600, hwaccel=backend, snapshot_max_width=snap_w, vaapi_sync_every_surface=True
            ) == aiport.analyzer_video_filter(
                2.0, 1600, hwaccel=backend, snapshot_max_width=snap_w
            )

    default_args = aiport.build_analyzer_ffmpeg_args(
        ffmpeg_path="ffmpeg",
        stream_url="rtsp://192.0.2.10/s1",
        detect_fps=2.0,
        analyze_max_width=1600,
        vaapi_device="/dev/dri/renderD128",
        snapshot_max_width=1920,
        snapshot_fd=7,
    )
    assert default_args[default_args.index("-filter_complex") + 1].startswith("[0:v:0]fps=2.0,split=2")

    sync_args = aiport.build_analyzer_ffmpeg_args(
        ffmpeg_path="ffmpeg",
        stream_url="rtsp://192.0.2.10/s1",
        detect_fps=2.0,
        analyze_max_width=1600,
        vaapi_device="/dev/dri/renderD128",
        vaapi_sync_every_surface=True,
        snapshot_max_width=1920,
        snapshot_fd=7,
    )
    assert sync_args[: sync_args.index("-i")] == default_args[: default_args.index("-i")]
    assert sync_args[sync_args.index("-filter_complex") + 1] == sync_dual_wider_snap


async def test_analyzer_vaapi_sync_failure_switches_to_per_frame_download(
    tmp_path, monkeypatch, caplog
):
    svc, cam = _vaapi_analyzer_camera(tmp_path, monkeypatch)
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))

    jpeg = _make_jpeg()
    sync_err = (
        b"[AVHWFramesContext @ 0x1] Failed to sync surface 0x4: 1 (operation failed).\n"
        b"[Parsed_hwdownload_0 @ 0x2] Failed to download frame: -5.\n"
        b"Error while filtering: Input/output error\n"
    )
    # Run 0: sync failure triggers immediate switch (no sleep, no retry slot).
    # Run 1: clean restart proves per-frame mode persists.
    # Runs 2-4: 3 subsequent mid-stream failures within 10 min trigger software fallback on run 5.
    outcomes = [
        (100.0, sync_err, 251),
        (150.0, b"", 0),
        (200.0, sync_err, 251),
        (300.0, sync_err, 251),
        (400.0, sync_err, 251),
    ]
    commands: list[tuple[str, ...]] = []
    sleeps_before_run: list[int] = []
    sleep = AsyncMock()

    async def fake_exec(*args, **_kwargs):
        nonlocal now
        idx = len(commands)
        commands.append(args)
        sleeps_before_run.append(sleep.await_count)
        if idx == len(outcomes):
            raise asyncio.CancelledError
        now, err, rc = outcomes[idx]
        return _fake_ffmpeg_proc(jpeg, err, rc)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert len(commands) == 6
    vfs = [cmd[cmd.index("-vf") + 1] for cmd in commands]
    assert vfs[0].startswith("fps=") and "scale_vaapi=" in vfs[0]
    for vf in vfs[1:5]:
        assert vf.startswith("scale_vaapi=") and vf.index("hwdownload") < vf.index("fps=")
    assert all("vaapi" in cmd for cmd in commands[:5])
    assert "-hwaccel" not in commands[5]
    assert sleeps_before_run == [0, 0, 1, 2, 3, 3]
    assert cam.hwaccel_disabled
    assert caplog.text.count("retrying with per-frame download before fps") == 1
    assert "disabling VA-API" in caplog.text


async def test_analyzer_vaapi_zero_frame_sync_failure_switches_once(
    tmp_path, monkeypatch, caplog
):
    svc, cam = _vaapi_analyzer_camera(tmp_path, monkeypatch)
    sync_err = (
        b"[AVHWFramesContext @ 0x1] Failed to sync surface 0x4: 1 (operation failed).\n"
        b"[Parsed_hwdownload_0 @ 0x2] Failed to download frame: -5.\n"
    )
    commands: list[tuple[str, ...]] = []

    async def fake_exec(*args, **_kwargs):
        commands.append(args)
        if len(commands) == 3:
            raise asyncio.CancelledError
        return _fake_ffmpeg_proc(b"", sync_err, 251)

    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert len(commands) == 3
    vf0 = commands[0][commands[0].index("-vf") + 1]
    vf1 = commands[1][commands[1].index("-vf") + 1]
    assert vf0.startswith("fps=") and "scale_vaapi=" in vf0
    assert vf1.startswith("scale_vaapi=") and vf1.index("hwdownload") < vf1.index("fps=")
    assert "-hwaccel" not in commands[2]
    sleep.assert_not_awaited()
    assert cam.hwaccel_disabled
    assert caplog.text.count("retrying with per-frame download before fps") == 1
    assert "disabling VA-API" in caplog.text
    assert "FFmpeg exited before producing frames" not in caplog.text


async def test_analyzer_vaapi_zero_frame_sync_switch_skips_zero_frame_counter(
    tmp_path, monkeypatch, caplog
):
    svc, cam = _vaapi_analyzer_camera(tmp_path, monkeypatch)
    sync_err = (
        b"[AVHWFramesContext @ 0x1] Failed to sync surface 0x4: 1 (operation failed).\n"
        b"[Parsed_hwdownload_0 @ 0x2] Failed to download frame: -5.\n"
    )
    # One generic 0-frame exit brings zero_frame_failures to 1; the sync failure switches
    # mode without incrementing the counter, so a second generic exit stays on VA-API and
    # only the third generic exit (fourth run) disables VA-API.
    outcomes = [
        (b"Invalid decoder\n", 1),
        (sync_err, 251),
        (b"Invalid decoder\n", 1),
        (b"Invalid decoder\n", 1),
    ]
    commands: list[tuple[str, ...]] = []
    sleeps_before_run: list[int] = []
    sleep = AsyncMock()

    async def fake_exec(*args, **_kwargs):
        idx = len(commands)
        commands.append(args)
        sleeps_before_run.append(sleep.await_count)
        if idx == len(outcomes):
            raise asyncio.CancelledError
        err, rc = outcomes[idx]
        return _fake_ffmpeg_proc(b"", err, rc)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert len(commands) == 5
    vfs = [cmd[cmd.index("-vf") + 1] for cmd in commands]
    for vf in vfs[:2]:
        assert vf.startswith("fps=") and "scale_vaapi=" in vf
    for vf in vfs[2:4]:
        assert vf.startswith("scale_vaapi=") and vf.index("hwdownload") < vf.index("fps=")
    assert all("vaapi" in cmd for cmd in commands[:4])
    assert "-hwaccel" not in commands[4]
    assert sleeps_before_run == [0, 1, 1, 2, 2]
    assert cam.hwaccel_disabled
    assert caplog.text.count("retrying with per-frame download before fps") == 1
    assert "disabling VA-API" in caplog.text


async def test_analyzer_vaapi_sync_failure_timeout_switches_to_per_frame_download(
    tmp_path, monkeypatch, caplog
):
    svc, cam = _vaapi_analyzer_camera(tmp_path, monkeypatch)
    jpeg = _make_jpeg()
    sync_err = (
        b"[AVHWFramesContext @ 0x1] Failed to sync surface 0x4: 1 (operation failed).\n"
        b"[Parsed_hwdownload_0 @ 0x2] Failed to download frame: -5.\n"
    )
    commands: list[tuple[str, ...]] = []

    async def fake_exec(*args, **_kwargs):
        commands.append(args)
        if len(commands) == 2:
            raise asyncio.CancelledError
        proc = _fake_ffmpeg_proc(jpeg, sync_err, rc=0)
        proc.returncode = None
        proc.terminate = Mock(side_effect=lambda: setattr(proc, "returncode", -15))
        proc.wait = AsyncMock(side_effect=[TimeoutError, -15])
        return proc

    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert len(commands) == 2
    vf0 = commands[0][commands[0].index("-vf") + 1]
    vf1 = commands[1][commands[1].index("-vf") + 1]
    assert vf0.startswith("fps=") and "scale_vaapi=" in vf0
    assert vf1.startswith("scale_vaapi=") and vf1.index("hwdownload") < vf1.index("fps=")
    assert "vaapi" in commands[1]
    assert not cam.hwaccel_disabled
    sleep.assert_not_awaited()
    assert "retrying with per-frame download before fps" in caplog.text
    assert "disabling VA-API" not in caplog.text


async def test_analyzer_vaapi_direct_rtsp_sync_failure_without_hwdownload_switches(
    tmp_path, monkeypatch, caplog
):
    svc, cam = _vaapi_analyzer_camera(tmp_path, monkeypatch)
    jpeg = _make_jpeg()
    sync_err = (
        b"[AVHWFramesContext @ 0x1] Failed to sync surface 0x4: 1 (operation failed).\n"
        b"Error while filtering: Input/output error\n"
    )
    commands: list[tuple[str, ...]] = []

    async def fake_exec(*args, **_kwargs):
        commands.append(args)
        if len(commands) == 2:
            raise asyncio.CancelledError
        return _fake_ffmpeg_proc(jpeg, sync_err, 251)

    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert len(commands) == 2
    assert cam.stream_url in commands[0]
    vf0 = commands[0][commands[0].index("-vf") + 1]
    vf1 = commands[1][commands[1].index("-vf") + 1]
    assert vf0.startswith("fps=") and "scale_vaapi=" in vf0
    assert vf1.startswith("scale_vaapi=") and vf1.index("hwdownload") < vf1.index("fps=")
    assert not cam.hwaccel_disabled
    sleep.assert_not_awaited()
    assert "retrying with per-frame download before fps" in caplog.text
    assert "disabling VA-API" not in caplog.text


async def test_analyzer_vaapi_midstream_failure_retries_same_backend(
    tmp_path, monkeypatch, caplog
):
    svc, cam = _vaapi_analyzer_camera(tmp_path, monkeypatch)
    jpeg = _make_jpeg()
    hw_err = (
        b"[Parsed_hwdownload_0 @ 0x2] Failed to download frame: -5.\n"
        b"Error while filtering: Input/output error\n"
    )
    commands: list[tuple[str, ...]] = []

    async def fake_exec(*args, **_kwargs):
        commands.append(args)
        if len(commands) == 3:
            raise asyncio.CancelledError
        if len(commands) == 1:
            return _fake_ffmpeg_proc(jpeg, hw_err, 251)
        return _fake_ffmpeg_proc(jpeg, b"", 0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert len(commands) == 3
    for cmd in commands:
        assert "vaapi" in cmd
        assert cmd[cmd.index("-vf") + 1].startswith("fps=")
    assert not cam.hwaccel_disabled
    assert "retrying VA-API" in caplog.text
    assert "per-frame download" not in caplog.text
    assert "disabling VA-API" not in caplog.text


@pytest.mark.parametrize(
    ("timestamps", "falls_back"),
    [
        ([100.0, 200.0, 300.0], True),
        ([100.0, 200.0, 100.0 + aiport.ANALYZER_HW_FAILURE_WINDOW_S], False),
    ],
)
async def test_analyzer_vaapi_repeated_midstream_failures_fall_back(
    tmp_path, monkeypatch, caplog, timestamps, falls_back
):
    svc, cam = _vaapi_analyzer_camera(tmp_path, monkeypatch)
    now = timestamps[0]
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))

    jpeg = _make_jpeg()
    hw_err = b"[Parsed_hwdownload_0 @ 0x2] Failed to download frame: -5.\n"
    backends: list[str | None] = []

    async def fake_exec(*args, **_kwargs):
        nonlocal now
        backends.append(args[args.index("-hwaccel") + 1] if "-hwaccel" in args else None)
        idx = len(backends) - 1
        if idx == len(timestamps):
            raise asyncio.CancelledError
        now = timestamps[idx]
        return _fake_ffmpeg_proc(jpeg, hw_err, 251)

    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert backends == ["vaapi"] * 3 + [None if falls_back else "vaapi"]
    assert cam.hwaccel_disabled is falls_back
    assert ("disabling VA-API" in caplog.text) is falls_back
    assert sleep.await_count == (2 if falls_back else 3)


async def test_analyzer_videotoolbox_midstream_failure_disables_immediately(
    tmp_path, monkeypatch, caplog
):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.snapshot_max_width = 0
    svc.config.acceleration.ffmpeg_hwaccel = "videotoolbox"
    monkeypatch.setattr(aiport.sys, "platform", "darwin")
    monkeypatch.setattr(hw_probe, "probe_videotoolbox", lambda *_: True)

    proc = _fake_ffmpeg_proc(
        _make_jpeg(), b"VideoToolbox hardware accelerator failed to decode picture\n", 1
    )
    launch = AsyncMock(side_effect=[proc, asyncio.CancelledError])
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(asyncio, "sleep", sleep)

    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        with pytest.raises(asyncio.CancelledError):
            await svc._analyze_camera_loop(cam)

    assert launch.await_count == 2
    assert "videotoolbox" in launch.await_args_list[0].args
    assert "-hwaccel" not in launch.await_args_list[1].args
    assert cam.hwaccel_disabled
    assert cam.frames_analyzed == 1
    sleep.assert_not_awaited()
    assert "disabling VideoToolbox" in caplog.text
    assert "retrying" not in caplog.text


async def test_analyzer_zero_frame_ffmpeg_exit_warning_is_rate_limited(tmp_path, monkeypatch, caplog):
    svc, cam = _analyzer_camera(tmp_path)
    cam.stream_url = "rtsp://user:secret password@192.0.2.10/path-key?token=example-token"
    svc.config.acceleration.ffmpeg_hwaccel = "none"
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now))
    warning_counts = []

    async def launch(*_args, **_kwargs):
        nonlocal now
        warning_counts.append(len(caplog.messages))
        if len(warning_counts) == 4:
            raise asyncio.CancelledError
        if len(warning_counts) == 3:
            now += aiport.ANALYZER_EXIT_WARN_INTERVAL_S
        stderr = asyncio.StreamReader()
        stderr.feed_data(f"{cam.stream_url}: Invalid decoder\n".encode())
        stderr.feed_eof()
        return SimpleNamespace(
            stdout=SimpleNamespace(read=AsyncMock(return_value=b"")),
            stderr=stderr, returncode=7, wait=AsyncMock(return_value=7),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    with pytest.raises(asyncio.CancelledError):
        await svc._analyze_camera_loop(cam)

    assert warning_counts == [0, 1, 1, 2]
    assert all(record.levelno == logging.WARNING for record in caplog.records)
    assert caplog.messages == [
        f"AI Port analyzer FFmpeg exited before producing frames for {cam.device_id} (rc=7): Invalid decoder"
    ] * 2
    assert "secret" not in caplog.text and "password" not in caplog.text


async def test_videotoolbox_auto_selection_and_status(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "auto"
    monkeypatch.setattr(aiport.sys, "platform", "darwin")
    probe = Mock(return_value=True)
    monkeypatch.setattr(hw_probe, "probe_videotoolbox", probe)
    assert await svc._analyzer_hwaccel(cam) == ("videotoolbox", None)
    probe.assert_called_once_with(svc.config.ffmpeg_path)
    probe.return_value = False
    assert await svc._analyzer_hwaccel(cam) == (None, None)
    cam.hwaccel_backend = "videotoolbox"
    status = svc.status()["pairedCameras"][0]
    assert status["hwaccelBackend"] == "videotoolbox"
    assert status["vaapiActive"] is False
    cam.hwaccel_backend = "vaapi"
    status = svc.status()["pairedCameras"][0]
    assert status["hwaccelBackend"] == "vaapi"
    assert status["vaapiActive"] is True


async def test_videotoolbox_falls_back_after_decoder_stalls(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "videotoolbox"
    monkeypatch.setattr(aiport.sys, "platform", "darwin")
    monkeypatch.setattr(hw_probe, "probe_videotoolbox", lambda _path: True)
    stderr = asyncio.StreamReader()
    stderr.feed_data(b"VideoToolbox hardware accelerator failed to decode picture\n")
    stderr.feed_eof()
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=AsyncMock(side_effect=TimeoutError)),
        stderr=stderr,
        returncode=1,
    )
    launch = AsyncMock(side_effect=[proc, asyncio.CancelledError])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)

    with pytest.raises(asyncio.CancelledError):
        await svc._analyze_camera_loop(cam)

    assert launch.await_count == 2
    assert "videotoolbox" in launch.await_args_list[0].args
    assert "-hwaccel" not in launch.await_args_list[1].args
    assert cam.hwaccel_disabled


@pytest.mark.parametrize(
    ("decoder", "falls_back"),
    [
        ("overflow", True),  # Hung decoder: never reads its input, so the relay queue fills.
        ("live_timeout", True),  # Live video keeps arriving but the decoder never outputs a frame.
        ("relay_restart", False),  # The upstream restarted; no fault with hardware decode.
        ("cached_gop_timeout", False),  # Only the cached GOP arrived; the camera's video may have stalled.
        ("Input/output error", True),
        ("Broken pipe", True),
    ],
)
async def test_vaapi_falls_back_when_relay_fed_decoder_produces_no_frames(
    tmp_path, monkeypatch, caplog, decoder, falls_back
):
    """#306: a hung VA-API decoder on the shared relay used to retry VA-API forever."""
    svc, cam = _analyzer_camera(tmp_path)
    monkeypatch.setattr(aiport.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _device: True)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", lambda self: None)
    relay = cam.relay = svc._create_camera_relay(cam)
    live_tag = aiport_flv.build_flv_tag(9, b"\x27\x01" + bytes(8), 33, extended=False)

    def cache_gop():
        relay._avc_sequence = b"\x17\x00" + bytes(8)
        relay._gop = [(0, aiport_flv.build_flv_tag(9, b"\x17\x01" + bytes(8), 0))]

    cache_gop()
    hw = []
    exit_error = decoder in {"Input/output error", "Broken pipe"}

    async def fake_exec(*args, **_kwargs):
        hw.append(args[args.index("-hwaccel") + 1] if "-hwaccel" in args else None)
        if len(hw) > 3:
            svc._cameras.clear()
            raise OSError("test finished")
        assert args[args.index("-i") + 1] == "pipe:0"
        (sub,) = relay._local_subscribers
        assert sub.initialized  # Bootstrapped with the relay's cached GOP.

        async def read(_n):
            if decoder == "overflow":
                while not sub.closed:
                    relay._publish_local(9, live_tag, 33)
            elif decoder == "live_timeout":
                relay._publish_local(9, live_tag, 33)
            elif decoder == "relay_restart":
                relay._reset_local_media()
                cache_gop()  # The restarted upstream caches a new GOP.
                return b""
            elif exit_error:
                return b""
            raise TimeoutError

        stderr = asyncio.StreamReader()
        if exit_error:
            stderr.feed_data(decoder.encode())
        stderr.feed_eof()
        stdin = SimpleNamespace(
            write=Mock(), drain=AsyncMock(), close=Mock(), is_closing=lambda: False, transport=None
        )
        return SimpleNamespace(
            stdin=stdin, stdout=SimpleNamespace(read=read), stderr=stderr,
            returncode=int(exit_error), wait=AsyncMock(return_value=int(exit_error)),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)

    assert hw == ["vaapi"] * 3 + [None if falls_back else "vaapi"]
    assert cam.hwaccel_disabled is falls_back
    disabled = f"disabling VA-API for {cam.device_id} after it produced no frames from the camera stream"
    assert (disabled in caplog.text) is (falls_back and not exit_error)
    if exit_error:
        assert "disabling VA-API" in caplog.text
        assert decoder in caplog.text
    assert "interrupted ()" not in caplog.text


@pytest.fixture
def vaapi_replay_camera(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path, camera_motion_events="auto")
    monkeypatch.setattr(aiport.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda *_: True)
    cam.camera_motion_selected = cam.motion_uses_relay_clock = True
    cam.motion_subscription = "subscribed"
    video = cam.motion_video = MotionVideoBuffer()
    video.enabled = True
    cam.relay = svc._create_camera_relay(cam)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    return svc, cam, video


@pytest.mark.parametrize(("failure", "falls_back"), [
    ("live_timeout", True), ("overrun", True), ("cached_timeout", False),
    ("packet_during_cleanup", False), ("relay_restart", False), ("restart_during_timeout", False),
    ("overrun_after_frame", False),
])
async def test_vaapi_fallback_with_onvif_motion_replay(vaapi_replay_camera, monkeypatch, caplog, failure, falls_back):
    svc, cam, video = vaapi_replay_camera
    wire = build_flv_tag(9, b"\x17\x01" + bytes(8), 0)
    stamp = 0

    def keyframe():
        nonlocal stamp
        stamp += 5_000
        video.append(b"config", wire, True, stamp, stamp)

    keyframe()
    video.append(b"config", wire, False, stamp + 20, stamp + 20)
    cam.motion_edges.append((True, stamp))
    backends = []

    async def launch(*args, **_kwargs):
        assert args[args.index("-i") + 1] == "pipe:0"
        assert not cam.relay._local_subscribers
        backends.append(args[args.index("-hwaccel") + 1] if "-hwaccel" in args else None)
        if len(backends) == 4:
            raise asyncio.CancelledError
        closed = asyncio.Event()
        delivered = False

        async def drain():
            if failure in ("overrun", "overrun_after_frame"):
                keyframe()
                keyframe()  # Evict the next packet while the decoder is still on the first.
            elif failure == "relay_restart":
                video.reset()
                keyframe()

        async def read(_size):
            nonlocal delivered
            if failure == "overrun_after_frame" and not delivered:
                delivered = True
                return _make_jpeg()
            if failure in ("overrun", "overrun_after_frame", "relay_restart"):
                await closed.wait()
            elif not closed.is_set():
                if failure == "restart_during_timeout":
                    video.reset()
                if failure in ("live_timeout", "restart_during_timeout"):
                    keyframe()
                raise TimeoutError
            elif failure == "packet_during_cleanup":
                keyframe()
            return b""

        return SimpleNamespace(
            stdin=SimpleNamespace(write=Mock(), drain=drain, close=closed.set),
            stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=3)
    assert backends == ["vaapi"] * 3 + [None if falls_back else "vaapi"]
    assert caplog.text.count("dropped the queued video") == int(failure == "overrun_after_frame")


async def test_successful_replay_and_park_reset_vaapi_failures(vaapi_replay_camera, monkeypatch):
    svc, cam, video = vaapi_replay_camera
    svc.config.aiport.detect_fps = 1
    svc.config.aiport.snapshot_max_width = 0
    start_ms = int(asyncio.get_running_loop().time() * 1000) - 2500
    stream_ms = 0

    def append_video(elapsed_ms, key=False):
        nonlocal stream_ms
        stream_ms += elapsed_ms
        data = bytes([0x17 if key else 0x27, 1]) + bytes(8)
        video.append(b"config", build_flv_tag(9, data, stream_ms), key, stream_ms, start_ms + stream_ms)

    append_video(0, key=True)
    cam.motion_edges.append((True, start_ms))
    frames_at_park = []

    async def wake_on_alarm():
        assert cam.waiting_for_motion
        frames_at_park.append(cam.frames_analyzed)
        cam.motion_edges.append((True, start_ms + 2000))

    monkeypatch.setattr(video.motion_changed, "wait", wake_on_alarm)
    jpeg = _make_jpeg((0, 0, 0))
    hardware = []

    async def launch(*args, **_kwargs):
        hardware.append("-hwaccel" in args)
        attempt = len(hardware)
        if attempt == 7:
            raise asyncio.CancelledError
        feeding = asyncio.Event()
        delivered = False

        async def read(_size):
            nonlocal delivered
            await feeding.wait()
            if delivered:
                return b""
            delivered = True
            if attempt == 3:
                append_video(1000)
                append_video(1000)
                cam.motion_edges.append((False, start_ms + 1000))
                return jpeg + jpeg  # The second frame applies the clear and parks the decoder.
            append_video(50)
            raise TimeoutError

        return SimpleNamespace(
            stdin=SimpleNamespace(write=lambda _: feeding.set(), drain=AsyncMock(), close=Mock()),
            stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=3)
    assert frames_at_park == [2]
    assert hardware == [True] * 6 + [False]  # Three fresh timeouts after parking switch to software.


@pytest.mark.parametrize("alternate_works", [True, False])
async def test_videotoolbox_retries_with_p010_before_using_software(
    tmp_path, monkeypatch, caplog, alternate_works
):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "videotoolbox"
    monkeypatch.setattr(aiport.sys, "platform", "darwin")
    monkeypatch.setattr(hw_probe, "probe_videotoolbox", lambda _path: True)

    def decoder(*, pixel_format=None):
        stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
        if pixel_format:
            stderr.feed_data(f"Invalid output format {pixel_format} for hwframe download.\n".encode())
        else:
            stdout.feed_data(_make_jpeg())
        stdout.feed_eof()
        stderr.feed_eof()
        returncode = int(bool(pixel_format))
        return SimpleNamespace(
            stdout=stdout, stderr=stderr, returncode=returncode, wait=AsyncMock(return_value=returncode)
        )

    launch = AsyncMock(
        side_effect=[
            decoder(pixel_format="nv12"),
            decoder(pixel_format=None if alternate_works else "p010le"),
            asyncio.CancelledError,
        ]
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    with pytest.raises(asyncio.CancelledError):
        await svc._analyze_camera_loop(cam)

    commands = [call.args for call in launch.await_args_list]
    assert "format=nv12" in commands[0][commands[0].index("-filter_complex") + 1]
    assert "format=p010le" in commands[1][commands[1].index("-filter_complex") + 1]
    assert ("-hwaccel" in commands[2]) == alternate_works
    if alternate_works:
        assert commands[2] == commands[1]
        assert cam.frames_analyzed == 1
    assert cam.hwaccel_disabled == (not alternate_works)
    assert "FFmpeg exited before producing frames" not in caplog.text


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize("parked", [False, True])
async def test_source_snapshot_decodes_4k_keyframe_from_shared_relay(tmp_path, monkeypatch, parked):
    svc, cam = _analyzer_camera(tmp_path)
    cam.width, cam.height = 3840, 2160
    if parked:
        cam.motion_subscription = "subscribed"
        cam.camera_motion_selected = True
        cam.motion_video = MotionVideoBuffer()
        cam.motion_video.enabled = True
        cam.tracker.set_camera_motion(False, wall_ms=1000, stream_ms=0)
    cam.relay = svc._create_camera_relay(cam)
    encoded = await _encode_test_flv(svc.config.ffmpeg_path, "3840x2160", 1)
    launch = asyncio.create_subprocess_exec
    commands = []

    async def synthetic_camera(*args, **kwargs):
        commands.append(args)
        if len(commands) == 1:
            assert args[args.index("-i") + 1] == cam.stream_url
            stdout = asyncio.StreamReader()
            stdout.feed_data(encoded)
            stderr = asyncio.StreamReader()
            stderr.feed_eof()
            return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)
        assert "-rtsp_transport" not in args
        assert args[args.index("-i") + 1] == "pipe:0"
        return await launch(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", synthetic_camera)
    try:
        if parked:
            upload = AsyncMock()
            monkeypatch.setattr(svc, "_upload_snapshot", upload)
            reply = await svc._handle_get_request({"what": "snapshot", "uri": "/snapshot"})
            assert reply["statusCode"] == 200 and cam.waiting_for_motion
            assert cam.motion_video.keyframe(0) is not None
            jpeg = upload.await_args.args[1]
        else:
            jpeg = await svc._source_snapshot(cam)
        assert jpeg is not None
        with Image.open(BytesIO(jpeg)) as image:
            image.load()
            assert image.format == "JPEG" and image.size == (3840, 2160)
        keyframe = await cam.relay.snapshot_keyframe_flv()
        assert keyframe is not None and keyframe[4] == 0x01
        tags = _standard_flv_tags(keyframe)
        assert [(kind, data[:2]) for kind, _, data in tags] == [(9, b"\x17\x00"), (9, b"\x17\x01")]
        assert len(commands) == 2
    finally:
        await svc._stop_camera_pipelines(cam)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_max_snapshot_upload_preserves_source_resolution(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.latest_frame = _make_jpeg()
    payload = {"deviceID": cam.device_id, "uri": "https://localhost/upload", "what": "snapshot"}
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)
    launch = asyncio.create_subprocess_exec

    async def synthetic_source(*args, **kwargs):
        start = args.index("-rtsp_transport")
        assert args[start : start + 4] == ("-rtsp_transport", "tcp", "-i", cam.stream_url)
        return await launch(
            *args[:start],
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=1920x1080",
            *args[start + 4 :],
            **kwargs,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", synthetic_source)
    assert svc._features_payload()["fullHdSnapshot"] is True
    assert svc._features_payload()["supportAccessLPOnly"] is True
    reply = await svc._handle_get_request({**payload, "quality": "max"})
    assert reply["statusCode"] == 200
    with Image.open(BytesIO(upload.await_args.args[1])) as image:
        assert image.format == "JPEG" and image.size == (1920, 1080)
        image.load()
    await svc._handle_get_request({**payload, "quality": "medium"})
    assert upload.await_args.args[1] == cam.latest_frame


async def test_analyzer_keeps_elapsed_time_when_restarted_with_the_same_tracker(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    monkeypatch.setattr(
        aiport, "MotionGate",
        lambda **_kwargs: SimpleNamespace(
            has_motion=lambda _: True, box_has_motion=lambda _: True, box_has_foreground=lambda _: True,
            scene_transition=False,
        ),
    )
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    waiting_for_frame = asyncio.Event()
    never = asyncio.Event()
    frame = _make_jpeg()
    first_frames = iter([frame, frame])
    next_frames = iter([frame, frame])

    async def first_read(_size):
        chunk = next(first_frames, None)
        if chunk is not None:
            return chunk
        waiting_for_frame.set()
        await never.wait()

    async def next_read(_size):
        chunk = next(next_frames, b"")
        if not chunk:
            svc._cameras.clear()
        return chunk

    sources = [
        SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
        for read in (first_read, next_read)
    ]
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=sources))
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    monkeypatch.setattr(svc.detector, "detect", AsyncMock(side_effect=[[], [person], [], []]))

    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        await asyncio.wait_for(waiting_for_frame.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    now += 30
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)
    assert [call.args[1]["edgeType"] for call in send.await_args_list] == ["enter", "leave"]
    assert not cam.tracker.active


async def test_analyzer_skips_unusable_images_and_resumes_after_blackout(tmp_path, monkeypatch, exposure_scene):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.snapshot_max_width = 0
    day = np.stack((exposure_scene + 26, exposure_scene, exposure_scene - 22), axis=-1)
    base = _scene_jpeg(day)
    blackout = _scene_jpeg(day * 0.05)
    recovered = exposure_scene.copy()
    recovered[:, :110] -= 26
    recovered[:, 210:] += 34
    arriving = recovered.copy()
    arriving[54:153, 192:256] = 220
    arrival = _scene_jpeg(arriving)
    frames = iter([base, blackout, _scene_jpeg(recovered), arrival])

    async def read(_size):
        frame = next(frames, b"")
        if not frame:
            svc._cameras.clear()
        return frame

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    person = Detection("person", 0.90, (600, 300, 200, 550), (0.60, 0.30, 0.80, 0.85))
    detect = AsyncMock(side_effect=[[], [person]])
    emit = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(svc, "_emit_smart_event", emit)

    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)

    assert [call.args[0] for call in detect.await_args_list] == [base, arrival]
    assert [call.args[1]["edgeType"] for call in emit.await_args_list] == ["enter"]


@pytest.mark.parametrize(("wall_step", "leave_at", "leave_wall_ms"), [
    (0, 109.0, 109_000),
    (2.0, 107.0, 105_000),
    (-3.0, 107.0, 105_000),
])
async def test_analyzer_closes_quiet_reentry_hold_without_inference(
    tmp_path, monkeypatch, wall_step, leave_at, leave_wall_ms,
):
    svc, cam = _analyzer_camera(tmp_path)
    cam.tracker.reentry_ms = 8000
    svc.config.aiport.snapshot_max_width = 0
    frame = _make_jpeg()
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(
        monotonic=lambda: now, time=lambda: now + (wall_step if now >= 107.0 else 0),
    ))
    monkeypatch.setattr(aiport, "MotionGate", lambda **_kwargs: SimpleNamespace(
        has_motion=lambda _: now == 101.0,
        box_has_motion=lambda _: True,
        box_has_foreground=lambda _: True,
        scene_transition=False,
    ))

    samples = iter([100.0, 101.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0])
    infer_times = []
    emitted = []
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))

    async def next_frame(_size):
        nonlocal now
        sample = next(samples, None)
        if sample is None:
            svc._cameras.clear()
            return b""
        now = sample
        return frame

    async def detect(_frame, **_kwargs):
        infer_times.append(now)
        return [person] if now == 101.0 else []

    async def emit(_cam, payload):
        emitted.append((now, payload["edgeType"], payload["clockWall"]))

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(svc, "_emit_smart_event", emit)
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    await svc._analyze_camera_loop(cam)

    assert infer_times == [100.0, 101.0, 105.0]
    assert emitted == [(101.0, "enter", 101_000), (leave_at, "leave", leave_wall_ms)]
    assert not cam.tracker.active


@pytest.mark.parametrize("with_relay", [False, True])
@pytest.mark.parametrize("input_stall_s", [0, 15])
async def test_analyzer_stamps_detection_before_slow_inference(tmp_path, monkeypatch, with_relay, input_stall_s):
    svc, cam = _analyzer_camera(tmp_path)
    cam.tracker.stationary_timeout_ms = 120_000
    svc._started_at = 90.0
    svc._clock_offset_ms = 250
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    if with_relay:
        def clock_fn():
            return (int(now * 1000) + svc._clock_offset_ms, int((now - 80) * 1000))

        cam.relay = SimpleNamespace(current_clocks=clock_fn, current_video_clocks=clock_fn)
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    # Use local motion inside the detection box so the real tracker opens an event.
    image = Image.new("RGB", (320, 180), "black")
    image.paste("white", (32, 36, 96, 144))
    frame = BytesIO()
    image.save(frame, format="JPEG")
    burst_frames = 3 if input_stall_s else 1
    frames = iter([_make_jpeg((0, 0, 0)), frame.getvalue() * burst_frames])

    async def next_frame(_size):
        nonlocal now
        frame = next(frames, b"")
        if frame and now == 120.0:
            now += input_stall_s
        if not frame:
            svc._cameras.clear()
        return frame

    async def detect(_frame, **_kwargs):
        nonlocal now
        if now == 100.0:
            now += 20
            return []
        if input_stall_s and now == 120 + input_stall_s:
            svc._clock_offset_ms += 32_000
        now += 20
        return [Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))]

    monkeypatch.setattr(svc.detector, "detect", detect)
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame),
        stderr=None,
        returncode=0,
        wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "update", update)
    await svc._analyze_camera_loop(cam)

    assert [call.kwargs["frame_timeline_ms"] for call in update.call_args_list] == (
        [max(1000, input_stall_s * 1000)] * burst_frames
    )
    fn, event = send.await_args_list[0].args
    assert fn == "EventSmartDetect"
    assert event["edgeType"] == "enter"
    assert now == 120.0 + input_stall_s + 20 * burst_frames
    assert event["clockWall"] == 120_250 + input_stall_s * 1000
    assert event["clockStream"] == (40_000 if with_relay else 30_000) + input_stall_s * 1000
    if input_stall_s:
        old, corrected = [call.kwargs["clock_epoch"] for call in update.call_args_list[:2]]
        assert corrected is not old
        events = [call.args[1] for call in send.await_args_list]
        assert [event["edgeType"] for event in events[:3]] == ["enter", "leave", "enter"]
        assert events[0]["descriptors"][0]["trackerID"] == events[2]["descriptors"][0]["trackerID"]


@pytest.mark.parametrize(("source", "last_tracked_wall_ms"), [
    ("frames", None), ("frames", 100_000), ("onvif_live", None), ("onvif_replay", None),
    ("frames_after_pause", None), ("frames_after_pause", 100_000), ("frames_after_pause", 121_000),
])
async def test_relay_fed_analyzer_stamps_queued_frames_at_their_recording_time(
    tmp_path, monkeypatch, source, last_tracked_wall_ms
):
    """Frames that queued during slow inference used to carry the time they were read."""
    onvif = source.startswith("onvif_")
    anchored = source == "frames_after_pause"
    svc, cam = _analyzer_camera(tmp_path, camera_motion_events="auto" if onvif else "off")
    svc.config.acceleration.ffmpeg_hwaccel = "none"
    svc.config.aiport.snapshot_max_width = 0
    cam.tracker.stationary_timeout_ms = 120_000
    svc._clock_offset_ms = 250
    now = 100.0
    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: now)
    monkeypatch.setattr(aiport, "time", clock)
    monkeypatch.setattr(aiport_flv, "time", clock)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", lambda self: None)
    if onvif:
        cam.motion_uses_relay_clock = True
        cam.motion_subscription = "subscribed"
        cam.motion_video = MotionVideoBuffer()
    replaying = source == "onvif_replay"
    cam.camera_motion_selected = replaying
    relay = cam.relay = svc._create_camera_relay(cam)
    relay._avc_sequence = b"\x17\x00" + bytes(8)
    # The cached GOP began two seconds before the analyzer joined at FLV time 50 s.
    relay._gop = [
        (ts_ms, aiport_flv.build_flv_tag(9, (b"\x17" if ts_ms == 48_000 else b"\x27") + b"\x01" + bytes(8), ts_ms))
        for ts_ms in (48_000, 49_000, 50_000)
    ]
    relay.last_stream_clock_ms, relay.last_wall_clock_ms = 50_000, 100_250
    if anchored:
        relay._gop_anchors.extend((ts, ts + 50_250) for ts, _ in relay._gop)
        relay.last_video_stream_clock_ms, relay.last_video_wall_clock_ms = 50_000, 100_250
    if replaying:
        for ts_ms, wire in relay._gop:
            cam.motion_video.append(relay._avc_sequence, wire, ts_ms == 48_000, ts_ms, ts_ms + 50_000)
    if last_tracked_wall_ms is not None:
        # A previous analyzer run already tracked this camera up to here.
        cam.tracker._last_frame_clocks = (last_tracked_wall_ms, 0, None)
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    image = Image.new("RGB", (320, 180), "black")
    image.paste("white", (32, 36, 96, 144))
    person_frame = BytesIO()
    image.save(person_frame, format="JPEG")
    frames = iter([_make_jpeg((0, 0, 0)), person_frame.getvalue()])

    async def next_frame(_size):
        frame = next(frames, b"")
        if not frame:
            svc._cameras.clear()
        return frame

    async def detect(_frame, **_kwargs):
        nonlocal now
        if now == 100.0:
            # The relay keeps receiving video during the 20-second baseline inference. Its clock
            # last moved with an audio tag that runs 400 ms ahead of the video.
            now += 20
            if anchored:
                # A five-second video pause shifts the live offset while the JPEG
                # we're about to analyze still comes from the pre-pause GOP.
                relay.last_video_stream_clock_ms, relay.last_video_wall_clock_ms = 65_000, 120_250
                relay.last_stream_clock_ms, relay.last_wall_clock_ms = 65_400, 120_250
                assert svc._camera_clocks(cam, now) == (120_250, 65_000)
            else:
                relay.last_stream_clock_ms, relay.last_wall_clock_ms = 70_400, 120_250
            for ts_ms in range(50_500, 65_001 if anchored else 70_001, 500):
                wire = aiport_flv.build_flv_tag(9, b"\x27\x01" + bytes(8), ts_ms, extended=replaying)
                if replaying:
                    cam.motion_video.append(relay._avc_sequence, wire, False, ts_ms, ts_ms + 50_000)
                else:
                    wall_ms = ts_ms + (55_250 if ts_ms >= 60_000 else 50_250) if anchored else None
                    relay._publish_local(9, wire, ts_ms, wall_ms=wall_ms)
            if onvif:
                cam.camera_motion_selected = True
                cam.motion_edges.append((True, 101_000))  # Still in the future of the queued frame.
            return []
        return [Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))]

    async def fake_exec(*args, **_kwargs):
        assert args[args.index("-i") + 1] == "pipe:0"
        stdin = SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock(), is_closing=lambda: False, transport=None)
        return SimpleNamespace(
            stdin=stdin, stdout=SimpleNamespace(read=next_frame), stderr=None,
            returncode=0, wait=AsyncMock(return_value=0),
        )

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    await svc._analyze_camera_loop(cam)

    fn, event = send.await_args_list[0].args
    assert (fn, event["edgeType"]) == ("EventSmartDetect", "enter")
    if replaying:
        # The last picture before the sample midpoint (49.5 s) had PTS 49 s.
        assert (event["clockWall"], event["clockStream"]) == (99_250, 49_000)
    elif anchored:
        expected = max(99_750, min(120_250, last_tracked_wall_ms or 0))
        assert (event["clockWall"], event["clockStream"]) == (expected, 49_500 + expected - 99_750)
    elif last_tracked_wall_ms is None:
        assert (event["clockWall"], event["clockStream"]) == (99_350, 49_500)
    else:
        assert (event["clockWall"], event["clockStream"]) == (100_000, 50_150)
    if onvif:
        assert list(cam.motion_edges) == [(True, 101_000)]
    # Only video that became available after the cached GOP counts toward lag.
    svc._cameras[cam.device_id] = cam
    assert svc.status()["pairedCameras"][0]["analyzerLagMs"] == (15_000 if anchored else 20_000)
    now += 300
    assert svc.status()["pairedCameras"][0]["analyzerLagMs"] == 0


def test_local_subscription_counts_queueing_only_after_video_reaches_it(monkeypatch):
    now = 100.0
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", lambda self: None)
    relay = aiport_flv.FlvStreamRelay(ffmpeg_path="ffmpeg", device_id="GATE", rtsp_url="rtsp://localhost/gate")
    relay._avc_sequence = b"\x17\x00" + bytes(8)
    relay._gop = [(ts_ms, aiport_flv.build_flv_tag(9, b"\x17\x01" + bytes(8), ts_ms)) for ts_ms in (8_000, 9_000, 10_000)]
    local = relay.subscribe_local()
    # The cached GOP was already two seconds old when the decoder joined.
    assert local.frame_timing(500, now) == (8_500, 0)
    now += 0.5
    relay._publish_local(9, aiport_flv.build_flv_tag(9, b"\x27\x01" + bytes(8), 10_500, extended=False), 10_500)
    now += 3
    assert local.frame_timing(2_500, now) == (10_500, 3_000)
    # After a 20-second gap, FFmpeg repeats frames for it only once video resumes.
    now += 17
    relay._publish_local(9, aiport_flv.build_flv_tag(9, b"\x27\x01" + bytes(8), 30_500, extended=False), 30_500)
    assert local.frame_timing(5_000, now) == (13_000, 0)
    # A frame that arrived before the gap has waited all along.
    assert local.frame_timing(2_500, now) == (10_500, 20_000)


def test_motion_replay_excludes_sleep_and_gaps_from_analyzer_lag(monkeypatch):
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(monotonic=lambda: 100.0))
    video = MotionVideoBuffer()

    def append(ts_ms, *, key=False):
        data = bytes([0x17 if key else 0x27, 1]) + bytes(8)
        video.append(b"config", build_flv_tag(9, data, ts_ms), key, ts_ms, 80_000 + ts_ms)

    append(8_000, key=True)
    append(9_000)
    append(10_000)
    replay = video.replay(88_000, detect_fps=1)
    # These frames were available ten seconds before the alarm woke the decoder.
    assert replay.frame_timing(0, 100_000) == (8_000, 0)
    append(22_000)  # FFmpeg can fill the gap from 10 s to 22 s only when video resumes.
    assert replay.frame_timing(1, 102_000) == (9_000, 2_000)
    assert replay.frame_timing(5, 102_000) == (10_000, 0)
    assert replay.frame_timing(6, 105_000) == (10_000, 3_000)


def test_motion_replay_lag_keeps_the_first_gap_when_a_second_arrives(monkeypatch):
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(monotonic=lambda: 0.0))
    video = MotionVideoBuffer()
    video.append(b"config", build_flv_tag(9, b"\x17\x01" + bytes(8), 0), True, 0, 0)
    replay = video.replay(0, detect_fps=1)
    for ts in (1000, 9000, 9100, 10_600):
        video.append(b"config", build_flv_tag(9, b"\x27\x01" + bytes(8), ts), False, ts, ts)
    # FFmpeg repeats the 1 s picture for the 2 s sample when the next picture arrives at 9 s.
    assert replay.frame_timing(2, 10_600) == (1000, 1600)


@pytest.mark.parametrize(("fps", "boundary", "slot", "expected"), [
    (4.1, 15000, 61, 14999),
    (4.09999999, 15000, 61, 15000),
    (4.10000001, 15000, 61, 14999),
    (2500 / 1001, 1001, 2, 1000),
])
def test_motion_replay_rounds_half_samples_like_ffmpeg(fps, boundary, slot, expected):
    video = MotionVideoBuffer()
    for ts in (0, boundary - 1, boundary, boundary + 1):
        body = b"\x17\x01\0\0\0" + _avcc_nalus(b"\x65")
        video.append(b"config", build_flv_tag(9, body, ts), ts == 0, ts, ts)
    replay = video.replay(0, detect_fps=fps)
    assert replay.frame_timing(slot, boundary + 1)[0] == expected


@pytest.mark.parametrize("length_size", [1, 2, 3, 4])
def test_motion_replay_keeps_parameter_sets_without_treating_them_as_pictures(length_size):
    config = bytes.fromhex("17000000000142001e") + bytes([0xFC | (length_size - 1)])
    video = MotionVideoBuffer()
    for ts, nals in [(0, (b"\x65",)), (1000, (b"\x06", b"\x41")), (1100, (b"\x67", b"\x68", b"\x0c"))]:
        # Some muxers mark even the tag containing only parameter sets and filler as a keyframe.
        payload = b"\x17\x01\0\0\0" + _avcc_nalus(*nals, length_size=length_size)
        video.append(config, build_flv_tag(9, payload, ts), ts != 1000, ts, ts)
    replay = video.replay(1100, detect_fps=1)
    assert replay.first.stream_ms == 0
    assert replay.frame_timing(1, 1200)[0] == 1000
    assert video._packets[-1].wire == build_flv_tag(9, payload, 1100)


async def test_replay_feeder_resumes_when_decoder_consumes_timestamps(monkeypatch):
    monkeypatch.setattr(aiport_flv, "MAX_PENDING_FRAMES", 3)
    video = MotionVideoBuffer()
    for ts in range(0, 6000, 1000):
        body = bytes([0x17 if ts == 0 else 0x27, 1]) + bytes(8)
        video.append(b"config", build_flv_tag(9, body, ts), ts == 0, ts, ts)
    replay = video.replay(0, detect_fps=1)
    sent = asyncio.Queue()

    def write(wire):
        if wire[0] == 9:
            sent.put_nowait(int.from_bytes(wire[4:7], "big"))

    writer = SimpleNamespace(write=write, drain=AsyncMock(), close=Mock())
    task = asyncio.create_task(replay.feed(writer))
    try:
        async with asyncio.timeout(2):
            assert [await sent.get() for _ in range(3)] == [0, 1000, 2000]
            assert sent.empty()
            assert replay.frame_timing(0, 1000)[0] == 0
            assert await sent.get() == 3000
    finally:
        video.reset()
        await asyncio.wait_for(task, timeout=2)
    writer.close.assert_called_once()


def test_analyzer_lag_is_the_longest_wait_in_the_last_five_minutes():
    cam = PairedCameraState(device_id="GATE", stream_url="rtsp://localhost/gate")
    cam.record_analyzer_lag(18_000, 0.0)
    cam.record_analyzer_lag(12_000, 299.0)
    cam.record_analyzer_lag(3_000, 299.5)
    assert cam.recent_analyzer_lag_ms(299.5) == 18_000
    assert cam.recent_analyzer_lag_ms(300.0) == 12_000
    assert cam.recent_analyzer_lag_ms(599.0) == 3_000
    assert cam.recent_analyzer_lag_ms(599.5) == 0
    cam.record_analyzer_lag(20_000, 600.0)
    assert list(cam.analyzer_lags) == [(600.0, 20_000)]


def _analyzer_stream_process():
    return SimpleNamespace(
        stdin=SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock(), is_closing=lambda: False, transport=None),
        stdout=asyncio.StreamReader(), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )


@pytest.mark.parametrize(
    ("release_at", "processed_indices", "invalid_pts", "cached_seconds", "relay_jump", "expected_lag"),
    [
        pytest.param(102.5, [0, 1, 2, 3, 4], None, 0, False, 1250, id="short-burst"),
        pytest.param(102.5, [0, 1, 3, 4], 11_000, 0, False, 750, id="calibration-gap"),
        pytest.param(104.25, [0, 1, 4], 12_000, 0, False, 2250, id="newest-frame-fallback"),
        pytest.param(104.25, [0, 1, 4], None, 0, False, 2250, id="stale-backlog"),
        pytest.param(102.5, [0, 1, 2, 3, 4], None, 5, False, 2500, id="cached-gop"),
        pytest.param(103.0, [0, 1, 2, 3, 4], None, 0, True, 1750, id="relay-jump"),
    ],
)
async def test_live_analyzer_keeps_snapshot_and_pts_alignment(
    tmp_path, monkeypatch, release_at, processed_indices, invalid_pts, cached_seconds, relay_jump, expected_lag,
):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.enabled = False
    svc.config.aiport.camera_clock = "ALL"
    svc.config.aiport.detect_fps = 2
    now = 100.0 + cached_seconds
    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: now)
    monkeypatch.setattr(aiport, "time", clock)
    monkeypatch.setattr(aiport_flv, "time", clock)
    relay = cam.relay = svc._create_camera_relay(cam)
    monkeypatch.setattr(relay, "start", lambda: None)
    local = relay.subscribe_local()
    local.first_ts_ms = 10_000
    local.record_wall_anchor(10_000, 100_000)
    local.late_until_ms = 10_000 + cached_seconds * 1000
    local.mark_live(local.late_until_ms, wall_ms=100_000 + cached_seconds * 1000)
    timing = Mock(wraps=local.frame_timing)
    monkeypatch.setattr(local, "frame_timing", timing)
    monkeypatch.setattr(relay, "subscribe_local", lambda: local)

    pts_clock = aiport.CameraClock()
    media_clock = local.camera_clock = aiport.CameraClock()
    for pts in (9_000, 9_500, 10_000):
        prft = struct.pack(">IIQQ", 1 << 24, 1, ((2_208_988_800 + 100) << 32) + (pts << 32) // 1000, pts * 90)
        media_clock.observe(prft, 90_000 + pts)
    if invalid_pts is not None:
        # Split a calibrated PTS interval around a gap, with a new epoch after it.
        origin_ms, epoch = media_clock._calibration_for_pts(invalid_pts)
        media_clock.calibration_history.append((9_000, invalid_pts, origin_ms, epoch))
        media_clock.calibration_pts_ms = invalid_pts + 500
        media_clock.epoch = object()
    monkeypatch.setattr(aiport, "CameraClock", lambda: pts_clock)

    proc = _analyzer_stream_process()
    proc.stderr = asyncio.StreamReader()
    proc.wait.side_effect = svc._cameras.clear
    writer = None
    started = asyncio.Event()
    baseline = asyncio.Event()
    busy = asyncio.Event()
    release = asyncio.Event()
    visited = []
    small = [_make_jpeg((x * 50, 0, 0)) for x in range(5)]
    large = [_encode_jpeg(Image.new("RGB", (1280, 720), (x * 50, 0, 0))) for x in range(5)]

    async def launch(*args, **kwargs):
        nonlocal writer
        assert args[args.index("-i") + 1] == "pipe:0"
        writer = os.dup(kwargs["pass_fds"][0])
        started.set()
        return proc

    async def detect(frame, **_kwargs):
        visited.append(frame)
        if frame == small[0]:
            baseline.set()
            return []
        if frame == small[1]:
            busy.set()
            await release.wait()
        return [Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))]

    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(
        aiport, "MotionGate",
        lambda **_kwargs: SimpleNamespace(
            has_motion=lambda _: True, box_has_motion=lambda _: True, box_has_foreground=lambda _: True,
            scene_transition=False,
        ),
    )
    monkeypatch.setattr(cam.tracker, "update", update)
    monkeypatch.setattr(svc.detector, "detect", detect)
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        async with asyncio.timeout(5):
            await started.wait()
            await asyncio.to_thread(os.write, writer, large[0])
            proc.stderr.feed_data(b"keystone_frame 20 1/2\n")
            proc.stdout.feed_data(small[0])
            await baseline.wait()

            now = 100.5 + cached_seconds
            proc.stderr.feed_data(b"keystone_frame 21 1/2\n")
            proc.stdout.feed_data(small[1])
            await busy.wait()
            # Inference is still on frame 2 when three frames arrive together.
            if relay_jump:
                now = 101.0
                local.mark_live(11_000, wall_ms=101_000)
                now = 102.0
                local.mark_live(12_000, wall_ms=102_000)
            now = 102.0 + cached_seconds
            proc.stdout.feed_data(small[2][:2])
            await asyncio.sleep(0)
            proc.stdout.feed_data(small[2][2:] + small[3] + small[4])
            snapshots = cam.snapshot_frames
            for image in large[1:]:
                await asyncio.to_thread(os.write, writer, image)
            assert await snapshots.frame(5) == large[4]
            assert snapshots._frames == dict(enumerate(large[1:], start=2))
            assert cam.frames_dropped == 0

            now = release_at + cached_seconds
            if relay_jump:
                local.mark_live(18_300, wall_ms=103_000)
            release.set()
            # Deliberately let the JPEG consumer reach the PTS queue before
            # the corresponding lines become available on stderr.
            await asyncio.sleep(0)
            proc.stderr.feed_data(b"keystone_frame 22 1/2\nkeystone_frame 23 1/2\nkeystone_frame 24 1/2\n")
            proc.stderr.feed_eof()
            proc.stdout.feed_eof()
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if writer is not None:
            os.close(writer)

    assert visited == [small[i] for i in processed_indices]
    assert [call.args for call in timing.call_args_list] == [
        (250 + 500 * i, arrived_at + cached_seconds)
        for i, arrived_at in enumerate((100.0, 100.5, 102.0, 102.0, 102.0))
    ]
    assert pts_clock.frame_times.empty() and not pts_clock.failed
    assert [call.args[1] for call in update.call_args_list] == [large[i] for i in processed_indices[1:]]
    assert [call.kwargs["wall_ms"] for call in update.call_args_list] == [
        100_000 + 500 * i for i in processed_indices[1:]
    ]
    edges = [
        call.args[1]["edgeType"] for call in send.await_args_list
        if call.args[0] == "EventSmartDetect" and call.args[1]["edgeType"] != "moving"
    ]
    assert edges == (["enter", "leave", "enter"] if invalid_pts is not None else ["enter"])
    drops = len(small) - len(processed_indices)
    svc._cameras[cam.device_id] = cam
    status = svc.status()["pairedCameras"][0]
    assert status["analyzerDroppedRecent"] == drops
    assert status["analyzerLagMs"] == expected_lag
    now += 300.0
    status = svc.status()["pairedCameras"][0]
    assert (status["framesAnalyzed"], status["framesDropped"], status["analyzerDroppedRecent"]) == (
        len(processed_indices), drops, 0,
    )


@pytest.mark.parametrize(
    ("detect_fps", "chunk_sizes"), [(2, [5]), (2, [8]), (2, [5, 3]), (24, [35])],
    ids=["sample-limit", "large-single-read", "split-reads", "absolute-frame-limit"],
)
async def test_live_analyzer_skips_to_newest_after_an_oversized_burst(detect_fps, chunk_sizes):
    stream = asyncio.StreamReader()
    dropped = Mock()
    camera_clock = SimpleNamespace(calibrated=True, failed=False)
    reader = aiport._AnalyzerFrameReader(
        stream, lambda _: (0, 0, 0), dropped, camera_clock=camera_clock, detect_fps=detect_fps,
    )
    try:
        jpeg = _make_jpeg()
        for chunk_size in chunk_sizes:
            stream.feed_data(jpeg * chunk_size)
            await asyncio.sleep(0)
        newest = sum(chunk_sizes)
        assert (await reader.next_frame()).frame_index == newest
        assert [call.args[0] for call in dropped.call_args_list] == list(range(2, newest + 1))

        stream.feed_data(jpeg * 2)
        stream.feed_eof()
        assert (await reader.next_frame()).frame_index == newest + 1
        assert (await reader.next_frame()).frame_index == newest + 2
        assert await reader.next_frame() is None
    finally:
        await reader.close()


@pytest.mark.parametrize("clock_fails", ["pts", "media"])
async def test_live_analyzer_skips_to_newest_when_camera_clock_stops_working(clock_fails):
    stream = asyncio.StreamReader()
    dropped = Mock()
    pts_clock = SimpleNamespace(calibrated=False, failed=False)
    media_clock = SimpleNamespace(calibrated=True)
    local = SimpleNamespace(camera_clock=media_clock, overflowed=False, frame_timing=lambda *_: None)
    reader = aiport._AnalyzerFrameReader(
        stream, lambda _: (0, 0, 0), dropped, local=local, camera_clock=pts_clock, detect_fps=2,
    )
    try:
        stream.feed_data(_make_jpeg() * 3)
        await asyncio.sleep(0)
        dropped.assert_not_called()
        if clock_fails == "pts":
            pts_clock.failed = True
        else:
            media_clock.calibrated = False
        stream.feed_eof()
        assert (await reader.next_frame()).frame_index == 3
        assert await reader.next_frame() is None
        assert [call.args[0] for call in dropped.call_args_list] == [2, 3]
    finally:
        await reader.close()


@pytest.mark.parametrize("while_busy", [False, True])
async def test_live_analyzer_reconnects_on_local_overflow_without_draining_frames(tmp_path, monkeypatch, while_busy):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.enabled = False
    svc.config.aiport.snapshot_max_width = 0
    relay = cam.relay = svc._create_camera_relay(cam)
    monkeypatch.setattr(relay, "start", lambda: None)
    monkeypatch.setattr(aiport_flv, "_LOCAL_QUEUE_BYTES", 32)
    proc = _analyzer_stream_process()
    restarted = _analyzer_stream_process()
    restarted.stdout.feed_eof()
    restarted.wait.side_effect = svc._cameras.clear
    warning = Mock()
    monkeypatch.setattr(svc, "_warn_analyzer_overflow", warning)
    launches = asyncio.Queue()
    busy = asyncio.Event()
    release = asyncio.Event()

    async def launch(*_args, **_kwargs):
        launches.put_nowait(next(iter(relay._local_subscribers)))
        return restarted if warning.called else proc

    async def detect(_frame, **_kwargs):
        busy.set()
        await release.wait()
        return []

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        async with asyncio.timeout(5):
            local = await launches.get()
            if while_busy:
                proc.stdout.feed_data(_make_jpeg())
                await busy.wait()
                proc.stdout.feed_data(_make_jpeg("blue") * 2)
                await asyncio.sleep(0)  # Leave a complete JPEG in the mailbox.
                assert cam.frames_dropped == 1
            local.push(bytes(33))
            assert local.overflowed
            release.set()
            # The first sampler never sends EOF. Overflow itself wakes the reader.
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    warning.assert_called_once_with(cam)
    assert cam.frames_analyzed == int(while_busy)
    assert not launches.empty()


def test_direct_stream_lag_tracker_uses_a_rolling_minimum():
    lag = aiport._DirectStreamLagTracker(window_ms=5000)
    assert lag.observe(0, 10_000) == 0
    assert lag.observe(1000, 12_000) == 1000
    assert lag.observe(2000, 14_999) == 2999
    assert lag.observe(3000, 15_000) == 1000  # The first minimum expires here.
    assert lag.observe(4000, 15_000) == 0  # A lower offset replaces the older minima.


@pytest.mark.parametrize("camera_clock_enabled", [False, True])
async def test_direct_rtsp_backdates_detection_and_restarts_lagging_decoder(
    tmp_path, monkeypatch, camera_clock_enabled,
):
    svc, cam = _analyzer_camera(tmp_path)
    svc._started_at = 90.0
    svc.config.aiport.detect_fps = 1
    svc.config.aiport.snapshot_max_width = 0
    if camera_clock_enabled:
        svc.config.aiport.camera_clock = "ALL"
    cam.relay = svc._create_camera_relay(cam)
    cam.relay.avc_incompatible = True  # H.265 without relay re-encoding.
    empty, person = _person_entry_frames()
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    hwaccel = AsyncMock(return_value=("videotoolbox", None))
    monkeypatch.setattr(svc, "_analyzer_hwaccel", hwaccel)
    warn = Mock()
    monkeypatch.setattr(svc, "_warn_analyzer_overflow", warn)
    launches = asyncio.Queue()
    detections = asyncio.Queue()
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)

    async def launch(*args, **kwargs):
        assert kwargs["stdin"] is None
        assert args[args.index("-i") + 1] == cam.stream_url
        i = args.index("-rtsp_transport")
        assert args[i:i + 6] == (
            "-rtsp_transport", "tcp", "-probesize", "1000000", "-analyzeduration", "2000000",
        )
        assert "-fflags" not in args
        assert args[args.index("-hwaccel") + 1] == "videotoolbox"
        proc = _analyzer_stream_process()
        if camera_clock_enabled:
            proc.stderr = asyncio.StreamReader()
        proc.wait.side_effect = svc._cameras.clear
        launches.put_nowait(proc)
        return proc

    async def detect(frame, **_kwargs):
        detections.put_nowait(frame)
        return [Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))] if frame == person else []

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        async with asyncio.timeout(5):
            first = await launches.get()
            if camera_clock_enabled:
                first.stderr.feed_data(b"keystone_frame 0 1/1\n")
            first.stdout.feed_data(empty)
            assert await detections.get() == empty
            now = 105.0
            if camera_clock_enabled:
                first.stderr.feed_data(b"keystone_frame 1 1/1\n")
            first.stdout.feed_data(person)
            assert await detections.get() == person
            assert svc.status()["pairedCameras"][0]["analyzerLagMs"] == 4000
            fn, event = send.await_args_list[0].args
            assert (fn, event["clockWall"], event["clockStream"]) == ("EventSmartDetect", 101_000, 11_000)

            now = 112.0
            if camera_clock_enabled:
                first.stderr.feed_data(b"keystone_frame 2 1/1\n")
                first.stderr.feed_eof()
            first.stdout.feed_data(person)
            second = await launches.get()
            warn.assert_called_once_with(cam)
            assert svc.status()["pairedCameras"][0]["analyzerLagMs"] == aiport.DIRECT_RTSP_MAX_LAG_MS
            assert cam.frames_analyzed == 2 and detections.empty()
            now = 113.0
            if camera_clock_enabled:
                second.stderr.feed_data(b"keystone_frame 0 1/1\n")
            second.stdout.feed_data(person)
            assert await detections.get() == person
            second.stdout.feed_eof()
            if camera_clock_enabled:
                second.stderr.feed_eof()
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not cam.hwaccel_disabled and hwaccel.await_count == 2
    assert cam.frames_analyzed == 3


async def test_analyzer_overflow_warning_is_rate_limited(tmp_path, monkeypatch, caplog):
    _svc, cam = _analyzer_camera(tmp_path)
    times = iter([100.0, 699.0, 700.0])
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: next(times)))
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        for _ in range(3):
            AiPortService._warn_analyzer_overflow(cam)
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 2
    assert warnings[0].startswith("AI Port analysis for GATE fell behind live video, so Keystone dropped")


@pytest.mark.parametrize(
    ("object_type", "has_snapshot"),
    [
        pytest.param("person", True, id="person"),
        pytest.param("person", False, id="person-missing-snapshot"),
        pytest.param("vehicle", True, id="vehicle"),
        pytest.param("licensePlate", True, id="licensePlate"),
    ],
)
async def test_analyzer_tracks_snapshot_resolution_frames(tmp_path, monkeypatch, object_type, has_snapshot):
    lpr = SimpleNamespace(ready=True)
    svc, cam = _analyzer_camera(tmp_path, lpr)
    cam.enabled_types.update({"face", "licensePlate"})
    svc.config.faces.enabled = True
    face_scan = Mock(return_value=[])
    svc.face_recognizer = SimpleNamespace(ready=True, detect_faces_in_frame=face_scan)
    svc.config.acceleration.ffmpeg_hwaccel = "none"
    monkeypatch.setattr(svc, "_send_msg", AsyncMock(return_value=True))
    run_lpr = AsyncMock()
    plate = PlateDetection("ABC123", 0.95, 0.95, (0.1, 0.2, 0.2, 0.8), (100, 200, 100, 600))
    standalone = AsyncMock(return_value=[plate] if object_type == "licensePlate" else [])
    monkeypatch.setattr(svc, "_run_lpr", run_lpr)
    monkeypatch.setattr(svc, "_scan_plates", standalone)
    snapshot_indexes = []
    frame_at = aiport.AnalyzerSnapshotFrames.frame

    async def snapshot_at(self, index):
        snapshot_indexes.append(index)
        return await frame_at(self, index)

    monkeypatch.setattr(aiport.AnalyzerSnapshotFrames, "frame", snapshot_at)
    small = [_make_jpeg((0, 0, 0)), _make_jpeg((255, 255, 255))]
    big = []
    for color in ("black", "white"):
        buf = BytesIO()
        Image.new("RGB", (1280, 720), color).save(buf, format="JPEG")
        big.append(buf.getvalue())
    frames = iter(zip(small, [big[0], big[1] if has_snapshot else None], strict=True))
    writer = None

    async def next_frame(_size):
        nonlocal writer
        item = next(frames, None)
        if item is None:
            svc._cameras.clear()
            return b""
        frame, snapshot = item
        if snapshot is None:
            os.close(writer)
            writer = None
        else:
            # A full-size JPEG can exceed the OS pipe capacity. FFmpeg normally writes
            # in a separate process while the event loop drains its snapshot output.
            await asyncio.to_thread(os.write, writer, snapshot)
        return frame

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame), stderr=None, returncode=0, wait=AsyncMock(return_value=0)
    )

    async def fake_exec(*args, **kwargs):
        nonlocal writer
        (fd,) = kwargs["pass_fds"]
        assert f"pipe:{fd}" in args
        writer = os.dup(fd)  # the analyzer closes its own copy once ffmpeg has started
        return proc

    async def detect(_frame, **_kwargs):
        if object_type == "licensePlate":
            return []
        return [Detection(object_type, 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))]

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "update", update)
    try:
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)
    finally:
        if writer is not None:
            os.close(writer)
    # The first frame only seeds the baseline. Use its successor's same-index snapshot if present.
    expected_frame = big[1] if has_snapshot else small[1]
    assert [call.args[1] for call in update.call_args_list] == [expected_frame]
    assert snapshot_indexes == [2]
    if object_type == "person":
        face_scan.assert_called_once()
        face_frame, regions = face_scan.call_args.args
        assert face_frame == expected_frame
        assert regions == [pytest.approx((0.06, 0.14, 0.34, 0.56))]
    else:
        face_scan.assert_not_called()
    if object_type == "vehicle":
        run_lpr.assert_awaited_once_with(cam, big[1], cam.tracker.last_frame_wall_ms)
        standalone.assert_not_awaited()
    elif object_type == "licensePlate":
        standalone.assert_awaited_once_with(cam, big[1], cam.tracker.last_frame_wall_ms, [])
        run_lpr.assert_not_awaited()
    assert cam.latest_frame_at > 0 and cam.snapshot_frames is None


async def test_sinkless_camera_relay_requests_audio_when_vad_starts(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.audio_vad_enabled = True
    cam.ui_source = {"ip": "192.0.2.10", "port": 7447, "uri": "stream"}
    relay = cam.relay = svc._create_camera_relay(cam)
    assert not relay.active_channels and not relay._should_transcode_audio()
    proc = SimpleNamespace(returncode=None, terminate=Mock())
    relay._proc = proc
    relay._stopped = False
    monkeypatch.setattr(svc, "_audio_vad_camera_loop", lambda _: asyncio.Event().wait())
    try:
        cam.enabled_audio_types.add("alrmSpeak")
        await svc._sync_audio_vad(cam)
        assert relay._should_transcode_audio()
        proc.terminate.assert_called_once()
        assert cam.audio_vad_task is not None

        cam.enabled_audio_types.clear()
        await svc._sync_audio_vad(cam)
        assert not relay._should_transcode_audio() and cam.audio_vad_task is None
        proc.terminate.assert_called_once()
    finally:
        await svc._stop_audio_vad(cam)


async def test_audio_vad_retries_immediately_on_planned_relay_audio_upgrade(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.audio_vad_enabled = True
    svc.config.aiport.audio_alarms_enabled = False
    cam.enabled_audio_types.add("alrmSpeak")
    cam.audio_tracker = svc._new_audio_tracker(cam)
    relay = cam.relay = svc._create_camera_relay(cam)
    monkeypatch.setattr(relay, "start", lambda: None)
    svc.audio_vad = SimpleNamespace(ready=True, prepare=AsyncMock(return_value=None))
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def record_sleep(delay):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    launches = 0

    async def fake_exec(*_args, **_kwargs):
        nonlocal launches
        launches += 1
        stdout = asyncio.StreamReader()
        stdin = SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock(), is_closing=lambda: False)
        proc = SimpleNamespace(
            stdin=stdin, stdout=stdout, stderr=None, returncode=0,
            terminate=Mock(), kill=Mock(), wait=AsyncMock(return_value=0),
        )
        if launches == 1:
            # Planned audio upgrade closes the video-only subscription before any PCM arrives.
            relay._reset_local_media(audio_upgraded=True)
            stdout.feed_eof()
        else:
            cam.enabled_audio_types.clear()
            stdout.feed_eof()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    await asyncio.wait_for(svc._audio_vad_camera_loop(cam), timeout=3)
    assert launches == 2
    assert sleeps == []


def test_audio_clocks_keep_relay_clock_under_av_skew(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    relay = cam.relay = svc._create_camera_relay(cam)
    relay.last_wall_clock_ms, relay.last_stream_clock_ms = 110_750, 8_000
    relay.last_video_wall_clock_ms, relay.last_video_stream_clock_ms = 110_500, 10_500
    monkeypatch.setattr(aiport.time, "monotonic", lambda: 110.75)
    monkeypatch.setattr(aiport_flv.time, "time", lambda: 110.75)

    assert svc._audio_clocks(cam) == (110_750, 8_000, 110_750)
    assert svc._motion_clocks(cam, 110.75) == (110_750, 10_750, 110_750)


@pytest.mark.parametrize("enabled", [False, True])
async def test_analyzer_motion_only_lpr_emits_plate_and_throttles(tmp_path, monkeypatch, enabled):
    plate = PlateDetection(
        "ABC123", 0.93, 0.95, (0, 0.4, 0.2, 0.5), (0, 400, 200, 100), candidates=[("ABC123", 0.93)]
    )
    reads = AsyncMock(side_effect=[[plate], []])
    svc, cam = _analyzer_camera(tmp_path, SimpleNamespace(ready=True, detect_plates_in_frame=reads))
    svc._handle_smart_detect_settings(
        {"deviceID": cam.device_id, "objectTypes": ["licensePlate"] if enabled else []}
    )
    send = AsyncMock()
    monkeypatch.setattr(svc, "_send_msg", send)
    now = 100
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    # Baseline, moving edge (plate), more motion within cooldown, motion after cooldown,
    # then a static frame late enough to close the event but never eligible for a scan.
    frames = iter([(100, "black"), (101, "red"), (102, "green"), (104, "blue"), (109, "blue")])

    async def next_frame(_size):
        nonlocal now
        item = next(frames, None)
        if item is None:
            svc._cameras.clear()
            return b""
        now, color = item
        return _make_jpeg(color)

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame),
        stderr=None,
        returncode=0,
        wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    await svc._analyze_camera_loop(cam)
    assert reads.await_count == (2 if enabled else 0)
    if enabled:
        assert [call.kwargs["timestamp_ms"] for call in reads.await_args_list] == [101000, 104000]
        assert all(call.args[1] is None for call in reads.await_args_list)
        events = [call.args[1] for call in send.await_args_list]
        assert events[0]["descriptors"][0]["objectType"] == "licensePlate"
        assert events[0]["descriptors"][0]["name"] == "ABC123"
        assert events[-1]["edgeType"] == "leave"
        (snapshot,) = events[-1]["smartDetectSnapshots"]
        assert snapshot["smartDetectSnapshotName"] == "ABC123"
        attrs = events[-1]["trackerIDAttrMap"][str(snapshot["trackerID"])]
        assert attrs["matchedName"] == "ABC123" and attrs["objectType"] == "licensePlate"
        assert cam.plates_recognized == 1
    else:
        send.assert_not_awaited()


def _max_snapshot_request(cam):
    return {"deviceID": cam.device_id, "quality": "max", "what": "snapshot", "uri": "https://localhost/u"}


@pytest.mark.parametrize("camera_width", [1920, 3840])
async def test_max_snapshot_uses_live_analyzer_frame_when_it_is_source_resolution(
    tmp_path, monkeypatch, camera_width
):
    svc, cam = _analyzer_camera(tmp_path)
    cam.width = camera_width  # the analyzer's snapshot output is capped at snapshot_max_width (1920)
    cam.latest_frame = _make_jpeg("red")
    cam.latest_frame_at = aiport.time.monotonic()
    cam.snapshot_frames = SimpleNamespace(latest=_make_jpeg("blue"))
    proc = SimpleNamespace(communicate=AsyncMock(return_value=(b"", b"timed out")), returncode=1)
    launch = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)
    assert (await svc._handle_get_request(_max_snapshot_request(cam)))["statusCode"] == 200
    # A wider camera tries a source-resolution capture first, then falls back to the larger live frame.
    assert launch.await_count == (camera_width > 1920)
    assert upload.await_args.args[1] == cam.snapshot_frames.latest


@pytest.mark.parametrize("analyzer_live", [False, True])
async def test_max_snapshot_failed_capture_logs_cause_and_uploads_only_a_live_frame(
    tmp_path, monkeypatch, caplog, analyzer_live
):
    import logging

    svc, cam = _analyzer_camera(tmp_path)
    cam.stream_url = "rtsp://admin:hunter2@192.0.2.7:554/stream1"
    cam.latest_frame = _make_jpeg()  # no snapshot_max_width twin, so max needs its own capture
    cam.latest_frame_at = aiport.time.monotonic() - (1 if analyzer_live else 60)
    stderr = f"[rtsp @ 0x1] method DESCRIBE failed: 453 Not Enough Bandwidth\n{cam.stream_url}: Server returned 4XX\n"
    proc = SimpleNamespace(
        communicate=AsyncMock(return_value=(b"partial JPEG", stderr.encode())), returncode=1
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        reply = await svc._handle_get_request(_max_snapshot_request(cam))
    assert "ffmpeg exit 1" in caplog.text and "453 Not Enough Bandwidth" in caplog.text
    assert "hunter2" not in caplog.text and "stream1" not in caplog.text
    if analyzer_live:
        assert reply["statusCode"] == 200
        assert upload.await_args.args[1] == cam.latest_frame
    else:
        # A stalled analyzer's last frame is an old scene, not a snapshot.
        assert reply["statusCode"] == 404
        upload.assert_not_awaited()
        assert "GetRequest miss (what=snapshot quality=max" in caplog.text


async def test_get_request_smart_detect_zone_snapshot_fallback_and_uri_matching(
    tmp_path, monkeypatch
):
    from keystone.aiport import PairedCameraState

    svc, cam1 = _analyzer_camera(tmp_path)
    cam1.latest_frame = _make_jpeg("red")
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)

    # Single paired camera + generic URI falls back unambiguously to that camera's latest_frame
    reply = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/zone-snapshot",
        }
    )
    assert reply["statusCode"] == 200
    assert upload.await_args.args[1] == cam1.latest_frame

    # With multiple paired cameras, a generic URI is ambiguous and must return 404 (not guess)
    cam2 = PairedCameraState(device_id="AABBCCDDEEFF", stream_url="rtsp://127.0.0.1/s2")
    svc._cameras[cam2.device_id] = cam2
    upload.reset_mock()
    ambiguous = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/zone-snapshot",
        }
    )
    assert ambiguous["statusCode"] == 404
    upload.assert_not_awaited()

    # URI naming an unpaired/unknown camera returns 404 instead of serving another camera's frame
    unpaired = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/camera/DEADBEEFCAFE/snapshot",
        }
    )
    assert unpaired["statusCode"] == 404
    upload.assert_not_awaited()

    # URI naming paired cam2 (which has no frame yet) returns 404 instead of leaking cam1's frame
    miss = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/camera/aabbccddeeff/snapshot",
        }
    )
    assert miss["statusCode"] == 404
    upload.assert_not_awaited()

    # Once cam2 has a frame, URI matching selects cam2 specifically over cam1
    cam2.latest_frame = _make_jpeg("blue")
    hit = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/camera/aabbccddeeff/snapshot",
        }
    )
    assert hit["statusCode"] == 200
    assert upload.await_args.args[1] == cam2.latest_frame


async def _start_discard_ingest_server() -> tuple[asyncio.Server, int]:
    async def _discard(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while await reader.read(8192):
                pass
        finally:
            writer.close()

    server = await asyncio.start_server(_discard, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def test_flv_relay_stop_logs_no_warning_and_keeps_error_clean(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    import logging

    from keystone.aiport_flv import FlvStreamRelay, build_flv_tag

    avc_seq = bytes.fromhex("170000000001640028ffe100046764002801000468ee06e0")
    keyframe = b"\x17\x01\x00\x00\x00\x00\x00\x00\x04\x65\x88\x84\x21"
    fake_ffmpeg = tmp_path / "fake_stop_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import sys, time",
                f"avc = {build_flv_tag(0x09, avc_seq, 0, extended=False)!r}",
                f"kf = {build_flv_tag(0x09, keyframe, 100, extended=False)!r}",
                "out = sys.stdout.buffer",
                "out.write(b'FLV\\x01\\x01\\x00\\x00\\x00\\x09\\x00\\x00\\x00\\x00' + avc + kf)",
                "out.flush()",
                "time.sleep(30)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    server, port = await _start_discard_ingest_server()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_STOP",
        rtsp_url="rtsp://127.0.0.1/s",
        destination=f"tcp://127.0.0.1:{port}",
        stream_name="STOP_0",
        include_audio=False,
    )
    try:
        with caplog.at_level(logging.WARNING, logger="keystone.aiport_flv"):
            relay.start()
            for _ in range(60):
                if relay._stream_established:
                    break
                await asyncio.sleep(0.05)
            assert relay._stream_established is True
            caplog.clear()
            await relay.stop()

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert relay.last_error is None
        assert relay.restarts == 0
    finally:
        server.close()
        await server.wait_closed()


async def test_flv_relay_resets_backoff_throttles_outage_and_captures_redacted_stderr(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging

    import keystone.aiport_flv as flv_mod
    from keystone.aiport_flv import FlvStreamRelay

    relay = FlvStreamRelay(
        ffmpeg_path="/usr/bin/ffmpeg",
        device_id="CAM_OUTAGE",
        rtsp_url="rtsp://user:secret@192.0.2.10/stream",
        destination="tcp://127.0.0.1:7550",
        stream_name="OUTAGE_0",
        include_audio=False,
    )

    sleeps: list[float] = []
    now = 1000.0
    monkeypatch.setattr(flv_mod.time, "monotonic", lambda: now)

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        sleeps.append(delay)
        now += delay
        if len(sleeps) >= 6:
            relay._stopped = True

    monkeypatch.setattr(flv_mod.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(flv_mod, "_OUTAGE_WARN_INTERVAL_SECONDS", 20.0)

    attempt = 0

    async def fake_stream_once() -> None:
        nonlocal attempt
        attempt += 1
        if attempt <= 3:
            # Repeated identical errors with changing ffmpeg pointer addresses and credentials
            relay._last_stderr = flv_mod.redact_credentials(
                f"[rtsp @ 0x55a{attempt:04x}] Connection refused rtsp://user:secret@192.0.2.10/stream"
            )
            raise asyncio.IncompleteReadError(b"", 13)
        if attempt == 4:
            # Outage exceeds _OUTAGE_WARN_INTERVAL_SECONDS -> triggers periodic summary warning
            nonlocal now
            now += 25.0
            relay._last_stderr = flv_mod.redact_credentials(
                "[rtsp @ 0x55a9999] Connection refused rtsp://user:secret@192.0.2.10/stream"
            )
            raise asyncio.IncompleteReadError(b"", 13)
        if attempt == 5:
            # Healthy stream establishes media, then later drops -> backoff must reset to 1.0!
            relay._stream_established = True
            relay._consecutive_failures = 0
            raise asyncio.IncompleteReadError(b"", 11)
        relay._last_stderr = "503 Service Unavailable"
        raise asyncio.IncompleteReadError(b"", 13)

    monkeypatch.setattr(relay, "_stream_once", fake_stream_once)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport_flv"):
        await relay._run_loop()

    # Backoff grew 1 -> 2 -> 4 -> 8 -> 15? Check: attempt 1->sleep 1, 2->sleep 2, 3->sleep 4,
    # 4->sleep 8, 5 (established then dropped!)->resets backoff to 1.0 before sleeping, 6->sleep 2.0
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 1.0, 2.0]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    # Attempt 1 warns; attempts 2 & 3 throttled; attempt 4 warns after interval;
    # attempt 5 warns after established stream dropped; attempt 6 warns because stderr changed.
    assert len(warnings) == 4
    assert "rtsp://192.0.2.10/***" in warnings[0]
    assert "secret" not in " ".join(warnings)
    assert "4 consecutive failures" in warnings[1]
    assert "503 Service Unavailable" in warnings[3]


async def test_flv_relay_subprocess_stderr_redacts_path_keys_and_credentials(tmp_path: Path):
    from keystone.aiport_flv import FlvStreamRelay

    fake_ffmpeg = tmp_path / "fake_fail_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import sys",
                "sys.stderr.write("
                "'Error opening input rtsp://camuser:topsecret@192.0.2.5:34567/scrypted-secret-key?token=tok1: "
                "503 Service Unavailable\\n')",
                "sys.stderr.flush()",
                "sys.exit(1)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    server, port = await _start_discard_ingest_server()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_STDERR",
        rtsp_url="rtsp://camuser:topsecret@192.0.2.5:34567/scrypted-secret-key?token=tok1",
        destination=f"tcp://127.0.0.1:{port}",
        stream_name="STDERR_0",
        include_audio=False,
    )
    try:
        relay.start()
        for _ in range(60):
            if relay.restarts >= 1 and relay.last_error:
                break
            await asyncio.sleep(0.05)
        assert relay.last_error is not None
        assert "503 Service Unavailable" in relay.last_error
        assert "rtsp://192.0.2.5:34567/***" in relay.last_error
        assert "topsecret" not in relay.last_error
        assert "scrypted-secret-key" not in relay.last_error
        assert "tok1" not in relay.last_error
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize("include_audio", [False, True])
async def test_flv_relay_reports_h264_requirement(tmp_path: Path, include_audio: bool):
    from keystone.aiport_flv import FlvStreamRelay

    fake_ffmpeg = tmp_path / "fake_codec_error_ffmpeg.py"
    fake_ffmpeg.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "assert sys.argv[sys.argv.index('-tag:v') + 1] == '7'\n"
        "print(\"[flv @ 0x123] Tag [7][0][0][0] incompatible with output codec id '173'\","
        " file=sys.stderr)\n"
        "print('Error initializing output stream 0:0 --', file=sys.stderr)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    server, port = await _start_discard_ingest_server()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_CODEC",
        rtsp_url="rtsp://192.0.2.10/stream",
        destination=f"tcp://127.0.0.1:{port}",
        include_audio=include_audio,
    )
    try:
        local = relay.subscribe_local()
        async with asyncio.timeout(3):
            while relay.last_error is None:
                await asyncio.sleep(0.05)
        assert "Set the camera's main stream encoding to H.264" in relay.last_error
        assert "incompatible with output codec id" in relay.last_error
        assert relay.avc_incompatible and await asyncio.wait_for(local.read(), 1) is None
        assert await relay.snapshot_keyframe_flv() is None
        cam = PairedCameraState(device_id=relay.device_id, stream_url=relay.rtsp_url, relay=relay)
        assert AiPortService._local_flv_relay(cam) is None
        assert relay.audio_active is include_audio
        assert not relay.running
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    ("acceleration", "device_available", "expected_decode"),
    [
        pytest.param({}, True, "vaapi", id="default-zero-copy-bitrate"),
        pytest.param(
            {
                "ffmpeg_hwaccel": "none",
                "ffmpeg_transcode": "vaapi",
                "ffmpeg_transcode_rc_mode": "cqp",
                "ffmpeg_transcode_qp": 29,
            },
            True, "software", id="software-decode-cqp",
        ),
        pytest.param(
            {"ffmpeg_hwaccel": "vaapi", "ffmpeg_transcode": "vaapi", "ffmpeg_transcode_rc_mode": "cqp"},
            True, "vaapi", id="zero-copy-cqp",
        ),
        pytest.param(
            {"ffmpeg_hwaccel": "videotoolbox", "ffmpeg_transcode": "vaapi"},
            True, "software", id="other-decode-backend",
        ),
        pytest.param({"ffmpeg_hwaccel": "none"}, True, None, id="default-software-decode"),
        pytest.param({"ffmpeg_transcode": "none"}, True, None, id="transcode-disabled"),
        pytest.param(
            {"ffmpeg_transcode": "vaapi", "enabled": False}, True, None, id="acceleration-disabled",
        ),
        pytest.param({"ffmpeg_transcode": "vaapi"}, False, None, id="vaapi-device-unavailable"),
    ],
)
async def test_flv_relay_reencodes_h265_with_vaapi(
    tmp_path: Path, monkeypatch, acceleration, device_available, expected_decode,
):
    seen = tmp_path / "transcode_args.txt"
    fake_ffmpeg = tmp_path / "fake_h265_ffmpeg.py"
    fake_ffmpeg.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"with open({str(seen)!r}, 'a') as log:\n"
        "    print(json.dumps(sys.argv[1:]), file=log)\n"
        "if 'h264_vaapi' not in sys.argv:\n"
        "    print(\"[flv @ 0x123] Tag [7][0][0][0] incompatible with output codec id '173'\","
        " file=sys.stderr)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    cfg = Config(state_dir=tmp_path / "state", ffmpeg_path=str(fake_ffmpeg))
    for field, value in acceleration.items():
        setattr(cfg.acceleration, field, value)
    cfg.resolve_defaults()
    device = cfg.acceleration.ffmpeg_device
    monkeypatch.setattr(aiport, "probe_vaapi_device", lambda path: path == device and device_available)
    service = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    server, port = await _start_discard_ingest_server()
    cam = PairedCameraState(
        device_id="CAM_HEVC",
        stream_url="rtsp://192.0.2.10/stream",
        channels={"video1": (f"tcp://127.0.0.1:{port}", "CAM_HEVC_0")},
    )
    relay = service._create_camera_relay(cam)
    cam.relay = relay
    try:
        relay.start()
        async with asyncio.timeout(3):
            assert relay._task is not None
            await relay._task
        assert relay.avc_incompatible
        passthrough, *retries = map(json.loads, seen.read_text().splitlines())
        assert passthrough[passthrough.index("-c:v") + 1] == "copy"
        assert passthrough[passthrough.index("-fflags") + 1] == "+genpts+nobuffer"
        assert AiPortService._local_flv_relay(cam) is None
        if expected_decode is None:
            assert retries == []
            assert "require H.264 (AVC)" in (relay.last_error or "")
            return

        args, = retries
        input_index = args.index("-i")
        assert args.count("-i") == 1
        assert args[args.index("-fflags") + 1] == "+genpts"
        assert args[args.index("-c:v") + 1] == "h264_vaapi"
        assert args[args.index("-tag:v") + 1] == "7"
        assert args[args.index("-force_key_frames") + 1] == "source"
        assert args[args.index("-c:a") + 1] == "aac"
        assert "0:a:0?" in args
        if expected_decode == "vaapi":
            assert args[args.index("-hwaccel") + 1] == "vaapi"
            assert args[args.index("-hwaccel_output_format") + 1] == "vaapi"
            assert args.index("-hwaccel_device") < input_index
            assert args[args.index("-hwaccel_device") + 1] == device
            assert "-vf" not in args
        else:
            assert not {"-hwaccel", "-hwaccel_device", "-hwaccel_output_format"}.intersection(args)
            assert args.index("-vaapi_device") < input_index < args.index("-vf")
            assert args[args.index("-vaapi_device") + 1] == device
            assert args[args.index("-vf") + 1] == "format=nv12,hwupload"
        if acceleration.get("ffmpeg_transcode_rc_mode") == "cqp":
            assert args[args.index("-rc_mode") + 1] == "CQP"
            assert args[args.index("-qp") + 1] == str(acceleration.get("ffmpeg_transcode_qp", 26))
            assert not {"-b:v", "-maxrate", "-bufsize"}.intersection(args)
        else:
            assert args[args.index("-b:v") + 1] == "8M"
            assert args[args.index("-maxrate") + 1] == "12M"
            assert "-rc_mode" not in args and "-qp" not in args
        assert relay.transcoding and "VA-API failed" in (relay.last_error or "")
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    ("supported_modes", "cqp_succeeds"),
    [pytest.param(b"CQP, ICQ", True, id="recovers"), pytest.param(b"CQP", False, id="stops")],
)
async def test_flv_relay_retries_vaapi_bitrate_with_cqp(
    tmp_path: Path, monkeypatch, supported_modes, cqp_succeeds,
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.camera_clock = "CAM_HEVC"
    cfg.acceleration.ffmpeg_transcode_qp = 29
    cfg.resolve_defaults()
    monkeypatch.setattr(aiport, "probe_vaapi_device", lambda _path: True)
    service = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    attempts = []
    cqp_outputs: asyncio.Queue[asyncio.StreamReader] = asyncio.Queue()
    encoder_error = b"[h264_vaapi @ 0x123] No usable encoding entrypoint found.\n"
    open_error = b"[vost#0:0/h264_vaapi @ 0x456] Error while opening encoder.\n"
    summary = b"[out#0/flv @ 0x789] Nothing was written into output file.\nConversion failed!\n"

    async def launch(*args, **_kwargs):
        flv_args = args[:args.index("pipe:1") + 1]
        attempts.append(flv_args)
        stdout = asyncio.StreamReader()
        stderr = asyncio.StreamReader()
        if flv_args[flv_args.index("-c:v") + 1] == "copy":
            error = b"[flv @ 0x123] Tag [7][0][0][0] incompatible with output codec id '173'\n"
        elif "-b:v" in args:
            error = (
                b"[h264_vaapi @ 0x123] Driver does not support any RC mode compatible with "
                b"selected options (supported modes: %s).\n" % supported_modes + open_error
                + b"[out#1/mp4 @ 0x789] Nothing was written into output file.\n"
            )
        elif not cqp_succeeds:
            error = encoder_error + open_error
        else:
            error = b""
            cqp_outputs.put_nowait(stdout)
        if error:
            stderr.feed_data(error + summary)
            stdout.feed_eof()
        stderr.feed_eof()
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    server, port = await _start_discard_ingest_server()
    cam = PairedCameraState(
        device_id="CAM_HEVC",
        stream_url="rtsp://192.0.2.10/stream",
        channels={"video1": (f"tcp://127.0.0.1:{port}", "CAM_HEVC_0")},
    )
    relay = service._create_camera_relay(cam)
    try:
        relay.start()
        async with asyncio.timeout(3):
            if cqp_succeeds:
                stdout = await cqp_outputs.get()
                while relay._sinks["video1"].writer is None:
                    await asyncio.sleep(0.01)
                stdout.feed_data(
                    b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
                    + build_flv_tag(9, bytes.fromhex("17000000000142001effe100046742001e01000168"), 0, extended=False)
                    + build_flv_tag(9, b"\x17\x01\x00\x00\x00" + _avcc_nalus(b"\x65"), 33, extended=False)
                )
                while not relay.running:
                    await asyncio.sleep(0.01)
                assert relay.bytes_sent > 0 and relay.last_error is None
                assert not relay.avc_incompatible and not relay.unavailable
                stdout.feed_eof()
                await cqp_outputs.get()
            else:
                assert relay._task is not None
                await relay._task
                assert relay.avc_incompatible and relay.unavailable
                assert relay.last_error and encoder_error.decode().strip() in relay.last_error

        passthrough, bitrate, cqp, *reconnects = attempts
        assert reconnects == ([cqp] if cqp_succeeds else [])
        assert passthrough[passthrough.index("-c:v") + 1] == "copy"
        assert bitrate[bitrate.index("-b:v") + 1] == "8M"
        assert cqp[cqp.index("-rc_mode") + 1] == "CQP"
        assert cqp[cqp.index("-qp") + 1] == "29"
        assert "-b:v" not in cqp and "-maxrate" not in cqp
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    ("local_only", "with_sink"),
    [(True, False), (False, False), (True, True)],
    ids=["ui-local", "onvif", "ui-with-sink"],
)
@pytest.mark.parametrize("try_vaapi", [False, True], ids=["avc-tag-rejected", "vaapi-failed"])
async def test_flv_relay_avc_failure_reports_by_use(monkeypatch, caplog, local_only, with_sink, try_vaapi):
    avc_rejection = "[flv @ 0x123] Tag [7][0][0][0] incompatible with output codec id '173'"
    vaapi_error = "[h264_vaapi @ 0x123] No usable encoding entrypoint found."
    attempts = []

    async def launch(*args, **_kwargs):
        codec = args[args.index("-c:v") + 1]
        attempts.append(codec)
        stdout = asyncio.StreamReader()
        stdout.feed_eof()
        stderr = asyncio.StreamReader()
        stderr.feed_data((f"{vaapi_error if codec == 'h264_vaapi' else avc_rejection}\n").encode())
        stderr.feed_eof()
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=1)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    caplog.set_level(logging.INFO, logger=aiport_flv.__name__)
    transcode = aiport_flv.VaapiTranscode(device="/dev/dri/renderD128", hardware_decode=False, cqp=None)
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_HEVC", rtsp_url="rtsp://192.0.2.10/stream",
        include_audio=False, local_only=local_only, vaapi_transcode=transcode if try_vaapi else None,
        local_consumers_wanted=lambda: True,
    )
    server, port = await _start_discard_ingest_server()
    if with_sink:
        relay.set_channel("video1", f"tcp://127.0.0.1:{port}", "CAM_HEVC_0")
    subscriber = relay.subscribe_local()
    try:
        task = relay._task
        assert task is not None
        await asyncio.wait_for(task, 3)
        assert attempts == (["copy", "h264_vaapi"] if try_vaapi else ["copy"])
        assert relay.avc_incompatible and relay.unavailable
        assert subscriber.closed and subscriber.source_ended
        assert await asyncio.wait_for(subscriber.read(), 1) is None
        relay.start()
        assert relay._task is task

        records = [record for record in caplog.records if record.name == aiport_flv.__name__]
        (unavailable,) = [record for record in records if record.getMessage().startswith("FLV relay for CAM_HEVC unavailable")]
        assert relay.last_error is not None
        if local_only and not with_sink:
            assert unavailable.levelno == logging.INFO
            assert not any(record.levelno >= logging.WARNING for record in records)
            assert "direct RTSP for local consumers" in unavailable.getMessage()
            assert "direct RTSP for local consumers" in relay.last_error
            assert "live view and recording" not in unavailable.getMessage()
            assert "live view and recording" not in relay.last_error
            assert (vaapi_error if try_vaapi else avc_rejection) in relay.last_error
        else:
            h264_required = (
                "AI Port live view and recording require H.264 (AVC). "
                "Set the camera's main stream encoding to H.264"
            )
            if try_vaapi:
                assert relay.last_error.startswith(
                    f"Re-encoding the camera stream to H.264 with VA-API failed, and {h264_required} (",
                )
                assert relay.last_error.endswith(f"(ffmpeg: {vaapi_error}))")
            else:
                assert relay.last_error == f"RuntimeError: {h264_required} (ffmpeg: {avc_rejection})"
            assert unavailable.levelno == logging.WARNING
            assert unavailable.getMessage() == f"FLV relay for CAM_HEVC unavailable ({relay.last_error})"
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


def test_aiport_status_reports_avc_incompatible_relay(tmp_path: Path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.resolve_defaults()
    monkeypatch.setattr(aiport, "probe_vaapi_device", lambda _path: False)
    service = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_HEVC", stream_url="rtsp://192.0.2.10/stream")
    service._cameras[cam.device_id] = cam
    (no_relay,) = service.status()["pairedCameras"]
    assert no_relay["avcIncompatible"] is False and no_relay["relayError"] is None

    relay = cam.relay = service._create_camera_relay(cam)
    relay.last_error = "Test encoder error"
    (retrying,) = service.status()["pairedCameras"]
    assert retrying["avcIncompatible"] is False and retrying["relayError"] is None

    relay.avc_incompatible = True
    (incompatible,) = service.status()["pairedCameras"]
    assert incompatible["avcIncompatible"] is True and incompatible["relayError"] == relay.last_error


@pytest.fixture
def aiport_pairing_service(tmp_path: Path, monkeypatch) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.substream_discovery = False
    cfg.acceleration.enabled = False
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())
    monkeypatch.setattr(svc, "_ensure_analyzer", lambda cam: None)
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", lambda self: None)
    return svc


@pytest.mark.parametrize(
    ("rpc", "source"),
    [
        pytest.param("UiStreamControl", {"ip": "192.0.2.1", "port": 7447, "uri": "stream"}, id="ui-restream"),
        pytest.param("UiStreamControl", {"streamUrl": "rtsp://192.0.2.1:7447/stream"}, id="ui-url"),
        pytest.param("OnvifStreamControl", {"streamUrl": "rtsp://192.0.2.1:7447/stream"}, id="onvif-url"),
    ],
)
async def test_paired_camera_avc_status_depends_on_rpc_and_sink(aiport_pairing_service, rpc, source):
    svc = aiport_pairing_service
    device_id = "AABBCCDDEEFF"
    try:
        await svc._dispatch_rpc(rpc, {"deviceID": device_id, "streaming": True, **source})
        cam = svc._cameras[device_id]
        relay = cam.relay
        assert relay is not None
        relay.avc_incompatible = relay.unavailable = True
        relay.last_error = "Test encoder error"

        reports_error = rpc == "OnvifStreamControl"
        (local_status,) = svc.status()["pairedCameras"]
        assert local_status["avcIncompatible"] is reports_error
        assert local_status["relayError"] == (relay.last_error if reports_error else None)
        assert cam.ui_stream is (not reports_error)
        assert cam.ui_source == (source if "ip" in source else None)
        assert svc._local_flv_relay(cam) is None
        assert relay.avc_incompatible and relay.unavailable

        await svc._dispatch_rpc("ChangeVideoSettings", {
            "deviceID": device_id,
            "video": {"video1": {"avSerializer": {"destinations": ["tcp://192.0.2.1:7550"]}}},
        })
        (sink_status,) = svc.status()["pairedCameras"]
        assert sink_status["avcIncompatible"] is True
        assert sink_status["relayError"] == relay.last_error
    finally:
        await svc.stop()


async def test_ui_stream_control_later_sink_upgrades_error_and_ignores_substream_only_channels(
    aiport_pairing_service, monkeypatch, caplog,
):
    svc = aiport_pairing_service
    device_id = "AABBCCDDEEFF"
    avc_rejection = "[flv @ 0x123] Tag [7][0][0][0] incompatible with output codec id '173'"

    async def launch(*_args, **_kwargs):
        stdout = asyncio.StreamReader()
        stdout.feed_eof()
        stderr = asyncio.StreamReader()
        stderr.feed_data(f"{avc_rejection}\n".encode())
        stderr.feed_eof()
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=1)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    caplog.set_level(logging.INFO, logger=aiport_flv.__name__)
    try:
        await svc._dispatch_rpc("UiStreamControl", {
            "deviceID": device_id,
            "streaming": True,
            "ip": "192.0.2.1",
            "port": 7447,
            "uri": "stream",
        })
        cam = svc._cameras[device_id]
        relay = cam.relay
        assert relay is not None
        # Simulate a substream-only channel (e.g. preserved across a same-URL re-pair) that is
        # not assigned to the main relay.
        cam.channels["video2"] = ("tcp://192.0.2.1:7551", f"{device_id}_1")
        # Run the real relay failure loop without the start() patch from the fixture.
        subscriber = relay.subscribe_local()
        relay._task = asyncio.create_task(relay._run_loop())
        await asyncio.wait_for(relay._task, 3)
        assert subscriber.closed and relay.avc_incompatible and relay.unavailable

        # Substream-only channels must not flip main-relay status to avcIncompatible.
        (local_status,) = svc.status()["pairedCameras"]
        assert local_status["avcIncompatible"] is False
        assert local_status["relayError"] is None
        assert not any(
            r.name == aiport_flv.__name__ and r.levelno >= logging.WARNING for r in caplog.records
        )

        # Adding a Protect destination to the failed main relay upgrades the tooltip to H.264 guidance.
        await svc._dispatch_rpc("ChangeVideoSettings", {
            "deviceID": device_id,
            "video": {"video1": {"avSerializer": {"destinations": ["tcp://192.0.2.1:7550"]}}},
        })
        (sink_status,) = svc.status()["pairedCameras"]
        assert sink_status["avcIncompatible"] is True
        assert sink_status["relayError"] is not None
        assert "AI Port live view and recording require H.264 (AVC)." in sink_status["relayError"]
        assert "Set the camera's main stream encoding to H.264" in sink_status["relayError"]
        assert "Falling back to direct RTSP" not in sink_status["relayError"]
        assert any(
            r.name == aiport_flv.__name__
            and r.levelno == logging.WARNING
            and "require H.264 (AVC)" in r.getMessage()
            for r in caplog.records
        )
    finally:
        await svc.stop()


async def test_repairing_camera_with_different_stream_control_updates_relay_mode(aiport_pairing_service):
    svc = aiport_pairing_service
    device_id = "AABBCCDDEEFF"
    ui_source = {"ip": "192.0.2.1", "port": 7447, "uri": "stream"}
    pair = {"deviceID": device_id, "streaming": True, "streamUrl": "rtsp://192.0.2.1:7447/stream"}
    try:
        await svc._dispatch_rpc("OnvifStreamControl", pair)
        cam = svc._cameras[device_id]
        first = cam.relay
        assert first is not None
        assert not cam.ui_stream and not first.local_only
        first_subscriber = first.subscribe_local()

        await svc._dispatch_rpc("UiStreamControl", {**pair, **ui_source})
        assert cam.relay is first
        assert not first_subscriber.closed
        assert cam.ui_stream and first.local_only
        assert cam.ui_source == ui_source

        await svc._dispatch_rpc("OnvifStreamControl", pair)
        assert cam.relay is first
        assert not first_subscriber.closed
        assert not cam.ui_stream and not first.local_only
        assert cam.ui_source is None

        # An avc_incompatible relay is still recreated with the new stream-control mode.
        first.avc_incompatible = True
        await svc._dispatch_rpc("UiStreamControl", {**pair, **ui_source})
        assert cam.relay is not None and cam.relay is not first
        assert first_subscriber.closed
        assert cam.ui_stream and cam.relay.local_only
        assert cam.ui_source == ui_source
    finally:
        await svc.stop()


async def test_onvif_stream_control_recreates_avc_incompatible_relay(tmp_path: Path, monkeypatch):
    """A fresh OnvifStreamControl with the same URL/audio retries AVC ingest after H.265 -> H.264."""
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    monkeypatch.setattr(svc, "_ensure_analyzer", lambda cam: None)
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", lambda self: None)

    pair = {
        "deviceID": "112233445566",
        "streaming": True,
        "streamUrl": "rtsp://192.0.2.10/stream",
        "audio": True,
    }
    await svc._dispatch_rpc("OnvifStreamControl", pair)
    cam = svc._cameras["112233445566"]
    first_relay = cam.relay
    assert first_relay is not None
    cam.channels["video1"] = ("tcp://127.0.0.1:7550", "112233445566_0")
    first_relay.avc_incompatible = True

    try:
        reply = await svc._dispatch_rpc("OnvifStreamControl", pair)
        assert reply == {"status": "started", "usedPoints": 3}
        assert cam.relay is not None and cam.relay is not first_relay
        assert not cam.relay.avc_incompatible
        assert cam.relay.active_channels == ["video1"]
        assert AiPortService._local_flv_relay(cam) is cam.relay
    finally:
        await svc._stop_camera_pipelines(cam)


async def test_flv_relay_recovers_from_clock_probe_startup_failure(monkeypatch):
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_CLOCK", rtsp_url="rtsp://192.0.2.10/stream",
        include_audio=False, camera_clock=True,
    )
    attempts = []
    reconnected = asyncio.Event()

    async def launch(*args, **kwargs):
        probing = "-write_prft" in args
        attempts.append(probing)
        stdout = asyncio.StreamReader()
        stderr = asyncio.StreamReader()
        if probing:
            assert "pass_fds" in kwargs
            stderr.feed_data(b"Unrecognized option 'write_prft'.\nError opening output files.\n")
            stdout.feed_eof()
        else:
            reconnected.set()
        stderr.feed_eof()
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    first = relay.subscribe_local()
    try:
        assert await asyncio.wait_for(first.read(), 1) is None
        second = relay.subscribe_local()
        await asyncio.wait_for(reconnected.wait(), 1)
        assert attempts == [True, False]
        assert not second.closed and not relay.avc_incompatible
    finally:
        await relay.stop()


async def test_flv_relay_strips_avc_aux_nalus_and_preserves_gop(monkeypatch, caplog):
    avc = bytes.fromhex("17000000000142001efde100046742001e01000168")
    keyframe = b"\x17\x01\0\0\0"
    interframe = b"\x27\x01\0\0\0"
    aud, sei, sps, pps, idr, p_slice = b"\x09", b"\x06\x80", b"\x67\x42\x00\x1e", b"\x68", b"\x65", b"\x41"
    dirty_idr = keyframe + _avcc_nalus(aud, sps, pps, sei, idr, length_size=2)
    dirty_p = interframe + _avcc_nalus(aud, sei, p_slice, length_size=2)
    clean_idr = keyframe + _avcc_nalus(sps, pps, idr, length_size=2)
    clean_p = interframe + _avcc_nalus(p_slice, length_size=2)
    # The keyframe flag on aux-only tags must not cause a keyframe or GOP update.
    standalone = keyframe + _avcc_nalus(aud, sei, length_size=2)
    upstream = asyncio.StreamReader()

    async def fake_exec(*_args, **_kwargs):
        stderr = asyncio.StreamReader()
        stderr.feed_eof()
        return SimpleNamespace(stdout=upstream, stderr=stderr, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    caplog.set_level("DEBUG", logger=aiport_flv.__name__)
    received = asyncio.get_running_loop().create_future()

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            received.set_result(await reader.read())
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(handle_ingest, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        relay = aiport_flv.FlvStreamRelay(
            ffmpeg_path="ffmpeg", device_id="CAM_AVC", rtsp_url="rtsp://192.0.2.10/stream",
            destination=f"tcp://127.0.0.1:{port}", include_audio=False,
        )
        video = relay.motion_video = MotionVideoBuffer()
        video.enabled = True
        relay.start()
        try:
            async with asyncio.timeout(2):
                while relay._sinks["video1"].writer is None:
                    await asyncio.sleep(0.01)
            upstream.feed_data(
                b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
                + b"".join(
                    aiport_flv.build_flv_tag(9, payload, timestamp, extended=False)
                    for timestamp, payload in [
                        (0, avc), (10, standalone), (33, dirty_idr),
                        (42, standalone), (66, dirty_p),
                    ]
                )
            )
            async with asyncio.timeout(2):
                while relay.last_stream_clock_ms != 66:
                    await asyncio.sleep(0.01)
            assert [(p.stream_ms, p.has_picture) for p in video._packets] == [(33, True), (42, False), (66, True)]
            assert video._packets[1].wire == build_flv_tag(9, standalone, 42)
            snapshot = await relay.snapshot_keyframe_flv()
            local = relay.subscribe_local()
            try:
                cached_gop = await asyncio.wait_for(local.read(), 2)
            finally:
                local.close()
        finally:
            await relay.stop()
        wire = await asyncio.wait_for(received, 2)

    assert wire[:13] == b"FLV\x01\x03\x00\x00\x00\x09\x00\x00\x00\x00"
    assert [tag for tag in _standard_flv_tags(wire, extended=True) if tag[0] == 9] == [
        (9, 33, avc), (9, 33, clean_idr), (9, 66, clean_p),
    ]
    # Local consumers keep raw video tags (preserving recovery-point SEI on open-GOP streams).
    assert snapshot is not None and _standard_flv_tags(snapshot) == [(9, 33, avc), (9, 33, dirty_idr)]
    assert cached_gop is not None and _standard_flv_tags(cached_gop) == [
        (9, 33, avc), (9, 33, dirty_idr), (9, 42, standalone), (9, 66, dirty_p),
    ]
    assert sum("Stripped H.264 AUD/SEI" in msg for msg in caplog.messages) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_flv_relay_preserves_open_gop_recovery_point_for_local_consumers(monkeypatch):
    """Open-GOP recovery-point SEI stays intact for local FFmpeg decoders while Protect gets stripped tags."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    gen = await asyncio.create_subprocess_exec(
        ffmpeg, "-nostdin", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=10", "-frames:v", "16",
        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-bf", "2", "-g", "8",
        "-x264-params", "open-gop=1:keyint=8:min-keyint=8:scenecut=0:repeat-headers=1",
        "-f", "flv", "pipe:1",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        encoded, error = await asyncio.wait_for(gen.communicate(), 10)
    finally:
        await aiport_flv.terminate_process(gen)
    if b"Unknown encoder" in error and b"libx264" in error:
        pytest.skip("FFmpeg has no libx264 encoder")
    assert gen.returncode == 0, error.decode()

    video_tags = [
        (ts, payload)
        for kind, ts, payload in _standard_flv_tags(encoded)
        if kind == 9 and payload[1] != 2
    ]
    last_ts = video_tags[-1][0]

    upstream = asyncio.StreamReader()

    async def fake_exec(*_args, **_kwargs):
        stderr = asyncio.StreamReader()
        stderr.feed_eof()
        return SimpleNamespace(stdout=upstream, stderr=stderr, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    received = asyncio.get_running_loop().create_future()

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            received.set_result(await reader.read())
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(handle_ingest, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        relay = aiport_flv.FlvStreamRelay(
            ffmpeg_path="ffmpeg", device_id="CAM_OPENGOP", rtsp_url="rtsp://192.0.2.10/stream",
            destination=f"tcp://127.0.0.1:{port}", include_audio=False,
        )
        relay.start()
        try:
            async with asyncio.timeout(2):
                while relay._sinks["video1"].writer is None:
                    await asyncio.sleep(0.01)
            upstream.feed_data(encoded)
            async with asyncio.timeout(2):
                while relay.last_stream_clock_ms != last_ts:
                    await asyncio.sleep(0.01)
            snapshot = await relay.snapshot_keyframe_flv()
            local = relay.subscribe_local()
            try:
                cached_gop = await asyncio.wait_for(local.read(), 2)
            finally:
                local.close()
        finally:
            await relay.stop()
        wire = await asyncio.wait_for(received, 2)

    assert snapshot is not None and cached_gop is not None
    monkeypatch.undo()
    # Both local snapshot and cached GOP start on the open-GOP recovery-point keyframe and must decode frames.
    for payload in (snapshot, cached_gop):
        dec = await asyncio.create_subprocess_exec(
            ffmpeg, "-nostdin", "-v", "error", "-f", "flv", "-i", "pipe:0",
            "-map", "0:v:0", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            jpegs, dec_err = await asyncio.wait_for(dec.communicate(payload), 10)
        finally:
            await aiport_flv.terminate_process(dec)
        assert dec.returncode == 0 and jpegs.startswith(b"\xff\xd8"), dec_err.decode()

    # Protect wire tags still have all SEI (6) and AUD (9) stripped.
    for kind, _ts, payload in _standard_flv_tags(wire, extended=True):
        if kind == 9 and payload[1] == 1:
            pos = 5
            while pos < len(payload):
                nlen = int.from_bytes(payload[pos:pos + 4], "big")
                assert (payload[pos + 4] & 0x1F) not in {6, 9}
                pos += 4 + nlen


async def test_flv_relay_preserves_multi_pps_avc_for_local_consumers(monkeypatch):
    """Protect receives normalized single-SPS/PPS AVC config; local decoders keep the original."""
    sps = b"\x67\x42\x00\x1e"
    pps0 = b"\x68\xce\x3c\x80"
    pps1 = b"\x68\xee\x3c\x80"
    raw_avc = (
        b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff"
        + b"\xe1" + struct.pack(">H", len(sps)) + sps
        + b"\x02"
        + struct.pack(">H", len(pps0)) + pps0
        + struct.pack(">H", len(pps1)) + pps1
    )
    normalized_avc = aiport_flv.normalize_avc_sequence_header(raw_avc)
    assert normalized_avc != raw_avc
    keyframe = b"\x17\x01\x00\x00\x00\x00\x00\x00\x01\x65"

    received = bytearray()

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while chunk := await reader.read(65536):
                received.extend(chunk)
        finally:
            writer.close()

    server = await asyncio.start_server(handle_ingest, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    upstream = asyncio.StreamReader()
    upstream.feed_data(
        b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
        + aiport_flv.build_flv_tag(9, raw_avc, 0, extended=False)
        + aiport_flv.build_flv_tag(9, keyframe, 33, extended=False)
    )

    async def fake_exec(*_args, **_kwargs):
        stderr = asyncio.StreamReader()
        stderr.feed_eof()
        return SimpleNamespace(stdout=upstream, stderr=stderr, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_PPS", rtsp_url="rtsp://192.0.2.10/stream",
        destination=f"tcp://127.0.0.1:{port}", stream_name="CAM_PPS_0", include_audio=False,
    )
    local = relay.subscribe_local()
    try:
        bootstrap = await asyncio.wait_for(local.read(), 2)
        assert bootstrap is not None
        tags = _standard_flv_tags(bootstrap)
        assert tags[0][2] == raw_avc
        snap = await relay.snapshot_keyframe_flv(timeout=1.0)
        assert snap is not None and _standard_flv_tags(snap)[0][2] == raw_avc
        async with asyncio.timeout(2):
            while relay._sinks["video1"].writer is None:
                await asyncio.sleep(0.01)
        upstream.feed_data(aiport_flv.build_flv_tag(9, b"\x27\x01\x00\x00\x00\x41", 66, extended=False))
        async with asyncio.timeout(2):
            while normalized_avc not in received:
                await asyncio.sleep(0.01)
        assert raw_avc not in received
    finally:
        local.close()
        await relay.stop()
        server.close()
        await server.wait_closed()


async def test_snapshot_keyframe_rejects_stale_keyframe():
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_STALE", rtsp_url="rtsp://192.0.2.10/stream",
        include_audio=False,
    )
    relay._avc_sequence = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x02\x67\x42\x01\x00\x01\x68"
    keyframe_wire = aiport_flv.build_flv_tag(9, b"\x17\x01\x00\x00\x00\x65", 0)
    relay._keyframe = (0, keyframe_wire)
    relay._keyframe_at = 0.0  # Stale (> 10s ago)
    relay.start = lambda: None  # type: ignore[method-assign]
    assert await relay.snapshot_keyframe_flv(timeout=0.05, max_age=10.0) is None

    relay._keyframe_at = aiport_flv.time.monotonic()
    fresh = await relay.snapshot_keyframe_flv(timeout=0.05, max_age=10.0)
    assert fresh is not None


async def test_h265_avc_incompatible_relay_does_not_freeze_stream_clock(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._started_at -= 60.0
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_HEVC", rtsp_url="rtsp://192.0.2.10/stream",
    )
    relay.avc_incompatible = True
    cam = PairedCameraState(device_id="CAM_HEVC", stream_url="rtsp://192.0.2.10/stream", relay=relay)
    _, stream_ms, _ = svc._audio_clocks(cam)
    assert stream_ms >= 59_000


@pytest.mark.parametrize(
    ("close_mode", "retries"),
    [
        ("fin", [0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 15.0, 0.5]),
        ("gap", [0.5, 1.0, 2.0]),
        ("rst", [0.5, 1.0, 2.0]),
        ("idle", [0.5, 1.0]),
    ],
)
async def test_flv_sink_close_backoff_and_diagnostics(monkeypatch, caplog, close_mode, retries):
    now = 100.0
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    connect = AsyncMock()
    monkeypatch.setattr(asyncio, "open_connection", connect)
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_CLOSE", rtsp_url="rtsp://192.0.2.10/stream",
        destination="tcp://192.0.2.20:7550", stream_name="CAM_CLOSE_0", include_audio=False,
    )
    sink = relay._sinks["video1"]
    for attempt, delay in enumerate(retries):
        reader = asyncio.StreamReader()
        writer = Mock(spec=asyncio.StreamWriter)
        writer.is_closing.return_value = False
        writer.transport = Mock()
        writer.transport.get_write_buffer_size.return_value = 0
        connect.return_value = reader, writer
        await relay._connect_sink(sink)
        if close_mode != "idle":
            assert relay._bootstrap_sink(
                sink, ext_head=b"FLV\x01\x03\x00\x00\x00\x09\x00\x00\x00\x00",
                cached_metadata=None,
                cached_avc_seq=b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x02\x67\x42\x01\x00\x01\x68",
                cached_aac_seq=None, gop_tags=[], ts_ms=0, now_mono=now,
            )
            assert relay._write_to_sink(sink, b"live data")
        expected_elapsed = 0.0
        if close_mode == "fin" and attempt == len(retries) - 1:
            # A healthy write past _SINK_STABLE_SECONDS proves the session survived and resets backoff.
            now += aiport_flv._SINK_STABLE_SECONDS
            assert relay._write_to_sink(sink, b"steady frame")
            expected_elapsed = aiport_flv._SINK_STABLE_SECONDS
            now += 0.125
        elif close_mode == "gap" and attempt == len(retries) - 1:
            # Protect closed immediately, but a 6s frame gap delays noticing EOF: must not reset backoff.
            now += aiport_flv._SINK_STABLE_SECONDS + 1.0
        else:
            now += 0.125

        if close_mode == "rst":
            reader.set_exception(ConnectionResetError("Connection reset by peer"))
            reason = "FLV ingest socket reset by Protect: ConnectionResetError: Connection reset by peer"
        else:
            reader.feed_eof()
            reason = "FLV ingest socket closed by Protect"
        if close_mode != "idle":
            session_bytes = sum(len(call.args[0]) for call in writer.write.call_args_list)
            reason += f" after {expected_elapsed:.1f}s, {session_bytes} bytes"

        assert not relay._write_to_sink(sink, b"next tag")
        assert sink.next_connect_mono == now + delay
        assert caplog.messages[-1] == (
            f"FLV sink CAM_CLOSE[video1] (CAM_CLOSE_0) disconnected ({reason}); retrying in {delay:.1f}s"
        )
        assert sink.writer is None and sink.reader is None and not sink.initialized
        assert sink.initialized_mono == 0.0 and sink.last_write_mono == 0.0 and sink.session_bytes_sent == 0
        now = sink.next_connect_mono


async def test_stalled_protect_sink_does_not_delay_local_subscribers(monkeypatch):
    """A Protect sink with a backed-up write buffer never blocks local FLV fan-out."""
    avc_seq = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x02\x67\x42\x01\x00\x01\x68"
    keyframe = b"\x17\x01\x00\x00\x00\x65"
    upstream = asyncio.StreamReader()
    upstream.feed_data(
        b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
        + aiport_flv.build_flv_tag(9, avc_seq, 0, extended=False)
        + aiport_flv.build_flv_tag(9, keyframe, 33, extended=False)
    )

    async def fake_exec(*_args, **_kwargs):
        stderr = asyncio.StreamReader()
        stderr.feed_eof()
        return SimpleNamespace(stdout=upstream, stderr=stderr, returncode=0)

    class _StalledTransport:
        def get_write_buffer_size(self) -> int:
            return 128 * 1024  # Above 64 KiB, below 2 MiB

    class _StalledWriter:
        transport = _StalledTransport()

        def is_closing(self) -> bool:
            return False

        def write(self, _data: bytes) -> None:
            pass

        async def drain(self) -> None:
            await asyncio.sleep(30)  # Must never be awaited on the fan-out path

        def close(self) -> None:
            pass

        async def wait_closed(self) -> None:
            pass

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_STALL", rtsp_url="rtsp://192.0.2.10/stream",
        destination="tcp://127.0.0.1:7550", stream_name="CAM_STALL_0", include_audio=False,
    )
    sink = relay._sinks["video1"]
    sink.writer = _StalledWriter()  # type: ignore[assignment]
    sink.initialized = True
    local = relay.subscribe_local()
    try:
        # Must arrive well below the 2.0s drain timeout even with a stalled Protect writer.
        bootstrap = await asyncio.wait_for(local.read(), timeout=0.5)
        assert bootstrap is not None
        assert len(_standard_flv_tags(bootstrap)) >= 2
    finally:
        local.close()
        await relay.stop()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_camera_clock_probe_aligns_with_flv_when_video_starts_after_audio():
    """MP4 prft probe preserves FLV timestamp origin even when audio starts earlier than video."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    gen = await asyncio.create_subprocess_exec(
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=15:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
        "-filter_complex", "[0:v]setpts=PTS+1.5/TB[v]",
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "15", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-ac", "1", "-b:a", "64k",
        "-f", "matroska", "pipe:1",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    mkv, gen_err = await asyncio.wait_for(gen.communicate(), 10)
    if b"Unknown encoder" in gen_err and b"libx264" in gen_err:
        pytest.skip("FFmpeg has no libx264 encoder")
    assert gen.returncode == 0, gen_err.decode()

    r_fd, w_fd = os.pipe()
    probe_read = os.fdopen(r_fd, "rb", buffering=0)
    probe_stream = asyncio.StreamReader()
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(probe_stream), probe_read,
    )
    mp4_chunks: list[bytes] = []

    async def drain_mp4():
        while chunk := await probe_stream.read(65536):
            mp4_chunks.append(chunk)

    drain_task = asyncio.create_task(drain_mp4())
    try:
        from keystone.aiport_camera_clock import CameraClock

        proc = await asyncio.create_subprocess_exec(
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-fflags", "+genpts+nobuffer",
            "-probesize", "1000000", "-analyzeduration", "2000000",
            "-f", "matroska", "-i", "pipe:0",
            "-map", "0:v:0", "-c:v", "copy", "-tag:v", "7",
            "-map", "0:a:0?", "-c:a", "aac", "-ar", "48000", "-ac", "1", "-b:a", "64k",
            "-f", "flv", "-flvflags", "no_duration_filesize", "pipe:1",
            *CameraClock.probe_output_args(w_fd),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, pass_fds=(w_fd,),
        )
        os.close(w_fd)
        w_fd = -1
        flv_out, err = await asyncio.wait_for(proc.communicate(mkv), 10)
        assert proc.returncode == 0, err.decode()
        await asyncio.wait_for(drain_task, 2)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        transport.close()
        if not drain_task.done():
            drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await drain_task

    flv_pts = [
        ts + int.from_bytes(payload[2:5], "big", signed=True)
        for kind, ts, payload in _standard_flv_tags(flv_out)
        if kind == 9 and len(payload) >= 5 and payload[1] == 1
    ]
    mp4_out = b"".join(mp4_chunks)
    prft_pts = []
    offset = 0
    while offset + 8 <= len(mp4_out):
        size, kind = struct.unpack(">I4s", mp4_out[offset:offset + 8])
        if kind == b"prft" and size == 32 and offset + 32 <= len(mp4_out):
            _, _, _, pts = struct.unpack(">IIQQ", mp4_out[offset + 8:offset + 32])
            prft_pts.append(pts * 1000 // 90_000)
        offset += size if size >= 8 else 8

    assert flv_pts and prft_pts
    assert flv_pts[0] >= 1000
    assert abs(flv_pts[0] - prft_pts[0]) <= 2


async def test_flv_relay_start_ignored_while_stop_in_progress():
    from keystone.aiport_flv import FlvStreamRelay

    started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def slow_stream() -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await release_cleanup.wait()

    relay = FlvStreamRelay(
        ffmpeg_path="/usr/bin/ffmpeg",
        device_id="CAM_RACE",
        rtsp_url="rtsp://192.0.2.1/live",
        destination="tcp://127.0.0.1:7550",
        stream_name="RACE_0",
        include_audio=False,
    )
    relay._stream_once = slow_stream  # type: ignore[method-assign]
    relay.start()
    await asyncio.wait_for(started.wait(), timeout=2.0)

    stop_task = asyncio.create_task(relay.stop())
    await asyncio.sleep(0)
    # Concurrent ChangeVideoSettings calling start() mid-shutdown must not spawn an orphan task
    relay.start()
    release_cleanup.set()
    await asyncio.wait_for(stop_task, timeout=2.0)
    assert relay._task is None
    assert relay._stopping is False


@pytest.mark.parametrize("stalled", [False, True])
async def test_flv_relay_stop_closes_sinks_during_upstream_teardown(stalled: bool):
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_CLOSE", rtsp_url="rtsp://192.0.2.10/stream",
        destination="tcp://192.0.2.20:7550", include_audio=False,
    )
    waiting_for_close = asyncio.Event()
    flushed = asyncio.Event()
    upstream_started = asyncio.Event()
    upstream_closing = asyncio.Event()
    release_upstream = asyncio.Event()

    async def wait_closed():
        waiting_for_close.set()
        await flushed.wait()

    async def run_upstream():
        upstream_started.set()
        try:
            await asyncio.Future()
        finally:
            upstream_closing.set()
            await release_upstream.wait()

    writer = Mock(spec=asyncio.StreamWriter)
    writer.is_closing.return_value = False
    writer.transport = Mock()
    writer.wait_closed.side_effect = wait_closed
    relay._sinks["video1"].writer = writer
    relay._task = asyncio.create_task(run_upstream())
    await upstream_started.wait()
    stop = asyncio.create_task(relay.stop())
    try:
        await asyncio.wait_for(waiting_for_close.wait(), 1)
        await asyncio.wait_for(upstream_closing.wait(), 1)
        assert not stop.done()
        writer.close.assert_called()
        if not stalled:
            flushed.set()
    finally:
        release_upstream.set()
        await asyncio.wait_for(stop, 3)
    assert writer.transport.abort.call_count == int(stalled)
    assert relay._sinks["video1"].writer is None


async def test_flv_close_sinks_cancellation_aborts_and_prevents_reconnect(monkeypatch):
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_CLOSE", rtsp_url="rtsp://192.0.2.10/stream",
        destination="tcp://192.0.2.20:7550", include_audio=False,
    )
    waiting_for_close = asyncio.Event()

    async def wait_closed():
        waiting_for_close.set()
        await asyncio.Future()

    writer = Mock(spec=asyncio.StreamWriter)
    writer.is_closing.return_value = False
    writer.transport = Mock()
    writer.wait_closed.side_effect = wait_closed
    sink = relay._sinks["video1"]
    sink.writer = writer
    stop = asyncio.create_task(relay.close_sinks())
    await asyncio.wait_for(waiting_for_close.wait(), 1)
    stop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stop
    writer.transport.abort.assert_called_once()
    await relay.close_sinks()

    dial = AsyncMock()
    monkeypatch.setattr(asyncio, "open_connection", dial)
    assert not relay.set_channel("video1", "tcp://192.0.2.21:7550", "replacement")
    relay._maybe_start_sink_connect(sink)
    await relay._connect_sink(sink)
    assert sink.connect_task is None
    dial.assert_not_awaited()


async def test_flv_close_sinks_waits_for_in_flight_sink_reset():
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_CLOSE", rtsp_url="rtsp://192.0.2.10/stream",
        destination="tcp://192.0.2.20:7550", include_audio=False,
    )
    closing = asyncio.Event()
    release_close = asyncio.Event()

    async def wait_closed():
        closing.set()
        await release_close.wait()

    writer = Mock(spec=asyncio.StreamWriter)
    writer.is_closing.return_value = False
    writer.transport = Mock()
    writer.wait_closed.side_effect = wait_closed
    relay._sinks["video1"].writer = writer

    reset_task = asyncio.create_task(relay._reset_all_sinks())
    await asyncio.wait_for(closing.wait(), 1)
    close_task = asyncio.create_task(relay.close_sinks())
    await asyncio.sleep(0)
    assert not close_task.done()
    release_close.set()
    await asyncio.wait_for(asyncio.gather(reset_task, close_task), 1)
    assert relay._sinks["video1"].closed is True
    assert relay._sinks_closed is True


async def test_flv_sink_backoff_and_close_sinks_keep_motion_video_until_stop(monkeypatch):
    avc = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x02\x67\x42\x01\x00\x01\x68"
    idr = b"\x17\x01\x00\x00\x00" + _avcc_nalus(b"\x65\x88\x00")
    p_frame = b"\x27\x01\x00\x00\x00" + _avcc_nalus(b"\x41\x9a\x00")
    upstream = asyncio.StreamReader()

    async def fake_exec(*_args, **_kwargs):
        stderr = asyncio.StreamReader()
        stderr.feed_eof()
        return SimpleNamespace(stdout=upstream, stderr=stderr, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    peer_closed = asyncio.Event()

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # Read the bootstrap bytes, then drop the socket to trigger #332 reconnect backoff.
        await reader.read(64)
        writer.close()
        await writer.wait_closed()
        peer_closed.set()

    async with await asyncio.start_server(handle_ingest, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        relay = aiport_flv.FlvStreamRelay(
            ffmpeg_path="ffmpeg", device_id="CAM_SEAM", rtsp_url="rtsp://192.0.2.10/stream",
            destination=f"tcp://127.0.0.1:{port}", include_audio=False,
        )
        video = relay.motion_video = MotionVideoBuffer()
        video.enabled = True
        relay.start()
        feeder = None
        replay_writer = SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock())
        try:
            async with asyncio.timeout(2):
                while relay._sinks["video1"].writer is None:
                    await asyncio.sleep(0.01)
            upstream.feed_data(
                b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
                + aiport_flv.build_flv_tag(9, avc, 0, extended=False)
                + aiport_flv.build_flv_tag(9, idr, 33, extended=False)
            )
            await asyncio.wait_for(peer_closed.wait(), 2)
            async with asyncio.timeout(2):
                while not (
                    (reader := relay._sinks["video1"].reader) is None
                    or reader.at_eof()
                    or reader.exception() is not None
                ):
                    await asyncio.sleep(0.01)
            # Trigger EOF detection on the next frame; Protect sink backs off without resetting motion_video.
            epoch = video.epoch
            upstream.feed_data(aiport_flv.build_flv_tag(9, p_frame, 66, extended=False))
            async with asyncio.timeout(2):
                while relay.last_stream_clock_ms != 66:
                    await asyncio.sleep(0.01)
            assert relay._sinks["video1"].writer is None
            assert relay._sinks["video1"].backoff > aiport_flv._SINK_INITIAL_BACKOFF_SECONDS
            assert video.epoch is epoch and [p.stream_ms for p in video._packets] == [33, 66]

            # Prompt close_sinks() closes Protect ingest permanently while keeping motion_video + replay alive.
            replay = video.replay(0, 1.0)
            assert replay is not None
            feeder = asyncio.create_task(replay.feed(replay_writer))  # type: ignore[arg-type]
            await relay.close_sinks()
            assert relay._sinks_closed is True and relay.running is False
            assert video.epoch is epoch
            upstream.feed_data(aiport_flv.build_flv_tag(9, p_frame, 99, extended=False))
            async with asyncio.timeout(2):
                while relay.last_stream_clock_ms != 99:
                    await asyncio.sleep(0.01)
            assert [p.stream_ms for p in video._packets] == [33, 66, 99]
            assert not feeder.done()
        finally:
            await relay.stop()
        assert video.epoch is not epoch
        assert feeder is not None
        await asyncio.wait_for(feeder, 2)
        replay_writer.close.assert_called_once()
        assert replay.source_ended is True


async def test_ui_stream_control_pairs_unifi_camera_from_protect_restream(
    tmp_path: Path, monkeypatch
):
    """Non-AI UniFi cameras pair via UiStreamControl, which carries ip/port/uri, not a URL."""
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    monkeypatch.setattr(svc, "_ensure_analyzer", lambda cam: None)
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())

    pair = {
        "streaming": True,
        "ip": "192.0.2.1",
        "port": "7447",
        "uri": "streamtoken",
        "deviceID": "aabbccddeeff",
        "width": 1920,
        "height": 1080,
        "fps": 30,
    }
    reply = await svc._dispatch_rpc("UiStreamControl", pair)
    assert reply == {"status": "started", "usedPoints": 3}
    cam = svc._cameras["AABBCCDDEEFF"]
    assert cam.stream_url == "rtsp://192.0.2.1:7447/streamtoken"
    assert (cam.width, cam.height, cam.fps) == (1920, 1080, 30)

    listed = (await svc._dispatch_rpc("GetStreamList", {}))["list"]
    assert listed == [
        {
            "deviceID": "AABBCCDDEEFF",
            "points": 3,
            "streamUrl": "rtsp://192.0.2.1:7447/streamtoken",
            "type": "ui",
            "ip": "192.0.2.1",
            "port": "7447",
            "uri": "streamtoken",
        }
    ]

    # ONVIF cameras paired alongside keep their own type
    await svc._dispatch_rpc(
        "OnvifStreamControl",
        {"deviceID": "112233445566", "streaming": True, "streamUrl": "rtsp://192.0.2.2/live"},
    )
    types = {e["deviceID"]: e["type"] for e in (await svc._dispatch_rpc("GetStreamList", {}))["list"]}
    assert types == {"AABBCCDDEEFF": "ui", "112233445566": "onvif"}

    # IPv6 restream addresses are bracketed
    await svc._dispatch_rpc(
        "UiStreamControl", {**pair, "deviceID": "AABBCCDDEE00", "ip": "2001:db8::1"}
    )
    assert svc._cameras["AABBCCDDEE00"].stream_url == "rtsp://[2001:db8::1]:7447/streamtoken"

    # Unpairing stops it like an ONVIF camera
    reply = await svc._dispatch_rpc(
        "UiStreamControl", {"streaming": False, "deviceID": "AABBCCDDEEFF"}
    )
    assert reply == {"status": "stopped", "usedPoints": 6}
    assert "AABBCCDDEEFF" not in svc._cameras

    # Without a restream address there is nothing to pull, so it errors instead of pairing
    reply = await svc._dispatch_rpc(
        "UiStreamControl", {"streaming": True, "deviceID": "AABBCCDDEE11"}
    )
    assert reply == {"status": "error", "description": "missing streamUrl"}
    assert "AABBCCDDEE11" not in svc._cameras


@pytest.mark.parametrize(
    ("ip", "expected"),
    [
        ("192.0.2.1", "rtsps://192.0.2.1:7441/streamtoken"),
        ("2001:db8::1", "rtsps://[2001:db8::1]:7441/streamtoken"),
    ],
)
async def test_ui_stream_control_restream_tls_pulls_protect_rtsps(
    tmp_path: Path, monkeypatch, ip: str, expected: str
):
    """aiport.restream_tls pulls the same stream token from Protect's RTSPS restream on 7441."""
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.restream_tls = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    monkeypatch.setattr(svc, "_ensure_analyzer", lambda cam: None)
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())

    pair = {"streaming": True, "ip": ip, "port": "7447", "uri": "streamtoken", "deviceID": "aabbccddeeff"}
    reply = await svc._dispatch_rpc("UiStreamControl", pair)
    assert reply == {"status": "started", "usedPoints": 3}
    assert svc._cameras["AABBCCDDEEFF"].stream_url == expected

    # Protect's own restream details are still reported back unchanged.
    (entry,) = (await svc._dispatch_rpc("GetStreamList", {}))["list"]
    assert (entry["type"], entry["port"], entry["uri"]) == ("ui", "7447", "streamtoken")

    # ONVIF cameras keep the URL Protect sent.
    await svc._dispatch_rpc(
        "OnvifStreamControl",
        {"deviceID": "112233445566", "streaming": True, "streamUrl": "rtsp://192.0.2.2/live"},
    )
    assert svc._cameras["112233445566"].stream_url == "rtsp://192.0.2.2/live"


def test_aiport_restream_tls_defaults_off_and_env_override(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path / "state"))
    assert load_config().aiport.restream_tls is False
    monkeypatch.setenv("KEYSTONE_AIPORT_RESTREAM_TLS", "true")
    assert load_config().aiport.restream_tls is True


async def test_aiport_accepts_launchd_socket(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())
    monkeypatch.setattr(svc, "_run_loop", AsyncMock())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        monkeypatch.setattr(aiport, "activated_sockets", lambda name: [listener])
        await svc.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"https://127.0.0.1:{port}/", ssl=False) as response:
                    assert response.status == 404
        finally:
            await svc.stop()
        assert listener.fileno() == -1


async def test_aiport_macos_privileged_port_reports_launchd_guidance(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())
    monkeypatch.setattr(aiport, "activated_sockets", lambda name: [])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(web.TCPSite, "start", AsyncMock(side_effect=PermissionError))
    with pytest.raises(PermissionError, match="macos install-daemons"):
        await svc.start()
    assert not svc._mgmt_runner.sites


async def test_factory_reset_rpc_clears_adoption_pairings_and_sessions(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]

    svc.store.state.update(
        {
            "adopted": True,
            "management": {
                "token": "tok",
                "hosts": ["192.0.2.10:7442"],
                "protocol": "wss",
            },
            "credential": {"username": "ui", "scheme": "sha512-crypt", "crypt_hash": "$6$abc"},
        }
    )
    svc.store.save()
    svc._sessions["session-id"] = 0.0
    svc.authenticated = True

    analyzer = asyncio.create_task(asyncio.sleep(3600))
    svc._cameras["CAM1"] = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/stream"
    )
    svc._cameras["CAM1"].analyzer_task = analyzer

    reply = await svc._dispatch_rpc("factoryReset", {})
    assert reply.pop("_resetCommitted") is True
    assert reply == {"status": "ok"}
    assert svc.store.adopted is False
    assert "management" not in svc.store.state
    assert "credential" not in svc.store.state
    assert svc._cameras == {}
    assert analyzer.cancelled()
    assert svc._sessions == {}
    assert svc.authenticated is False
    await svc.stop()


async def test_factory_reset_reply_wire_shape_and_wake(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()

    sent: list[dict[str, Any]] = []
    send_started = asyncio.Event()
    release_send = asyncio.Event()

    class _GatedWS:
        closed = False

        async def send_str(self, data: str) -> None:
            send_started.set()
            await release_send.wait()
            sent.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

    svc._ws = _GatedWS()  # type: ignore[assignment]
    task = asyncio.create_task(
        svc._handle_msg(
            {
                "functionName": "factoryReset",
                "messageId": 7,
                "responseExpected": True,
                "payload": {},
            },
            svc._state_epoch,
            svc._adoption_generation,
        )
    )
    await asyncio.wait_for(send_started.wait(), timeout=2)
    # State is committed before the reply is attempted.
    assert svc.store.adopted is False
    release_send.set()
    await asyncio.wait_for(task, timeout=2)

    assert len(sent) == 1
    frame = sent[0]
    assert frame["functionName"] == "factoryReset"
    assert frame["inResponseTo"] == 7
    assert frame["responseExpected"] is False
    assert frame["payload"] == {"status": "ok"}
    assert svc._wake.is_set()
    await svc.stop()


async def test_factory_reset_without_response_or_failed_send_still_wakes(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]

    class _QuietWS:
        closed = False

        async def send_str(self, data: str) -> None:
            raise AssertionError("unexpected send")

        async def close(self) -> None:
            self.closed = True

    svc.store.state["adopted"] = True
    svc.store.save()
    svc._ws = _QuietWS()  # type: ignore[assignment]
    await svc._handle_msg(
        {"functionName": "factoryReset", "messageId": 7, "responseExpected": False, "payload": {}},
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert svc.store.adopted is False
    assert svc._wake.is_set()

    class _FailingWS:
        closed = False

        async def send_str(self, data: str) -> None:
            raise ConnectionResetError("closed")

        async def close(self) -> None:
            self.closed = True

    svc.store.state["adopted"] = True
    svc.store.save()
    svc._wake.clear()
    svc._ws = _FailingWS()  # type: ignore[assignment]
    await svc._handle_msg(
        {"functionName": "factoryReset", "messageId": 7, "responseExpected": True, "payload": {}},
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert svc.store.adopted is False
    assert svc._wake.is_set()
    await svc.stop()


async def test_factory_reset_notifies_on_reset_callback(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    called = 0

    def on_reset() -> None:
        nonlocal called
        called += 1

    svc = AiPortService(
        cfg,
        expected_fingerprint="0" * 64,
        detector=_FakeDetector(),  # type: ignore[arg-type]
        on_reset=on_reset,
    )

    class _QuietWS:
        closed = False

        async def send_str(self, data: str) -> None:
            pass

        async def close(self) -> None:
            self.closed = True

    svc.store.state["adopted"] = True
    svc.store.save()
    svc._ws = _QuietWS()  # type: ignore[assignment]
    await svc._handle_msg(
        {"functionName": "factoryReset", "messageId": 7, "responseExpected": False, "payload": {}},
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert called == 1
    await svc.stop()


async def test_factory_reset_reader_commits_before_close(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()

    send_started = asyncio.Event()
    release_send = asyncio.Event()

    class _FrameWS:
        def __init__(self, frames: list[Any]) -> None:
            self.frames = list(frames)
            self.closed = False
            self.protocol = "secure_transfer"
            self.sent: list[dict[str, Any]] = []
            self.peer_eof = asyncio.Event()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc: Any) -> None:
            self.closed = True

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.frames:
                return self.frames.pop(0)
            await self.peer_eof.wait()
            raise StopAsyncIteration

        async def send_str(self, data: str) -> None:
            frame = json.loads(data)
            self.sent.append(frame)
            if frame.get("functionName") == "factoryReset":
                send_started.set()
                await release_send.wait()

        async def close(self) -> None:
            self.closed = True

    frame = SimpleNamespace(
        type=aiohttp.WSMsgType.TEXT,
        data=json.dumps(
            {
                "functionName": "factoryReset",
                "messageId": 7,
                "responseExpected": True,
                "payload": {},
            }
        ),
    )
    ws = _FrameWS([frame])

    class _FakeSession:
        closed = False

        async def ws_connect(self, *args: Any, **kwargs: Any) -> _FrameWS:
            return ws

        async def close(self) -> None:
            self.closed = True

    svc._session = _FakeSession()  # type: ignore[assignment]
    task = asyncio.create_task(svc._connect_once())
    await asyncio.wait_for(send_started.wait(), timeout=2)
    # The reader is blocked on the reply send, not on peer EOF.
    assert not task.done()
    assert svc.store.adopted is False
    release_send.set()
    await asyncio.wait_for(task, timeout=2)

    assert ws.closed is True
    replies = [frame for frame in ws.sent if frame.get("inResponseTo") == 7]
    assert replies and replies[0]["payload"] == {"status": "ok"}
    await svc.stop()


async def test_connect_once_times_out_a_stalled_handshake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    monkeypatch.setattr(aiport, "WS_HANDSHAKE_TIMEOUT_S", 0.05)

    class _StalledSession:
        closed = False

        async def ws_connect(self, *args: Any, **kwargs: Any) -> Any:
            await asyncio.Event().wait()  # The controller never answers the upgrade.

        async def close(self) -> None:
            self.closed = True

    svc._session = _StalledSession()  # type: ignore[assignment]
    task = asyncio.create_task(svc._connect_once())
    done, _ = await asyncio.wait({task}, timeout=2)
    assert task in done, "_connect_once still waiting on a stalled handshake"
    with pytest.raises(TimeoutError):
        task.result()
    assert svc.connected is False
    await svc.stop()


async def test_factory_reset_rejects_stale_rpc_mutations(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state.update(
        {
            "adopted": True,
            "management": {"token": "tok", "hosts": ["192.0.2.10:7442"], "protocol": "wss"},
            "credential": {"username": "ui", "scheme": "sha512-crypt", "crypt_hash": "$6$abc"},
        }
    )
    svc.store.save()
    stale_epoch = svc._state_epoch
    await svc._factory_reset()
    assert svc.store.adopted is False

    reply = await svc._dispatch_rpc("ubnt_avclient_paramAgreement", {}, stale_epoch)
    assert reply == {"status": "error", "description": "device reset"}
    assert svc.store.adopted is False

    reply = await svc._dispatch_rpc(
        "OnvifStreamControl",
        {"deviceID": "CAM1", "streaming": True, "streamUrl": "rtsp://192.0.2.5/live"},
        stale_epoch,
    )
    assert reply == {"status": "error", "description": "device reset"}
    assert svc._cameras == {}

    reply = await svc._dispatch_rpc(
        "UpdateUsernamePassword",
        {"username": "ui", "password": "Stale#123"},
        stale_epoch,
    )
    assert reply == {"status": "error", "description": "device reset"}
    assert "credential" not in svc.store.state
    await svc.stop()


async def test_factory_reset_cleanup_retains_cameras_until_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    task = asyncio.create_task(svc._factory_reset())
    await asyncio.wait_for(started.wait(), timeout=2)
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(cam)] is cam
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(cam)] is cam
    assert svc._resetting is False
    release.set()
    await svc.stop()
    assert svc._retiring_cameras == {}
    assert "CAM1" not in svc._cameras


async def test_factory_reset_cleanup_keeps_fresh_pairing_for_same_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    svc._cameras["CAM1"] = old

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    task = asyncio.create_task(svc._factory_reset())
    await asyncio.wait_for(started.wait(), timeout=2)
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(old)] is old

    fresh = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/new")
    svc._cameras["CAM1"] = fresh
    release.set()
    await asyncio.wait_for(task, timeout=2)
    assert svc._cameras["CAM1"] is fresh
    assert id(old) not in svc._retiring_cameras
    await svc.stop()
    assert svc._retiring_cameras == {}
    assert svc._cameras == {}


async def test_aiport_login_rejects_epoch_change_during_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    req = make_mocked_request(
        "POST", "/api/1.2/login", headers={"Content-Type": "application/json"}
    )
    req.json = lambda: asyncio.sleep(0, result={"username": "ubnt", "password": "ubnt"})  # type: ignore[method-assign]

    async def stale_verify(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        svc._state_epoch += 1
        return True, 0

    monkeypatch.setattr(svc._auth_limiter, "verify_password", stale_verify)
    resp = await svc._http_login(req)
    assert resp.status == 409
    assert svc._sessions == {}
    await svc.stop()


async def test_aiport_login_rejects_while_reset_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    req = make_mocked_request(
        "POST", "/api/1.2/login", headers={"Content-Type": "application/json"}
    )
    req.json = lambda: asyncio.sleep(0, result={"username": "ubnt", "password": "ubnt"})  # type: ignore[method-assign]

    async def valid_verify(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        return True, 0

    monkeypatch.setattr(svc._auth_limiter, "verify_password", valid_verify)
    svc._resetting = True
    resp = await svc._http_login(req)
    assert resp.status == 409
    assert svc._sessions == {}
    await svc.stop()


async def test_failed_port_reset_keeps_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    epoch = svc._state_epoch
    generation = svc._adoption_generation
    sent: list[dict[str, Any]] = []

    class _WS:
        closed = False

        async def send_str(self, data: str) -> None:
            sent.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

    def fail(_state: dict) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(svc.store, "_save_state", fail)
    svc._ws = _WS()  # type: ignore[assignment]
    committed = await svc._handle_msg(
        {
            "functionName": "factoryReset",
            "messageId": 7,
            "responseExpected": True,
            "payload": {},
        },
        epoch,
        generation,
    )
    assert committed is False
    assert svc._state_epoch == epoch
    assert svc._adoption_generation == generation
    assert svc._resetting is False
    assert not svc._wake.is_set()
    assert sent
    assert sent[0]["payload"]["status"] == "error"
    await svc.stop()


async def test_camera_cleanup_attempts_all_after_one_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam1 = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/one")
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://192.0.2.5/two")
    svc._cameras["CAM1"] = cam1
    svc._cameras["CAM2"] = cam2
    calls: list[str] = []

    async def failing_stop(camera: PairedCameraState) -> None:
        calls.append(camera.device_id)
        if camera.device_id == "CAM1":
            raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    assert await svc._clear_camera_pipelines() is False
    assert sorted(calls) == ["CAM1", "CAM2"]
    # CAM1 failed and remains registered for retry; CAM2 succeeded and was removed.
    assert svc._retiring_cameras.get(id(cam1)) is cam1
    assert id(cam2) not in svc._retiring_cameras
    assert svc._retiring_tasks.get(id(cam1)) is not None

    async def working_stop(camera: PairedCameraState) -> None:
        calls.append(camera.device_id)

    monkeypatch.setattr(svc, "_stop_camera_pipelines", working_stop)
    await svc._clear_camera_pipelines()
    assert svc._retiring_cameras == {}
    assert svc._retiring_tasks == {}
    await svc.stop()


async def test_unpair_cancellation_retains_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    task = asyncio.create_task(
        svc._dispatch_rpc("OnvifStreamControl", {"deviceID": "CAM1", "streaming": False})
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(cam)] is cam
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The service-owned retirement survives the canceled RPC.
    assert svc._retiring_cameras[id(cam)] is cam
    release.set()
    await svc.stop()
    assert svc._retiring_cameras == {}
    assert svc._retiring_tasks == {}


async def test_ready_emitter_skips_replaced_pairing(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    replacement = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/new", audio=False
    )
    svc._cameras["CAM1"] = old
    sent: list[tuple[str, dict[str, Any]]] = []

    async def fake_send(fn: str, payload: dict[str, Any] | None = None, **_kw: Any) -> int:
        sent.append((fn, dict(payload or {})))
        return 1

    svc._send_msg = fake_send  # type: ignore[method-assign]
    task = asyncio.create_task(svc._emit_camera_ready(old))
    svc._cameras["CAM1"] = replacement
    await task
    assert sent == []


async def test_superseded_param_agreement_keeps_replacement_token(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state.update(
        {
            "adopted": False,
            "management": {
                "token": "replacement",
                "hosts": ["192.0.2.10:7442"],
                "protocol": "wss",
            },
        }
    )
    svc.store.save()
    old_generation = svc._adoption_generation
    svc._adoption_generation += 1
    reply = await svc._dispatch_rpc(
        "ubnt_avclient_paramAgreement", {}, svc._state_epoch, old_generation
    )
    assert reply == {"status": "error", "description": "connection superseded"}
    assert svc.store.adopted is False
    assert svc.store.state["management"]["token"] == "replacement"
    assert svc.authenticated is False
    await svc.stop()


async def test_superseded_port_reset_is_ignored(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    old_generation = svc._adoption_generation
    svc._adoption_generation += 1
    reply = await svc._dispatch_rpc("factoryReset", {}, svc._state_epoch, old_generation)
    assert reply == {"status": "error", "description": "connection superseded"}
    assert svc.store.adopted is True
    assert svc._state_epoch == 0
    assert svc._resetting is False
    await svc.stop()


async def test_concurrent_camera_cleanups_share_one_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._cameras["CAM1"] = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/live"
    )
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    first = asyncio.create_task(svc._clear_camera_pipelines())
    await asyncio.wait_for(started.wait(), timeout=2)
    second = asyncio.create_task(svc._clear_camera_pipelines())
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)
    assert calls == 1
    assert svc._retiring_cameras == {}
    assert svc._retiring_tasks == {}
    await svc.stop()


async def test_stop_flushes_cameras_before_closing_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._cameras["CAM1"] = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/live"
    )
    seen_open: list[bool] = []

    async def record_stop(camera: PairedCameraState) -> None:
        seen_open.append(svc._ws is not None and not svc._ws.closed)

    monkeypatch.setattr(svc, "_stop_camera_pipelines", record_stop)

    class _FakeWS:
        closed = False

        async def close(self) -> None:
            self.closed = True

    svc._ws = _FakeWS()  # type: ignore[assignment]
    await svc.stop()
    assert seen_open == [True]
    assert svc._cameras == {}
    assert svc._retiring_cameras == {}


async def test_camera_stop_propagates_caller_cancellation(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    started = asyncio.Event()

    async def child() -> None:
        started.set()
        await asyncio.sleep(3600)

    cam.analyzer_task = asyncio.create_task(child())
    task = asyncio.create_task(svc._stop_camera_pipelines(cam))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cam.analyzer_task is None


@pytest.mark.parametrize("stop_service", [False, True])
async def test_stop_closes_flv_before_audio_flush(tmp_path: Path, monkeypatch, stop_service):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    main = cam.relay = SimpleNamespace(close_sinks=AsyncMock(), stop=AsyncMock())
    sub = cam.substream_relay = SimpleNamespace(close_sinks=AsyncMock(), stop=AsyncMock(), bytes_sent=0)
    ws = svc._ws = SimpleNamespace(closed=False, close=AsyncMock())
    audio_started = asyncio.Event()
    release_audio = asyncio.Event()

    async def flush_audio(_cam):
        audio_started.set()
        await release_audio.wait()

    monkeypatch.setattr(svc, "_stop_audio_vad", flush_audio)
    if stop_service:
        svc._cameras[cam.device_id] = cam
        other_relay = SimpleNamespace(close_sinks=AsyncMock(), stop=AsyncMock())
        retiring = PairedCameraState(device_id="CAM2", stream_url=cam.stream_url, relay=other_relay)
        svc._retiring_cameras[id(retiring)] = retiring
        stop = asyncio.create_task(svc.stop())
    else:
        stop = asyncio.create_task(svc._stop_camera_pipelines(cam))
    try:
        await asyncio.wait_for(audio_started.wait(), timeout=1)
        main.close_sinks.assert_awaited()
        sub.close_sinks.assert_awaited()
        if stop_service:
            other_relay.close_sinks.assert_awaited()
        assert cam.relay is main
        assert svc._ws is ws and not ws.closed
        ws.close.assert_not_awaited()
        assert not stop.done()
    finally:
        release_audio.set()
        await asyncio.wait_for(stop, timeout=1)
    if stop_service:
        ws.close.assert_awaited_once()
        assert svc._ws is None


async def test_stop_closes_flv_sinks_before_stopping_motion_listener(tmp_path: Path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.camera_motion_events = "auto"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    main = cam.relay = SimpleNamespace(close_sinks=AsyncMock(), stop=AsyncMock())
    sub = cam.substream_relay = SimpleNamespace(close_sinks=AsyncMock(), stop=AsyncMock(), bytes_sent=0)
    listener_stopping = asyncio.Event()
    release_listener = asyncio.Event()

    async def slow_stop_listener(_cam):
        listener_stopping.set()
        await release_listener.wait()

    monkeypatch.setattr(svc, "_stop_motion_listener", slow_stop_listener)
    stop = asyncio.create_task(svc._stop_camera_pipelines(cam))
    try:
        await asyncio.wait_for(listener_stopping.wait(), timeout=1)
        main.close_sinks.assert_awaited_once()
        sub.close_sinks.assert_awaited_once()
        assert not stop.done()
    finally:
        release_listener.set()
        await asyncio.wait_for(stop, timeout=1)

    # Stopping while a UI stream control call awaits _stop_motion_listener must not start pipelines.
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://192.0.2.6/live")
    cam2_relay = cam2.relay = SimpleNamespace(
        start=Mock(), close_sinks=AsyncMock(), stop=AsyncMock(), avc_incompatible=False
    )
    cam2.motion_listener = asyncio.create_task(asyncio.sleep(3600))
    svc._cameras[cam2.device_id] = cam2
    listener_stopping.clear()
    release_listener.clear()
    ensure_analyzer = Mock()
    sync_audio = AsyncMock()
    monkeypatch.setattr(svc, "_ensure_analyzer", ensure_analyzer)
    monkeypatch.setattr(svc, "_sync_audio_vad", sync_audio)
    control = asyncio.create_task(
        svc._handle_onvif_stream_control(
            {"deviceID": cam2.device_id, "streamUrl": cam2.stream_url, "audio": True},
            onvif=False,
        )
    )
    try:
        await asyncio.wait_for(listener_stopping.wait(), timeout=1)
        await svc.close_flv_sinks()
    finally:
        release_listener.set()
        reply = await asyncio.wait_for(control, timeout=1)
        cam2.motion_listener.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cam2.motion_listener
    assert reply == {"status": "error", "description": "AI Port is stopping"}
    cam2_relay.close_sinks.assert_awaited_once()
    ensure_analyzer.assert_not_called()
    sync_audio.assert_not_awaited()


async def test_port_reset_barrier_held_through_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()

    send_started = asyncio.Event()
    release_send = asyncio.Event()

    class _GatedWS:
        closed = False

        async def send_str(self, data: str) -> None:
            frame = json.loads(data)
            if frame.get("functionName") == "factoryReset":
                send_started.set()
                await release_send.wait()

        async def close(self) -> None:
            self.closed = True

    svc._ws = _GatedWS()  # type: ignore[assignment]
    task = asyncio.create_task(
        svc._handle_msg(
            {
                "functionName": "factoryReset",
                "messageId": 7,
                "responseExpected": True,
                "payload": {},
            },
            svc._state_epoch,
            svc._adoption_generation,
        )
    )
    await asyncio.wait_for(send_started.wait(), timeout=2)
    assert svc._resetting is True

    req = make_mocked_request(
        "POST", "/api/1.2/login", headers={"Content-Type": "application/json"}
    )
    req.json = lambda: asyncio.sleep(0, result={"username": "ubnt", "password": "ubnt"})  # type: ignore[method-assign]

    async def valid_verify(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        return True, 0

    monkeypatch.setattr(svc._auth_limiter, "verify_password", valid_verify)
    resp = await svc._http_login(req)
    assert resp.status == 409
    assert svc._sessions == {}

    release_send.set()
    assert await asyncio.wait_for(task, timeout=2) is True
    assert svc._resetting is False
    await svc.stop()


async def test_reset_airport_streams_reports_teardown_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam

    async def failing_stop(camera: PairedCameraState) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    reply = await svc._dispatch_rpc("ResetAIPortStreams", {}, svc._state_epoch)
    assert reply == {"status": "error", "description": "camera teardown failed"}
    assert svc._retiring_cameras.get(id(cam)) is cam
    await svc.stop()


async def test_factory_reset_cleanup_failure_reports_error_but_retires_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam
    sent: list[dict[str, Any]] = []

    class _WS:
        closed = False

        async def send_str(self, data: str) -> None:
            sent.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

    async def failing_stop(camera: PairedCameraState) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    svc._ws = _WS()  # type: ignore[assignment]
    committed = await svc._handle_msg(
        {
            "functionName": "factoryReset",
            "messageId": 7,
            "responseExpected": True,
            "payload": {},
        },
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert committed is True
    assert svc.store.adopted is False
    assert sent[0]["payload"] == {
        "status": "error",
        "description": "camera teardown failed",
    }
    assert "_resetCommitted" not in sent[0]["payload"]
    await svc.stop()


async def test_repeated_unpair_joins_pending_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    first = asyncio.create_task(
        svc._dispatch_rpc("OnvifStreamControl", {"deviceID": "CAM1", "streaming": False})
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    second = asyncio.create_task(
        svc._dispatch_rpc("OnvifStreamControl", {"deviceID": "CAM1", "streaming": False})
    )
    await asyncio.sleep(0)
    assert not second.done()
    release.set()
    first_reply, second_reply = await asyncio.gather(first, second)
    assert first_reply["status"] == "stopped"
    assert second_reply["status"] == "stopped"
    assert calls == 1
    assert svc._retiring_cameras == {}
    await svc.stop()


def test_replacement_audio_tracker_skips_retired_event_ids(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    old.audio_tracker = svc._new_audio_tracker(old)
    old.audio_tracker.event_id = 5
    svc._retiring_cameras[id(old)] = old
    replacement = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/new")
    tracker = svc._new_audio_tracker(replacement)
    assert tracker.event_id == 5


async def test_unpair_waits_for_all_retirements_for_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    active = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/active")
    svc._cameras["CAM1"] = active
    started_old = asyncio.Event()
    started_active = asyncio.Event()
    release_old = asyncio.Event()
    release_active = asyncio.Event()
    calls: list[PairedCameraState] = []

    async def slow_stop(camera: PairedCameraState) -> None:
        calls.append(camera)
        if camera is old:
            started_old.set()
            await release_old.wait()
            raise RuntimeError("old teardown failed")
        started_active.set()
        await release_active.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    async with svc._cameras_lock:
        svc._retiring_cameras[id(old)] = old
        svc._ensure_retirement_task_locked(old)

    task = asyncio.create_task(svc._retire_camera("CAM1", svc._state_epoch))
    await asyncio.wait_for(started_old.wait(), timeout=2)
    await asyncio.wait_for(started_active.wait(), timeout=2)
    assert not task.done()
    release_active.set()
    await asyncio.sleep(0)
    assert not task.done()
    release_old.set()
    result = await asyncio.wait_for(task, timeout=2)
    assert result is False
    assert len(calls) == 2
    assert svc._retiring_cameras.get(id(old)) is old
    assert "CAM1" not in svc._cameras
    assert await svc.stop() is False


async def test_stop_reports_incomplete_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam

    async def failing_stop(camera: PairedCameraState) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    assert await svc.stop() is False
    assert svc._retiring_cameras.get(id(cam)) is cam


async def test_stop_invalidates_epoch_before_camera_name_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._camera_names_task = asyncio.create_task(asyncio.sleep(3600))
    observed: dict[str, object] = {}

    async def fake_join(task: asyncio.Task[None]) -> None:
        observed["stopping"] = svc._stopping
        observed["epoch"] = svc._state_epoch
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    monkeypatch.setattr(aiport, "join_cancelled_task", fake_join)
    assert await svc.stop() is True
    assert observed == {"stopping": True, "epoch": 1}


async def test_stop_reports_success_after_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    calls = 0

    async def flaky_cleanup(epoch: int | None = None) -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    monkeypatch.setattr(svc, "_clear_camera_pipelines", flaky_cleanup)
    assert await svc.stop() is True
    assert calls == 2


@pytest.mark.parametrize(("width", "height", "threads"), [(1920, 1080, "2"), (3840, 2160, "4")])
async def test_analyzer_loop_passes_camera_size_to_decoder_threads(tmp_path, monkeypatch, width, height, threads):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "none"
    cam.width, cam.height = width, height
    launched = []

    async def fake_exec(*args, **kwargs):
        launched.append(args)
        svc._cameras.clear()
        raise OSError("test finished")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=10)
    args = launched[0]
    assert args[args.index("-threads") + 1] == threads


@pytest.mark.parametrize("mode", ["auto", "off"])
async def test_pair_auto_or_off_without_camera_config(tmp_path, monkeypatch, mode):
    svc, _ = _analyzer_camera(tmp_path)
    svc._cameras.clear()
    svc.config.aiport.camera_motion_events = mode
    mac = "00005E005301"
    pair = {"deviceID": mac, "streamUrl": "rtsp://viewer:sample@192.0.2.10/video", "streaming": True}
    monkeypatch.setattr(svc, "_analyze_camera_loop", lambda _: asyncio.Event().wait())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    resolve = AsyncMock(return_value=URL("https://192.0.2.10/events"))
    monkeypatch.setattr(aiport, "discover_events", resolve)

    async def listen(resolver, callback, **kw):
        assert await resolver(None) == URL("https://192.0.2.10/events")
        assert (kw["username"], kw["password"]) == ("viewer", "sample")
        kw["on_status"]("subscribed")
        await callback(False, None)
        await asyncio.Event().wait()

    sub = AsyncMock(side_effect=listen)
    monkeypatch.setattr(aiport, "listen_motion", sub)
    if mode == "off":
        svc.config.aiport.onvif_motion_sources[mac] = OnvifMotionSource("https://192.0.2.10/events")
    await svc._dispatch_rpc("OnvifStreamControl", pair)
    await svc._dispatch_rpc("OnvifStreamControl", pair)
    await asyncio.sleep(0)
    cam = svc._cameras[mac]
    if mode == "auto":
        resolve.assert_awaited_once_with(None, URL(pair["streamUrl"]), mac)
        assert cam.motion_subscription == "subscribed"
        assert not cam.motion_edges and not cam.camera_motion_selected
        assert svc.status()["pairedCameras"][0]["motionSource"] == "frames"
    else:
        sub.assert_not_awaited()
        resolve.assert_not_awaited()
    await svc._dispatch_rpc("OnvifStreamControl", {**pair, "streaming": False})
    await svc._dispatch_rpc("UiStreamControl", pair)
    await asyncio.sleep(0)
    assert svc._cameras[mac].motion_listener is None
    await svc._dispatch_rpc("UiStreamControl", {**pair, "streaming": False})


async def test_one_sensor_interval_across_first_recording_clock(tmp_path, monkeypatch):
    mac = "00005E005301"
    svc, cam = _analyzer_camera(tmp_path, device_id=mac, camera_motion_events="auto")
    svc._started_at = 80
    now = 100
    cam.motion_uses_relay_clock = True
    svc.config.aiport.onvif_motion_sources[mac] = OnvifMotionSource("http://192.0.2.10/events")
    callback = asyncio.get_running_loop().create_future()

    async def listen(_url, observe, *, on_status, **_kwargs):
        on_status("subscribed")
        callback.set_result(observe)
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    gate = SimpleNamespace(scene_transition=False, has_motion=lambda _: True,
                           box_has_motion=lambda _: True, box_has_foreground=lambda _: True)
    monkeypatch.setattr(aiport, "MotionGate", lambda **_kwargs: gate)
    vehicle = Detection("vehicle", .97, (100, 100, 300, 400), (.1, .1, .4, .5))
    monkeypatch.setattr(svc.detector, "detect", AsyncMock(side_effect=lambda _, **_kwargs: [vehicle] if now > 100 else []))
    events = []

    async def publish(_cam, event):
        events.append(event)

    monkeypatch.setattr(svc, "_emit_smart_event", publish)
    svc._start_motion_listener(cam)
    notify = await asyncio.wait_for(callback, 2)
    first = True
    index = 0
    frame = _make_jpeg((195, 80, 100))

    async def read(_size):
        nonlocal first, index, now
        while cam.frames_analyzed < index:
            await asyncio.sleep(0)
        now = 100 + index
        if index == 0:
            await notify(False, now * 1000)
        if index == 1:
            await notify(True, now * 1000)
        if index == 4:
            # Protect has just requested the relay. Its first packets are still arriving.
            def clock_fn():
                return (now * 1000, 0 if first else 2000 + (now - 106) * 1000)

            cam.relay = SimpleNamespace(
                running=True, restarts=0,
                current_clocks=clock_fn, current_video_clocks=clock_fn,
            )
        if index == 6:
            first = False
        if index == 9:
            await notify(False, now * 1000)
        if index == 10:
            svc._cameras.clear()
            return b""
        index += 1
        return frame

    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    try:
        await asyncio.wait_for(svc._analyze_camera_loop(cam), 3)
    finally:
        await svc._stop_motion_listener(cam)
    assert [(e["edgeType"], e["clockWall"]) for e in events if e["edgeType"] in ("enter", "leave")] == [
        ("enter", 101000), ("leave", 109000),
    ]
    assert events[-1]["smartDetectSnapshots"]


@pytest.mark.parametrize("relay_restarts", [False, True])
async def test_camera_alarm_across_jpeg_sampler_eof(tmp_path, monkeypatch, relay_restarts):
    svc, cam = _analyzer_camera(tmp_path, device_id="00005E005301")
    now = 100
    cam.motion_uses_relay_clock = True
    def clock_fn():
        return (now * 1000, (now - 80) * 1000)

    cam.relay = SimpleNamespace(running=True, restarts=0, current_clocks=clock_fn, current_video_clocks=clock_fn)
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    send = AsyncMock(return_value=1)
    monkeypatch.setattr(svc, "_send_msg", send)
    cam.motion_subscription = "subscribed"
    cam.motion_listener = asyncio.create_task(asyncio.Event().wait())
    svc._motion_policies[cam.device_id] = BasicMotionPolicy((7,))
    cam.camera_motion_selected = True
    # While the alarm is OFF, both a decoder restart and changed pixels must stay idle.
    # A second EOF during ON must preserve the start until the real clear.
    samples = iter([(100, False), (101, "eof"), (103, "frame"), (104, True),
                    (105, "eof"), (107, "frame"), (108, False), (109, "end")])
    checkpoints = []

    async def read(_size):
        nonlocal now
        now, state = next(samples)
        checkpoints.append((now, cam.tracker.camera_motion, cam.detector_frames))
        if state == "end":
            svc._cameras.clear()
            return b""
        if state == "eof":
            if now == 105 and relay_restarts:
                cam.relay.restarts += 1
            return b""
        if isinstance(state, bool):
            cam.motion_edges.append((state, now * 1000))
        return _make_jpeg("white" if now % 2 else "black")

    proc = SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    try:
        await asyncio.wait_for(svc._analyze_camera_loop(cam), 6)
    finally:
        await svc._stop_motion_listener(cam)
    assert checkpoints[2:4] == [(103, False, 0), (104, False, 0)]
    assert checkpoints[5][1] is True
    assert (checkpoints[6][1] is None) == relay_restarts
    edges = [call.args[1] for call in send.await_args_list if call.args[0] == "EventSmartMotion"]
    assert [edge["clockWall"] for edge in edges] == ([] if relay_restarts else [104000, 108000])


@pytest.mark.parametrize(("linger", "deliver"), [(0, True), (2000, True), (3000, False)])
async def test_complete_pull_then_loss_before_the_next_frame(ordinary_camera, monkeypatch, linger, deliver):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", dict(settings, lingerEventStopMSec=linger))
    await frame(10_000)
    callback = asyncio.get_running_loop().create_future()

    async def listen(_target, observe, **_kwargs):
        callback.set_result(observe)
        await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    receipt = 16_000
    monkeypatch.setattr(svc, "_motion_clocks", lambda _: (receipt, receipt - 1000, receipt))
    monkeypatch.setattr(aiport, "time", SimpleNamespace(time=lambda: receipt / 1000, monotonic=lambda: receipt / 1000))
    svc._start_motion_listener(cam)
    observe = await asyncio.wait_for(callback, 1)
    try:
        await observe(True, 10_500)
        await observe(False, 14_200)
        receipt = 17_000
        await observe(None, None)
        await frame(19_000)
    finally:
        await svc._stop_motion_listener(cam)
    assert [c.args[1]["edgeType"] for c in send.await_args_list] == (["start", "stop"] if deliver else [])


async def test_ordinary_motion_serves_named_square_and_full_view(ordinary_camera, monkeypatch):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", settings)
    wide = Image.new("RGB", (960, 540), "green")
    wide.paste("red", (0, 0, 120, 540))
    wide.paste("blue", (840, 0, 960, 540))
    out = BytesIO()
    wide.save(out, "JPEG")
    cam.latest_frame = out.getvalue()
    await frame(10_000, (True, 10_000))
    cam.latest_frame = _make_jpeg("black")
    await frame(12_000)
    await frame(13_000, (False, 13_000))
    send.assert_not_awaited()

    async def send_with_cache(_fn, payload):
        assert svc.snapshots.get(payload["motionSnapshot"])
        assert svc.snapshots.get(payload["motionSnapshotFullFoV"])
        return 1

    send.side_effect = send_with_cache
    await frame(16_000)
    start, stop = [c.args[1] for c in send.await_args_list]
    assert (start["clockWall"], stop["clockWall"]) == (11_000, 16_000)
    assert start["clockBestWall"] == stop["clockBestWall"] == 10_000
    assert start["clockBestMonotonic"] == stop["clockBestMonotonic"] == 9_000
    assert start["motionSnapshot"] == stop["motionSnapshot"]
    assert start["motionSnapshotFullFoV"] == stop["motionSnapshotFullFoV"]
    uploaded = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", uploaded)
    for what, expected in (("motionSnapshot", (360, 360)), ("motionSnapshotFullFoV", (640, 360))):
        assert (start[what + "Width"], start[what + "Height"]) == expected
        name = start[what]
        result = await svc._handle_get_request({"what": what, "filename": name, "deviceID": cam.device_id,
                                                "uri": "https://192.0.2.1/upload"})
        assert result["statusCode"] == 200
        _, data, filename = uploaded.await_args.args
        assert name == filename
        with Image.open(BytesIO(data)) as jpeg:
            assert jpeg.size == expected
            red, green, blue = jpeg.getpixel((jpeg.width // 2, jpeg.height // 2))
            assert green > red + 50 and green > blue + 50
            if what == "motionSnapshotFullFoV":
                assert jpeg.getpixel((5, 5))[0] > 200 and jpeg.getpixel((jpeg.width - 5, 5))[2] > 200
            else:
                assert jpeg.getpixel((5, 5))[1] > 90


@pytest.mark.parametrize(("sample_time", "pictured"), [(14_000, True), (20_000, False)])
async def test_ordinary_short_pulse_uses_only_a_nearby_camera_frame(ordinary_camera, sample_time, pictured):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", dict(settings, lingerEventStartMSec=0, lingerEventStopMSec=0))
    cam.latest_frame = _make_jpeg("green")
    await frame(sample_time, (True, 13_100), (False, 13_600))
    assert [c.args[1]["edgeType"] for c in send.await_args_list] == ["start", "stop"]
    stop = send.await_args_list[-1].args[1]
    assert bool(stop["motionSnapshot"]) == pictured
    if pictured:
        assert stop["clockBestWall"] == sample_time


async def test_rejected_stale_clear_preserves_open_motion_preview(ordinary_camera):
    svc, cam, settings, send, frame = ordinary_camera
    await svc._dispatch_rpc("ChangeSmartMotionSettings", dict(settings, lingerEventStopMSec=0))
    cam.latest_frame = _make_jpeg("green")
    await frame(10_000, (True, 10_000))
    await frame(11_000, (False, 9_900))  # The tracker rejects a clear before the ON.
    await frame(13_000, (False, 13_000))
    assert [call.args[1]["edgeType"] for call in send.await_args_list] == ["start", "stop"]
    assert send.await_args_list[-1].args[1]["clockBestWall"] == 10_000


async def test_delayed_motion_pair_uses_an_already_sampled_frame(ordinary_camera):
    svc, cam, settings, send, frame = ordinary_camera
    svc.config.aiport.detect_fps = 4
    cam.motion_subscription = "subscribed"
    await svc._dispatch_rpc("ChangeSmartMotionSettings", dict(settings, lingerEventStopMSec=0))
    cam.latest_frame = _make_jpeg("green")
    for t in range(10_000, 12_000, 250):
        await frame(t)
    cam.latest_frame = _make_jpeg("black")
    await frame(12_000, (True, 10_100), (False, 11_300))
    stop = send.await_args_list[-1].args[1]
    assert stop["motionSnapshot"] and 10_100 <= stop["clockBestWall"] <= 11_300


async def test_motion_preview_respects_policy_and_subscription_boundary(ordinary_camera):
    svc, cam, settings, send, frame = ordinary_camera
    cam.motion_subscription = "subscribed"
    await frame(10_100)
    await svc._dispatch_rpc("ChangeSmartMotionSettings", dict(settings, lingerEventStartMSec=0, lingerEventStopMSec=0))
    cam.latest_frame = _make_jpeg("red")
    await frame(10_000)  # Buffered before the controller enabled basic motion.
    cam.latest_frame = b""
    await frame(11_000, (True, 10_200), (False, 10_400))
    assert not send.await_args_list[-1].args[1]["motionSnapshot"]
    cam.latest_frame = _make_jpeg("blue")
    await frame(14_000, (True, 13_100), (False, 13_600), (None, 13_800))
    assert not send.await_args_list[-1].args[1]["motionSnapshot"]
    await frame(14_400, (None, 14_050), (True, 14_100))
    await frame(15_500, (False, 15_400))
    assert send.await_args_list[-1].args[1]["clockBestWall"] == 14_400


def _make_reconnect_aiport_service(
    tmp_path: Path, ws_factory: Any, *, mac: str | None = None
) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    if mac is not None:
        svc.store.state["mac"] = mac
    svc.store.state["adopted"] = True
    svc.store.save()

    class _FakeSession:
        closed = False

        async def ws_connect(self, *args: Any, **kwargs: Any) -> Any:
            return ws_factory()

        async def close(self) -> None:
            self.closed = True

    svc._session = _FakeSession()  # type: ignore[assignment]
    return svc


class _ClosingAiPortWS:
    def __init__(self, close_code: int, on_iter: Any = None) -> None:
        self.close_code = close_code
        self.closed = False
        self.protocol = None
        self._on_iter = on_iter

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._on_iter is not None:
            self._on_iter()
        raise StopAsyncIteration

    async def send_str(self, data: str) -> None:
        pass

    async def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("close_code", "mac", "pinned", "expect_error_sub", "expect_hint"),
    [
        (1006, "BE9934112233", False, "AI Port WSS closed (close_code=1006)", True),
        (1006, "BE9934112233", True, "AI Port WSS closed (close_code=1006)", True),
        (1006, "942A6F112233", False, "AI Port WSS closed (close_code=1006)", False),
        (1008, "942A6F112233", False, "AI Port WSS closed (close_code=1008)", False),
        (1000, "942A6F112233", False, None, False),
    ],
)
async def test_aiport_run_loop_backs_off_on_immediate_server_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    close_code: int,
    mac: str,
    pinned: bool,
    expect_error_sub: str | None,
    expect_hint: bool,
):
    caplog.set_level(logging.WARNING, logger="keystone.aiport")
    connects = 0

    def next_ws() -> _ClosingAiPortWS:
        nonlocal connects
        connects += 1
        return _ClosingAiPortWS(close_code)

    svc = _make_reconnect_aiport_service(tmp_path, next_ws, mac=mac)
    if pinned:
        svc.config.aiport.mac = mac
    sleeps: list[float] = []

    async def fake_wait_for(coro: Any, *, timeout: float) -> Any:
        coro.close()
        sleeps.append(timeout)
        if len(sleeps) >= 6:
            svc._stopping = True
        raise TimeoutError

    monkeypatch.setattr("keystone.aiport.asyncio.wait_for", fake_wait_for)
    await svc._run_loop()

    assert connects == 6
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0]
    if expect_error_sub is None:
        assert svc.last_error is None
    else:
        assert svc.last_error is not None and expect_error_sub in svc.last_error
        assert ("Protect 7.4.118+" in svc.last_error) is expect_hint
        reset_cmd = f"keystone reset-adoption --state-dir {shlex.quote(str(svc.config.state_dir))} --target aiport --yes"
        assert (reset_cmd in svc.last_error) is expect_hint
        assert ("(see https://keystone.armstr.ng/docs/troubleshooting/#protect-7-4-118-mac)" in svc.last_error) is expect_hint
        if expect_hint:
            if pinned:
                assert f"(aiport.mac={mac}); update aiport.mac to a Ubiquiti OUI MAC" in svc.last_error
            else:
                assert f"(MAC={mac}); stop Keystone" in svc.last_error
    warnings = [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]
    assert len(warnings) == 6
    assert "retrying in 1s" in warnings[0]
    assert "retrying in 30s" in warnings[5]


async def test_aiport_run_loop_resets_backoff_after_stable_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    now = 100.0
    durations = [0.01, 0.01, 15.0, 0.01]

    def advance(duration: float) -> None:
        nonlocal now
        now += duration

    def next_ws() -> _ClosingAiPortWS:
        duration = durations.pop(0)
        return _ClosingAiPortWS(1006, on_iter=lambda: advance(duration))

    svc = _make_reconnect_aiport_service(tmp_path, next_ws)
    sleeps: list[float] = []

    async def fake_wait_for(coro: Any, *, timeout: float) -> Any:
        coro.close()
        sleeps.append(timeout)
        if not durations:
            svc._stopping = True
        raise TimeoutError

    monkeypatch.setattr("keystone.aiport.time.monotonic", lambda: now)
    monkeypatch.setattr("keystone.aiport.asyncio.wait_for", fake_wait_for)
    await svc._run_loop()

    assert sleeps == [1.0, 2.0, 1.0, 2.0]


def test_aiport_smart_detect_settings_warns_once_on_empty_types_with_populated_zones(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAM1")
    zone = {"1": {"coord": [0, 0, 1000, 0, 1000, 1000, 0, 1000], "objectTypes": ["person", "vehicle", "face"]}}
    empty_payload = {"deviceID": "CAM1", "enableSmartDetect": [], "zones": zone}

    def warnings() -> list[str]:
        return [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]

    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        # Transition to empty top-level types while zones carry types -> warns once, stays disabled
        svc._handle_smart_detect_settings(empty_payload)
        assert cam.enabled_types == set()
        assert cam.tracker is not None and cam.tracker.allowed_types == set()
        assert len(warnings()) == 1
        msg = warnings()[0]
        assert "CAM1" in msg
        assert "face, person, vehicle" in msg
        assert "Settings -> Intelligence -> Legal Permissions" in msg
        assert "Remote Access" in msg
        assert "pactsafe.io" in msg

        # Repeated identical RPCs and unrelated partial RPCs do not spam
        svc._handle_smart_detect_settings(empty_payload)
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "isLprCamera": 0})
        assert len(warnings()) == 1
        assert cam.enabled_types == set()

        # Non-empty types re-arm the warning for a future transition
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "enableSmartDetect": ["person"], "zones": zone})
        assert cam.enabled_types == {"person"}
        assert len(warnings()) == 1

        svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": [], "zones": zone})
        assert cam.enabled_types == set()
        assert cam.tracker.allowed_types == set()
        assert len(warnings()) == 2

        # Split updates: empty types arrive first, populated zones arrive in a later RPC
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "enableSmartDetect": ["person"], "zones": {}})
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "enableSmartDetect": []})
        assert len(warnings()) == 2
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "zones": zone})
        assert cam.enabled_types == set()
        assert len(warnings()) == 3
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "zones": zone})
        assert len(warnings()) == 3


def test_aiport_smart_detect_settings_silent_when_zones_have_no_object_types(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAM1")
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "enableSmartDetect": []})
        svc._handle_smart_detect_settings({"deviceID": "CAM1", "enableSmartDetect": [], "zones": {}})
        svc._handle_smart_detect_settings(
            {
                "deviceID": "CAM1",
                "enableSmartDetect": [],
                "zones": {"1": {"coord": [0, 0, 1000, 0, 1000, 1000, 0, 1000], "objectTypes": []}},
            }
        )
    assert cam.enabled_types == set()
    assert not [rec for rec in caplog.records if rec.levelname == "WARNING"]
