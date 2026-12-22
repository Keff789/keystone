"""Tests for the Prometheus exposition at /metrics."""

from __future__ import annotations

import re

from aiohttp.test_utils import TestClient, TestServer

from keystone.metrics import CONTENT_TYPE, render_metrics
from keystone.web_ui import create_status_app

_SAMPLE_RE = re.compile(r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{([a-zA-Z_][a-zA-Z0-9_]*="([^"\\]|\\.)*",?)*\})? -?[0-9.e+]+$')

STATUS = {
    "version": "9.9.9",
    "discovery": {"datagramsReceived": 12, "replyAttempts": 12, "socketErrors": 0},
    "control": {"adopted": True, "connected": True, "connections": 2, "commands": {"recognizeKeyFrames": 5}},
    "search": {"connected": True, "queriesServed": 3, "imageQueriesServed": 1, "semanticIndex": {"ready": True}},
    "worker": {
        "liveQueued": 1,
        "liveActive": 0,
        "completed": 40,
        "failed": 2,
        "captionConsecutiveFailed": 0,
        "captionLastSuccessAt": 1_700_000_000_500,
        "captionLastErrorAt": None,
        "captionCount": 4,
        "captionTotalMs": 10_000,
        "lastLatencyMs": 2_500,
        "sttCompleted": 6,
        "lprPlates": 1,
    },
    "vision": {"ready": True},
    "faces": {"enabled": True, "ready": False, "eventsScanned": 9, "gallery": {"people": 2}},
    "stt": {"enabled": False},
    "inference": {
        "clip:vision": {"provider": "CPUExecutionProvider", "runs": 50, "failures": 1, "fellBack": False}
    },
}


def _samples(text: str) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        assert _SAMPLE_RE.match(line), line
        key, value = line.rsplit(" ", 1)
        out[key] = float(value)
    return out


def test_render_metrics_maps_status_to_prometheus_samples() -> None:
    samples = _samples(render_metrics(STATUS))

    assert samples['keystone_build_info{version="9.9.9"}'] == 1
    assert samples["keystone_adopted"] == 1
    assert samples["keystone_controller_connected"] == 1
    assert samples['keystone_controller_commands_total{command="recognizeKeyFrames"}'] == 5
    assert samples['keystone_search_queries_total{kind="image"}'] == 1
    assert samples['keystone_jobs_total{result="failed"}'] == 2
    assert samples['keystone_stt_jobs_total{result="completed"}'] == 6
    assert samples['keystone_jobs_queued{queue="live"}'] == 1
    assert samples["keystone_caption_duration_seconds_sum"] == 10
    assert samples["keystone_caption_duration_seconds_count"] == 4
    assert samples["keystone_caption_last_duration_seconds"] == 2.5
    assert samples["keystone_caption_last_success_timestamp_seconds"] == 1_700_000_000.5
    assert samples['keystone_feature_ready{feature="faces"}'] == 0
    assert samples['keystone_feature_enabled{feature="stt"}'] == 0
    assert samples["keystone_faces_gallery_people"] == 2
    key = 'keystone_inference_runs_total{model="clip:vision",provider="CPUExecutionProvider"}'
    assert samples[key] == 50


def test_render_metrics_exposes_zero_and_nonzero_caption_skips() -> None:
    for camera, object_type in ((0, 3), (2, 0)):
        text = render_metrics({"worker": {"captionsSkipped": {"camera": camera, "object_type": object_type}}})
        assert "# HELP keystone_captions_skipped_total " in text
        assert "# TYPE keystone_captions_skipped_total counter" in text
        samples = _samples(text)
        assert samples['keystone_captions_skipped_total{reason="camera"}'] == camera
        assert samples['keystone_captions_skipped_total{reason="object_type"}'] == object_type


def test_render_metrics_exposes_zero_and_nonzero_enhance_and_stt_skips() -> None:
    for enhance, stt in ((0, 3), (2, 0)):
        text = render_metrics({"worker": {"enhanceSkipped": {"camera": enhance}, "sttSkipped": {"camera": stt}}})
        samples = _samples(text)
        for service, count in (("enhance", enhance), ("stt", stt)):
            name = f"keystone_{service}_skipped_total"
            assert f"# TYPE {name} counter" in text
            assert samples[f'{name}{{reason="camera"}}'] == count


def test_render_metrics_skips_missing_values_and_declares_each_family_once() -> None:
    text = render_metrics(STATUS)
    samples = _samples(text)

    assert "keystone_caption_last_error_timestamp_seconds" not in samples
    assert not any(name.startswith("keystone_stt_segments_total") for name in samples)
    types = [line.split()[2] for line in text.splitlines() if line.startswith("# TYPE")]
    assert len(types) == len(set(types))
    assert "# TYPE keystone_caption_duration_seconds summary" in text


def test_render_metrics_escapes_label_values() -> None:
    text = render_metrics({"version": 'a"b\\c\nd'})
    assert 'keystone_build_info{version="a\\"b\\\\c\\nd"} 1' in text


def test_render_metrics_handles_an_empty_status() -> None:
    assert _samples(render_metrics({})) == {'keystone_build_info{version=""}': 1}


async def test_status_app_serves_metrics() -> None:
    app = create_status_app(lambda: STATUS, lambda: [])
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/metrics")
        assert resp.status == 200
        assert resp.headers["Content-Type"] == CONTENT_TYPE
        assert "keystone_adopted 1" in await resp.text()

