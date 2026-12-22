"""Tests for Keystone's status Web UI, /api/activity ring buffer, and demo renderer.

The dashboard is a React app compiled into ``keystone/ui/index.html``; how it derives and
renders status lives in ``web/src/lib/derive.test.ts``. These tests cover what Python owns:
serving that bundle, the embedded JSON seed (escaping + thumbnail sanitization), headers,
and the JSON API.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import re
import time
from collections import deque
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone import web_ui
from keystone.app import KeystoneRuntime
from keystone.config import CameraContextConfig, Config, load_config
from keystone.face import FaceDetection, FaceRecognizer
from keystone.web_ui import _render_dashboard, create_status_app
from keystone.worker import (
    ACTIVITY_MAX_ITEMS,
    ACTIVITY_MAX_THUMB_BYTES,
    ACTIVITY_MAX_THUMB_ITEMS,
    WorkerService,
    append_activity,
    encode_activity_thumbnail,
)


def _make_jpeg_bytes(width: int = 320, height: int = 240, *, noisy: bool = False) -> bytes:
    if noisy:
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
    else:
        img = Image.new("RGB", (width, height), (28, 62, 108))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SEED_RE = re.compile(
    r'<script id="keystone-initial-data" type="application/json">(.*?)</script>', re.DOTALL
)


def _load_demo_script() -> Any:
    script_path = _REPO_ROOT / "scripts" / "render_demo_dashboard.py"
    spec = importlib.util.spec_from_file_location("render_demo_dashboard", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed(doc: str) -> tuple[str, dict[str, Any]]:
    match = _SEED_RE.search(doc)
    assert match is not None, "dashboard is missing its JSON seed"
    return match.group(1), json.loads(match.group(1))


# ---------------------------------------------------------------------------
# Bundle + seed rendering
# ---------------------------------------------------------------------------


def test_dashboard_bundle_is_packaged() -> None:
    template = web_ui._load_template()
    assert template is not None, "run `cd web && npm ci && npm run build`"
    assert template.startswith("<!doctype html>")
    assert "<!--keystone:initial-data-->" in template
    assert '<div id="root">' in template
    # Fully self-contained: no external scripts, styles or fonts.
    assert not re.search(r"<script[^>]*\ssrc=", template)
    assert not re.search(r"<link[^>]*rel=\"stylesheet\"", template)
    assert "fonts.googleapis" not in template and "cdn." not in template
    # The bundled app polls the JSON API and honours reduced motion.
    for path in ("api/status", "api/events", "api/activity"):
        assert path in template
    assert "prefers-reduced-motion" in template


def test_render_minimal_dashboard_2_arg_and_3_arg() -> None:
    for doc in (_render_dashboard({}, []), _render_dashboard({}, [], None)):
        assert doc.startswith("<!doctype html>")
        assert 'http-equiv="refresh"' not in doc
        assert "<!--keystone:initial-data-->" not in doc
        _, seed = _seed(doc)
        assert seed["status"] == {}
        assert seed["events"] == [] and seed["activity"] == []
        assert isinstance(seed["generatedAt"], int) and seed["generatedAt"] > 0


def test_render_full_dashboard_seed_round_trips_demo_payload() -> None:
    demo_mod = _load_demo_script()
    status, events, activity = demo_mod.build_demo_data()

    doc = _render_dashboard(status, events, activity, generated_at_ms=demo_mod.DEMO_BASE_TS)
    _, seed = _seed(doc)

    assert seed["generatedAt"] == demo_mod.DEMO_BASE_TS
    assert seed["status"] == status
    assert seed["events"] == events
    assert seed["activity"] == activity  # synthetic JPEG thumbnails survive sanitization
    assert any(item.get("thumbnail", "").startswith("data:image/jpeg;base64,") for item in seed["activity"])


def test_seed_is_bounded() -> None:
    many = [{"eventId": f"e{i}", "timestamp": i} for i in range(200)]
    _, seed = _seed(_render_dashboard({}, many, many))
    assert len(seed["events"]) == 60
    assert len(seed["activity"]) == 60


def test_web_fixture_matches_demo_data() -> None:
    """web/src/test/fixtures/demo.json must stay in sync with the demo renderer."""
    demo_mod = _load_demo_script()
    fixture = json.loads((_REPO_ROOT / "web" / "src" / "test" / "fixtures" / "demo.json").read_text())
    assert fixture == demo_mod.demo_fixture(), (
        "regenerate with: python scripts/render_demo_dashboard.py -o /dev/null "
        "--json web/src/test/fixtures/demo.json"
    )


def test_demo_seed_is_sanitized_and_marks_sample_data() -> None:
    demo_mod = _load_demo_script()
    status, events, activity = demo_mod.build_demo_data()
    queue = demo_mod.build_demo_queue()
    assert queue and all(item.get("eventId") for item in queue)

    _, seed = _seed(
        _render_dashboard(
            status,
            events,
            activity,
            demo={"link": "https://keystone.armstr.ng", "queue": [*queue, {"thumbnail": "javascript:x"}]},
        )
    )
    assert seed["demo"]["link"] == "https://keystone.armstr.ng"
    assert seed["demo"]["queue"][: len(queue)] == queue
    assert seed["demo"]["queue"][-1] == {}  # unsafe thumbnail stripped

    _, seed = _seed(_render_dashboard({}, [], demo={"link": "javascript:alert(1)"}))
    assert seed["demo"] == {"link": None, "queue": []}

    _, seed = _seed(_render_dashboard({}, []))
    assert "demo" not in seed


def test_missing_bundle_falls_back_to_api_links(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_ui, "_load_template", lambda: None)
    doc = _render_dashboard({"app": "<b>Keystone</b>"}, [{"description": "hi"}])
    assert "npm run build" in doc
    assert 'href="api/status"' in doc
    assert "<b>Keystone</b>" not in doc and "&lt;b&gt;Keystone&lt;/b&gt;" in doc
    _, seed = _seed(doc)
    assert seed["events"] == [{"description": "hi"}]


def test_content_security_policy_hashes_every_inline_script() -> None:
    template = web_ui._load_template()
    assert template is not None
    csp = web_ui._content_security_policy()
    assert "'unsafe-inline'" not in csp.split("script-src", 1)[1].split(";", 1)[0]
    assert "connect-src 'self'" in csp and "frame-ancestors 'self'" in csp
    inline = web_ui._extract_inline_scripts(template)
    assert len(inline) >= 2  # theme bootstrap + app bundle
    for body in inline:
        digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
        assert f"'sha256-{digest}'" in csp


def test_extract_inline_scripts_handles_html_edge_cases() -> None:
    doc = (
        "<!-- <script>commentedOut()</script> -->"
        '<script src="external.js">ignoredExternal()</script>'
        '<script type="application/json">{"seed":true}</script>'
        '<script type="application/ld+json; charset=utf-8">{"@type":"Thing"}</script>'
        '<script type="text/plain">notExecutable()</script>'
        '<script data-src="x" data-expr="a>b">const s = "a &amp; b &#39;c&#39;";</script>'
        '<script type="module">export const n = 1;</script>'
        '<script type="text/javascript" type="application/json">firstAttrWins();</script>'
        "<script></script>"
    )
    assert web_ui._extract_inline_scripts(doc) == [
        'const s = "a &amp; b &#39;c&#39;";',
        "export const n = 1;",
        "firstAttrWins();",
    ]


# ---------------------------------------------------------------------------
# XSS escaping & thumbnail sanitization
# ---------------------------------------------------------------------------


def test_xss_escaping_in_embedded_json() -> None:
    payload = '</script><script>alert("xss")</script>'
    img_onerror = '<img src=x onerror="alert(1)">'

    status = {
        "control": {
            "adopted": True,
            "connected": True,
            "consoleName": f"NVR {payload}",
            "protectVersion": img_onerror,
        },
        "cameras": {"cam-xss": f"Porch {img_onerror}"},
        "aiport": {
            "enabled": True,
            "connected": True,
            "mac": "02DD33EE44FF",
            "pairedCameras": [
                {
                    "deviceId": "cam-xss",
                    "width": 1920,
                    "height": 1080,
                    "fps": 15,
                    "channels": {"video1": {"connected": True, "bytesSent": 1024, "streamName": payload}},
                }
            ],
        },
    }
    events = [
        {
            "timestamp": 1_781_533_320_000,
            "cameraId": "cam-xss",
            "cameraName": f"Porch {img_onerror}",
            "eventId": "evt-xss-1",
            "description": f"Person spotted {payload}",
            "transcript": f"Hello {img_onerror} \u2028 <!-- comment",
            "tags": [payload, "<b>bold</b>"],
            "identities": [{"name": img_onerror, "source": "face"}],
            "plates": {"plates": [{"plate": payload, "confidence": 0.99}]},
            "thumbnail": "javascript:alert(1)",
            "elapsedMs": 1200,
        },
        {
            "timestamp": 1_781_533_310_000,
            "cameraId": "cam-svg",
            "eventId": "evt-xss-2",
            "description": "SVG thumbnail attempt",
            "thumbnail": "data:image/svg+xml;base64,PHN2Zy8+",
        },
    ]

    doc = _render_dashboard(status, events)

    # Nothing user-controlled can break out of the JSON <script> element.
    assert '<script>alert("xss")</script>' not in doc
    assert '<img src=x onerror="alert(1)">' not in doc
    assert "javascript:alert(1)" not in doc

    raw_json_block, parsed = _seed(doc)
    assert "data:image/svg+xml" not in raw_json_block
    assert "</script>" not in raw_json_block and "<" not in raw_json_block
    assert parsed["events"][0]["description"] == f"Person spotted {payload}"
    assert parsed["status"]["control"]["consoleName"] == f"NVR {payload}"
    assert "thumbnail" not in parsed["events"][0]
    assert "thumbnail" not in parsed["events"][1]


# ---------------------------------------------------------------------------
# HTTP endpoints via aiohttp TestClient
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_app_endpoints_backwards_compatible_and_activity() -> None:
    status_data = {"app": "Keystone", "version": "0.1.0", "control": {"adopted": True, "connected": True}}
    events_data = [
        {
            "timestamp": 1_781_533_320_000,
            "cameraId": "cam1",
            "cameraName": "Front Door",
            "eventId": "e1",
            "description": "Delivery person at door",
            "tags": ["person", "delivery"],
            "elapsedMs": 2100,
        }
    ]
    activity_data = [
        {
            "timestamp": 1_781_533_321_000,
            "kind": "enhance",
            "cameraId": "cam1",
            "cameraName": "Front Door",
            "eventId": "enh1",
            "description": "Enhanced face crop via gfpgan",
            "elapsedMs": 820,
        },
        {**events_data[0], "kind": "caption"},
    ]

    # 1. Backwards-compatible 2-arg create_status_app
    app_2arg = create_status_app(lambda: status_data, lambda: events_data)
    async with TestClient(TestServer(app_2arg)) as client:
        r_idx = await client.get("/", headers={"Accept-Encoding": "gzip"})
        assert r_idx.status == 200
        assert r_idx.headers["Content-Type"].startswith("text/html")
        assert r_idx.headers["Cache-Control"] == "no-store"
        assert r_idx.headers["X-Content-Type-Options"] == "nosniff"
        assert r_idx.headers["Content-Security-Policy"] == web_ui._content_security_policy()
        assert r_idx.headers.get("Content-Encoding") == "gzip"
        _, seed = _seed(await r_idx.text())
        assert seed["status"] == status_data
        assert seed["events"][0]["description"] == "Delivery person at door"

        r_st = await client.get("/api/status")
        assert r_st.status == 200
        assert await r_st.json() == status_data

        r_ev = await client.get("/api/events")
        assert r_ev.status == 200
        assert await r_ev.json() == {"events": events_data}

        r_act = await client.get("/api/activity")
        assert r_act.status == 200
        assert await r_act.json() == {"activity": events_data}

        r_hz = await client.get("/healthz")
        assert r_hz.status == 200
        assert await r_hz.json() == {"ok": True}

    # 2. Full 3-arg create_status_app with dedicated activity ring buffer
    app_3arg = create_status_app(lambda: status_data, lambda: events_data, lambda: activity_data)
    async with TestClient(TestServer(app_3arg)) as client:
        r_act = await client.get("/api/activity")
        assert r_act.status == 200
        assert await r_act.json() == {"activity": activity_data}

        r_idx = await client.get("/")
        _, seed = _seed(await r_idx.text())
        assert [a["description"] for a in seed["activity"]] == [
            "Enhanced face crop via gfpgan",
            "Delivery person at door",
        ]
        assert seed["events"] == events_data


# ---------------------------------------------------------------------------
# Bounded diagnostic ring buffer & thumbnail cap
# ---------------------------------------------------------------------------


def test_encode_activity_thumbnail_enforces_size_cap() -> None:
    # Even a noisy high-resolution image is compressed strictly under 12 KB
    noisy_jpg = _make_jpeg_bytes(640, 480, noisy=True)
    uri = encode_activity_thumbnail(noisy_jpg)
    assert uri is not None
    assert uri.startswith("data:image/jpeg;base64,")
    assert len(uri.encode("ascii")) <= ACTIVITY_MAX_THUMB_BYTES
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert len(raw) <= ACTIVITY_MAX_THUMB_BYTES
    img = Image.open(BytesIO(raw))
    assert max(img.size) <= 96

    # Invalid / corrupt bytes return None safely
    assert encode_activity_thumbnail(b"not-a-jpeg") is None
    assert encode_activity_thumbnail(b"") is None


def test_activity_ring_buffer_bounds_items_and_thumbnails() -> None:
    ring: deque[dict[str, Any]] = deque(maxlen=ACTIVITY_MAX_ITEMS)
    sample_jpg = _make_jpeg_bytes(200, 200)

    for i in range(85):
        append_activity(
            ring,
            {"kind": "face", "cameraId": f"cam-{i}", "description": f"Event {i}", "timestamp": 1000 + i},
            thumb_jpeg=sample_jpg,
        )

    assert len(ring) == ACTIVITY_MAX_ITEMS == 60
    # Newest first
    assert ring[0]["cameraId"] == "cam-84"
    assert ring[-1]["cameraId"] == "cam-25"

    # At most 20 most recent items retain thumbnails; older items have thumbnail stripped
    thumbs = [item["thumbnail"] for item in ring if "thumbnail" in item]
    assert len(thumbs) == ACTIVITY_MAX_THUMB_ITEMS == 20
    assert all("thumbnail" in ring[i] for i in range(20))
    assert all("thumbnail" not in ring[i] for i in range(20, 60))

    total_thumb_bytes = sum(len(t.encode("ascii")) for t in thumbs)
    assert total_thumb_bytes <= ACTIVITY_MAX_THUMB_ITEMS * ACTIVITY_MAX_THUMB_BYTES

    # Malicious or oversized pre-supplied thumbnails are stripped
    append_activity(ring, {"kind": "face", "thumbnail": "javascript:alert(1)"})
    assert "thumbnail" not in ring[0]


async def test_worker_record_activity_populates_camera_name_and_runtime_merges(tmp_path: Path) -> None:
    cfg = Config(
        state_dir=tmp_path,
        cameras={
            "cam-01": CameraContextConfig(name="Front Porch"),
            "02:11:22:33:44:02": CameraContextConfig(name="Driveway East"),
        },
    ).resolve_defaults()

    # Construct a minimal WorkerService with dummy collaborators to exercise record_activity
    runtime = KeystoneRuntime(cfg, embedder=SimpleNamespace(active_provider="CPUExecutionProvider"))  # type: ignore[arg-type]
    base = int(time.time() * 1000) - 5000
    worker = WorkerService(
        cfg,
        store=SimpleNamespace(mac="02AA11BB22CC", state={}),  # type: ignore[arg-type]
        vision=SimpleNamespace(enabled=False),  # type: ignore[arg-type]
        embedder=SimpleNamespace(),  # type: ignore[arg-type]
        vocab=SimpleNamespace(),  # type: ignore[arg-type]
        notifier=SimpleNamespace(),  # type: ignore[arg-type]
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="",
        history=runtime.history,
    )
    await worker.record_activity({"kind": "caption", "cameraId": "cam-01", "timestamp": base + 2000})
    await worker.record_activity({"kind": "lpr", "cameraId": "021122334402", "timestamp": base + 3000})

    assert worker.recent_activity[0]["cameraName"] == "Driveway East"
    assert worker.recent_activity[1]["cameraName"] == "Front Porch"
    assert "avgLatencyMs" in worker.status()
    assert "lastLatencyMs" in worker.status()

    # The runtime reads both sources from their shared archive.
    runtime.worker = worker
    runtime.aiport = SimpleNamespace(  # type: ignore[assignment]
        status=lambda: {"enabled": True, "connected": True, "pairedCameras": []},
    )
    runtime.history.record({
        "kind": "audio", "cameraId": "021122334402", "cameraName": "Driveway East",
        "timestamp": base + 2500,
    })
    st = runtime.get_status()
    assert st["cameras"]["cam-01"] == "Front Porch"
    assert st["vision"]["maxFrames"] == cfg.vision.max_frames

    merged = runtime.get_activity()
    assert [m["timestamp"] - base for m in merged] == [3000, 2500, 2000]
    runtime.history.close()


def test_face_recognizer_status_tracks_rejection_reasons(tmp_path: Path) -> None:
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    cfg.faces.enabled = True
    rec = FaceRecognizer(cfg.faces)
    assert rec.status()["rejectedReasons"] == {}

    # Stub analyzer to emit rejected detections
    det_blurry = FaceDetection(
        bbox=(0.0, 0.0, 80.0, 80.0),
        score=0.9,
        landmarks=np.zeros((5, 2), dtype=np.float32),
        image_size=(200, 200),
        quality_ok=False,
        reject_reason="blurry,small",
    )
    rec.analyzer.detect = lambda *_a, **_kw: [det_blurry]  # type: ignore[method-assign]
    rec.analyzer.embed_detections = lambda *_a, **_kw: None  # type: ignore[method-assign]
    rec.gallery.maybe_refresh = lambda: None  # type: ignore[method-assign]

    res = rec.analyze_frames_sync([(1000, _make_jpeg_bytes(200, 200), [])])
    assert res.rejected_reasons == {"blurry": 1, "small": 1}
    assert rec.status()["rejectedReasons"] == {"blurry": 1, "small": 1}


# ---------------------------------------------------------------------------
# Sanitized Demo Dashboard Renderer
# ---------------------------------------------------------------------------


def test_demo_dashboard_renderer_sanitized_and_cli_output(tmp_path: Path) -> None:
    demo_mod = _load_demo_script()
    status, events, activity = demo_mod.build_demo_data()

    out_file = tmp_path / "demo.html"
    json_file = tmp_path / "demo.json"
    rc = demo_mod.main(["--output", str(out_file), "--json", str(json_file)])
    assert rc == 0
    assert out_file.is_file() and json_file.is_file()
    assert json.loads(json_file.read_text()) == demo_mod.demo_fixture()

    rendered = out_file.read_text(encoding="utf-8")
    assert rendered == _render_dashboard(
        status, events, activity, generated_at_ms=demo_mod.DEMO_BASE_TS
    )

    demo_file = tmp_path / "demo-live.html"
    assert demo_mod.main(["--output", str(demo_file), "--demo", "--demo-link", "https://keystone.armstr.ng"]) == 0
    _, demo_seed = _seed(demo_file.read_text(encoding="utf-8"))
    assert demo_seed["demo"]["link"] == "https://keystone.armstr.ng"
    assert [e["eventId"] for e in demo_seed["demo"]["queue"]] == [
        e["eventId"] for e in demo_mod.build_demo_queue()
    ]

    # Verify RFC 5737 / synthetic sanitization (no real LAN RFC 1918 IPs) in the data.
    raw_seed, _ = _seed(rendered)
    assert "192.0.2.10" in raw_seed
    assert "192.0.2.1" in raw_seed
    assert "02AA11BB22CC" in raw_seed
    assert "02DD33EE44FF" in raw_seed
    assert "192.168." not in raw_seed
    assert "10.0." not in raw_seed
    assert len(status["aiport"]["pairedCameras"]) == 7
    assert status["control"]["protectVersion"] == "7.4.112"
    assert status["acceleration"]["device"] == "GPU"


@pytest.mark.parametrize(("allowed_clients", "status"), [([], 200), (["127.0.0.0/8"], 200), (["192.0.2.2"], 403)])
async def test_status_app_serves_only_allowed_clients(allowed_clients, status) -> None:
    app = create_status_app(lambda: {}, list, allowed_clients=allowed_clients)
    async with TestClient(TestServer(app, host="127.0.0.1")) as client:
        for path in ("/", "/api/status", "/metrics"):
            assert (await client.get(path)).status == status
        assert (await client.get("/healthz")).status == 200


def test_dashboard_external_origin(tmp_path, monkeypatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("web:\n  external_origin: https://dashboard.example:8443\n")
    assert load_config(path, use_env=False).web.external_origin == "https://dashboard.example:8443"
    for origin in ("null", "https://*.example", "http://dashboard.example", "https://dashboard.example/path"):
        monkeypatch.setenv("KEYSTONE_WEB_EXTERNAL_ORIGIN", origin)
        with pytest.raises(ValueError, match=r"web\.external_origin"):
            load_config(path)


def test_dashboard_external_origins(tmp_path, monkeypatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "web:\n  external_origin: https://dashboard.example\n"
        "  external_origins: [http://192.0.2.10:8088, https://ha.example:8443]\n"
    )
    web = load_config(path, use_env=False).web
    assert web.external_origin == "https://dashboard.example"
    assert web.external_origins == ["http://192.0.2.10:8088", "https://ha.example:8443"]
    monkeypatch.setenv("KEYSTONE_WEB_EXTERNAL_ORIGINS", " http://192.0.2.11:8088, https://ha.example ,")
    assert load_config(path).web.external_origins == ["http://192.0.2.11:8088", "https://ha.example"]
    path.write_text("web:\n  external_origins: https://dashboard.example\n")
    monkeypatch.delenv("KEYSTONE_WEB_EXTERNAL_ORIGINS")
    with pytest.raises(ValueError, match=r"web\.external_origins must be a list"):
        load_config(path)
    path.write_text("web:\n  external_origins: [https://a.example, https://a.example]\n")
    assert load_config(path).web.external_origins == ["https://a.example"]
    for origin in (
        "null",
        "https://*.example",
        "ftp://dashboard.example",
        "https://dashboard.example/path",
        "https://dashboard.example/",
        "https://user@dashboard.example",
        "dashboard.example",
        "https://dashboard.example:443",
        "http://192.522:8088",
        "https://192.0.02.10",
        "http://0xc000020a",
        "http://192.0.2.10.",
    ):
        monkeypatch.setenv("KEYSTONE_WEB_EXTERNAL_ORIGINS", f"https://ok.example,{origin}")
        with pytest.raises(ValueError, match=r"web\.external_origins"):
            load_config(path)


def test_dashboard_ipv4_validation_is_limited_to_the_new_list(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "web:\n  external_origin: https://192.522\n"
        "  external_origins: ['http://192.0.2.10:8088', 'https://[2001:db8::1]', 'https://ha2.example']\n"
    )
    web = load_config(path, use_env=False).web
    assert web.external_origin == "https://192.522"
    assert web.external_origins == ["http://192.0.2.10:8088", "https://[2001:db8::1]", "https://ha2.example"]


def test_dashboard_external_origins_default_is_empty(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("web:\n  enabled: true\n")
    assert load_config(path, use_env=False).web.external_origins == []


def test_dashboard_allowed_clients_env(tmp_path, monkeypatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("web:\n  allowed_clients: [192.0.2.9]\n")
    monkeypatch.setenv("KEYSTONE_WEB_ALLOWED_CLIENTS", " 172.30.32.2, ")
    assert load_config(path).web.allowed_clients == ["172.30.32.2/32"]

    monkeypatch.setenv("KEYSTONE_WEB_ALLOWED_CLIENTS", "hassio")
    with pytest.raises(ValueError, match=r"web\.allowed_clients: invalid entry"):
        load_config(path)
