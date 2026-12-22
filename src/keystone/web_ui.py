"""Operational status dashboard and JSON API for monitoring Keystone.

The dashboard itself is a React + shadcn/ui single-page app (source in ``web/``)
compiled to one self-contained HTML file, ``keystone/ui/index.html``. This module
serves that file with the current status embedded as a JSON seed, so the page
paints instantly and then refreshes itself from the JSON endpoints below.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractAsyncContextManager
from functools import lru_cache
from html.parser import HTMLParser
from importlib import resources
from ipaddress import ip_address
from typing import Any

import aiohttp
from aiohttp import web
from aiohttp.typedefs import Handler
from keystone_perception.media_ops import origin_allowed, register_routes
from keystone_perception.pipeline import PerceptionService
from keystone_perception.server import MEDIA_TIMEOUT_S

from .animal_reid import AnimalShadow
from .auth import normalize_ip
from .brand import APP_NAME
from .event_clips import EventClips
from .frame_cache import EventFrameCache
from .history import HistoryStore
from .history_query import HistoryQuery, query_history
from .metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from .metrics import render_metrics
from .peer_networks import parse_peer_network

_SAFE_THUMB_RE = re.compile(r"^data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+$")
_MAX_RENDER_THUMB_CHARS = 20_000
_MAX_SEED_ITEMS = 60

_SEED_PLACEHOLDER = "<!--keystone:initial-data-->"


_SCRIPT_TYPE_KEYWORDS = frozenset({"", "module", "importmap", "speculationrules"})
_JS_MIME_TYPES = frozenset(
    {
        "application/ecmascript",
        "application/javascript",
        "application/x-ecmascript",
        "application/x-javascript",
        "text/ecmascript",
        "text/javascript",
        "text/javascript1.0",
        "text/javascript1.1",
        "text/javascript1.2",
        "text/javascript1.3",
        "text/javascript1.4",
        "text/javascript1.5",
        "text/jscript",
        "text/livescript",
        "text/x-ecmascript",
        "text/x-javascript",
    }
)


class _InlineScriptExtractor(HTMLParser):
    """Extract executable inline ``<script>`` bodies using an HTML parser (not regex)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.bodies: list[str] = []
        self._chunks: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        # HTML5 first-attribute-wins semantics when an attribute name is repeated.
        attr_map: dict[str, str] = {}
        for k, v in attrs:
            attr_map.setdefault(k.lower(), (v or "").strip().lower())
        if "src" in attr_map:
            return
        raw_type = attr_map.get("type", "")
        media_type = raw_type.split(";", 1)[0].strip()
        if raw_type not in _SCRIPT_TYPE_KEYWORDS and media_type not in _JS_MIME_TYPES:
            return
        self._chunks = []

    def handle_data(self, data: str) -> None:
        if self._chunks is not None:
            self._chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._chunks is not None and tag.lower() == "script":
            body = "".join(self._chunks)
            if body:
                self.bodies.append(body)
            self._chunks = None


def _extract_inline_scripts(document: str) -> list[str]:
    parser = _InlineScriptExtractor()
    parser.feed(document)
    parser.close()
    return parser.bodies


def _safe_thumb_uri(raw: Any) -> str | None:
    if not isinstance(raw, str) or len(raw) > _MAX_RENDER_THUMB_CHARS:
        return None
    if _SAFE_THUMB_RE.match(raw):
        return raw
    return None


def _safe_json_for_script(data: Any) -> str:
    """JSON that cannot terminate the surrounding <script> element or open a comment."""
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def _clean_items(items: Any) -> list[dict[str, Any]]:
    """Bound the seed size and drop any thumbnail that isn't a small raster data URI."""
    cleaned: list[dict[str, Any]] = []
    if not isinstance(items, list):
        return cleaned
    for raw in items[:_MAX_SEED_ITEMS]:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        if "thumbnail" in item:
            safe = _safe_thumb_uri(item.get("thumbnail"))
            if safe:
                item["thumbnail"] = safe
            else:
                item.pop("thumbnail", None)
        cleaned.append(item)
    return cleaned


_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
</head>
<body style="font:14px/1.5 system-ui,sans-serif;max-width:40rem;margin:4rem auto;padding:0 1rem">
<h1 style="font-size:20px">{title}</h1>
<p>The dashboard bundle (<code>keystone/ui/index.html</code>) is missing from this install.
Build it with <code>cd web &amp;&amp; npm ci &amp;&amp; npm run build</code>.</p>
<p>The JSON API still works: <a href="api/status">/api/status</a>, <a href="api/events">/api/events</a>,
<a href="api/activity">/api/activity</a>.</p>
{seed}
</body>
</html>
"""


@lru_cache(maxsize=1)
def _load_template() -> str | None:
    try:
        return resources.files("keystone").joinpath("ui", "index.html").read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return None


@lru_cache(maxsize=1)
def _content_security_policy() -> str:
    """CSP that allows exactly the bundle's inline scripts (by hash) and nothing remote."""
    template = _load_template() or ""
    hashes = [
        f"'sha256-{base64.b64encode(hashlib.sha256(body.encode('utf-8')).digest()).decode('ascii')}'"
        for body in _extract_inline_scripts(template)
    ]
    script_src = " ".join(hashes) if hashes else "'none'"
    return (
        "default-src 'none'; "
        f"script-src {script_src}; "
        "style-src 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src data:; "
        "connect-src 'self'; "
        # Home Assistant Ingress frames the page from the same origin.
        "base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
    )


def _render_dashboard(
    status: dict[str, Any],
    events: list[dict[str, Any]],
    activity: list[dict[str, Any]] | None = None,
    *,
    generated_at_ms: int | None = None,
    demo: dict[str, Any] | None = None,
) -> str:
    """Return the dashboard HTML with the current state embedded as a JSON seed.

    The same document works when served (it then polls ``/api/*`` every few
    seconds) and when saved to disk, where it renders as a static snapshot.
    ``demo`` (``{"link": url | None, "queue": [events]}``) marks sample data:
    the page then never polls, animates its counters, and releases the queued
    events one at a time.
    """
    status = status if isinstance(status, dict) else {}
    payload = {
        "generatedAt": int(generated_at_ms if generated_at_ms is not None else time.time() * 1000),
        "status": status,
        "events": _clean_items(events),
        "activity": _clean_items(activity if activity is not None else []),
    }
    if demo is not None:
        link = demo.get("link")
        payload["demo"] = {
            "link": link if isinstance(link, str) and link.startswith(("https://", "http://", "/")) else None,
            "queue": _clean_items(demo.get("queue") or []),
        }
    seed = (
        '<script id="keystone-initial-data" type="application/json">'
        f"{_safe_json_for_script(payload)}</script>"
    )

    template = _load_template()
    if template is None:
        title = html.escape(str(status.get("app") or APP_NAME))
        return _FALLBACK_HTML.format(title=title, seed=seed)
    if _SEED_PLACEHOLDER in template:
        return template.replace(_SEED_PLACEHOLDER, seed, 1)
    return template.replace("</body>", f"{seed}</body>", 1)


def _animal_routes(app: web.Application, shadow: AnimalShadow) -> None:
    store = shadow.store
    headers = {"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"}

    async def animals(request: web.Request) -> web.Response:
        try:
            if request.method == "POST":
                # A non-simple request prevents cross-site form submission, including
                # requests from another port on the same host. No CORS exceptions.
                # TLS may end at a proxy. Never infer the public origin from forwarded headers.
                web_config = shadow.config.web
                if request.headers.get("X-Keystone-Review") != "1" or not origin_allowed(
                    request, web_config.external_origin, *web_config.external_origins
                ):
                    raise web.HTTPForbidden()
                if "animal" in request.match_info:
                    await asyncio.to_thread(shadow.upload, request.match_info["animal"], await request.read())
                else:
                    data = await request.json()
                    if not isinstance(data, dict):
                        raise web.HTTPBadRequest()
                    if data.get("action") == "preview":
                        result = await asyncio.to_thread(shadow.preview, data)
                        return web.json_response(result, headers=headers)
                    if data.get("action") == "integration":
                        await asyncio.to_thread(store.configure, data)
                    else:
                        await asyncio.to_thread(store.change, data)
            snapshot = await asyncio.to_thread(store.snapshot)
            snapshot["protectReady"] = shadow.protect_allowed(None)
            return web.json_response(snapshot, headers=headers)
        except (ValueError, KeyError, TypeError, sqlite3.IntegrityError, sqlite3.ProgrammingError):
            return web.json_response({"error": "Check the values or refresh if the event has changed."}, status=400)
        except (OSError, sqlite3.Error, RuntimeError):
            return web.json_response({"error": "Animal storage or model unavailable."}, status=503)

    async def photo(request: web.Request) -> web.Response:
        info = request.match_info
        image = await asyncio.to_thread(store.photo, info["kind"], info["key"])
        if not image:
            raise web.HTTPNotFound()
        return web.Response(body=image, content_type="image/png", headers=headers)

    async def retention(_app):
        async def cleanup():
            while True:
                try:
                    await asyncio.to_thread(store.prune)
                except Exception as exc:
                    logging.getLogger(__name__).warning("Animal retention unavailable (%s)", type(exc).__name__)
                await asyncio.sleep(3600)

        task = asyncio.create_task(cleanup())
        yield
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    app.cleanup_ctx.append(retention)
    app.router.add_get("/api/animals", animals)
    app.router.add_post("/api/animals", animals)
    app.router.add_post("/api/animals/{animal}/photo", animals)
    app.router.add_get("/api/animals/{kind:refs|detections}/{key}", photo)


def create_status_app(
    status_provider: Callable[[], dict[str, Any]],
    events_provider: Callable[[], list[dict[str, Any]]] | None = None,
    activity_provider: Callable[[], list[dict[str, Any]]] | None = None,
    *,
    history: HistoryStore | None = None,
    frame_cache: EventFrameCache | None = None,
    event_clips: EventClips | None = None,
    animal_shadow: AnimalShadow | None = None,
    allowed_clients: Iterable[str] = (),
    perception: PerceptionService | None = None,
    external_origin: str = "",
    external_origins: Iterable[str] = (),
    vision_slot: Callable[[], AbstractAsyncContextManager[None]] | None = None,
    ffmpeg: str = "ffmpeg",
) -> web.Application:
    networks = [parse_peer_network(entry) for entry in allowed_clients]

    @web.middleware
    async def only_allowed_clients(request: web.Request, handler: Handler) -> web.StreamResponse:
        remote = normalize_ip(request.remote)
        allowed = remote is not None and any(ip_address(remote) in network for network in networks)
        # Liveness probes, such as the Linux installer's, may come from outside the list.
        if not allowed and request.path != "/healthz":
            raise web.HTTPForbidden(text="This client is not allowed to open the dashboard")
        return await handler(request)

    app = web.Application(middlewares=[only_allowed_clients] if networks else [])

    register_routes(
        app, perception, authorize=event_clips.authorize if event_clips else None,
        external_origin=external_origin, external_origins=tuple(external_origins),
        vision_slot=vision_slot, ffmpeg=ffmpeg,
    )
    if perception is not None:
        async def media_session(_app):
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=MEDIA_TIMEOUT_S)) as session:
                perception.session = session
                yield
                await perception.close()

        app.cleanup_ctx.append(media_session)

    if history is None and events_provider is None:
        raise ValueError("A history store or events provider is required")

    def _uses_live_history() -> bool:
        if history is None or history.pending_writes:
            return True
        dropped = history.dropped_activity_times
        if not dropped:
            return False
        # Rejected records stay visible for as long as their live buffers retain them.
        return any(
            item.get("timestamp") in dropped
            for provider in (events_provider, activity_provider) if provider
            for item in provider()
        )

    async def _get_recent(
        archived: Callable[[], list[dict[str, Any]]] | None,
        live: Callable[[], list[dict[str, Any]]] | None,
    ) -> list[dict[str, Any]]:
        if archived and not _uses_live_history():
            try:
                return await asyncio.to_thread(archived)
            except (sqlite3.Error, OSError):
                pass
        if live:
            return live()
        raise web.HTTPServiceUnavailable(text="Activity history is unavailable")

    async def _get_events() -> list[dict[str, Any]]:
        return await _get_recent(history.latest_events if history else None, events_provider)

    async def _get_activity() -> list[dict[str, Any]]:
        return await _get_recent(
            history.latest_activity if history else None, activity_provider or events_provider
        )

    async def index(_request: web.Request) -> web.Response:
        events = await _get_events()
        activity = await _get_activity() if history is not None or activity_provider else None
        resp = web.Response(
            text=_render_dashboard(status_provider(), events, activity),
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": _content_security_policy(),
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            },
        )
        resp.enable_compression()
        return resp

    async def api_status(_request: web.Request) -> web.Response:
        return web.json_response(status_provider())

    async def api_events(_request: web.Request) -> web.Response:
        return web.json_response({"events": await _get_events()})

    def event_frames_response(event_id: str) -> web.Response:
        frames = frame_cache.get(event_id) if frame_cache is not None else ()
        headers = {"Cache-Control": "no-store"}
        if not frames:
            return web.json_response({"error": "Event frames not found"}, status=404, headers=headers)
        first_ms = frames[0][0]
        return web.json_response(
            {
                "eventId": event_id,
                "frames": [
                    {
                        "timestampMs": ts,
                        "offsetMs": ts - first_ms,
                        "contentType": "image/jpeg",
                        "dataUrl": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"),
                    }
                    for ts, data in frames
                ],
            },
            headers=headers,
        )

    async def api_event_frames(request: web.Request) -> web.Response:
        return await asyncio.to_thread(event_frames_response, request.match_info["event_id"])

    async def api_activity(_request: web.Request) -> web.Response:
        return web.json_response({"activity": await _get_activity()})

    async def api_history(request: web.Request) -> web.Response:
        assert history is not None
        try:
            query = HistoryQuery.parse(request.query)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if history.pending_writes:
            await asyncio.to_thread(history.retry_pending)
        if _uses_live_history():
            raise web.HTTPServiceUnavailable(text="Activity history is incomplete; showing live activity")
        try:
            result = await asyncio.to_thread(query_history, history, query)
        except (sqlite3.Error, OSError) as exc:
            raise web.HTTPServiceUnavailable(text="Activity history is unavailable") from exc
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def healthz(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def metrics(_request: web.Request) -> web.Response:
        return web.Response(
            text=render_metrics(status_provider()),
            headers={"Content-Type": METRICS_CONTENT_TYPE, "Cache-Control": "no-store"},
        )

    if animal_shadow is not None:
        _animal_routes(app, animal_shadow)
    app.router.add_get("/", index)
    app.router.add_get("/api/status", api_status)
    app.router.add_get("/api/events", api_events)
    app.router.add_get("/api/events/{event_id:[^/]*}/frames", api_event_frames)
    if event_clips is not None:
        app.router.add_get("/api/events/{event_id}/clip.mp4", event_clips.serve, allow_head=False)
    app.router.add_get("/api/activity", api_activity)
    if history is not None:
        app.router.add_get("/api/history", api_history)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/metrics", metrics)
    return app
