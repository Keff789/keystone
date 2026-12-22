"""Prometheus text exposition of Keystone's status, served at ``/metrics`` on the status UI.

Every value comes from the same status snapshot as ``/api/status``, so the two never disagree.
No client library is needed: the format is plain text (Prometheus exposition format 0.0.4).
Counters are process-lifetime totals and reset when Keystone restarts, which Prometheus's
``rate()`` and ``increase()`` already handle.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

Labels = Mapping[str, str]
Sample = tuple[Labels, Any]

_FEATURES = ("vision", "faces", "stt", "lpr", "enhance", "embeddings")
_QUEUES = ("live", "retroactive", "stt")
_RESULTS = (("completed", "Completed"), ("failed", "Failed"))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return None


def _seconds(ms: Any) -> float | None:
    number = _number(ms)
    return None if number is None else number / 1000.0


def _sub(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = mapping.get(key)
    return value if isinstance(value, Mapping) else {}


def _row(name: str, labels: Labels, value: float) -> str:
    text = str(int(value)) if value.is_integer() else repr(value)
    if not labels:
        return f"{name} {text}"
    label_text = ",".join(f'{k}="{_escape(str(v))}"' for k, v in labels.items())
    return f"{name}{{{label_text}}} {text}"


class _Exposition:
    def __init__(self) -> None:
        self._lines: list[str] = []

    def _emit(self, name: str, kind: str, help_text: str, rows: list[str]) -> None:
        if rows:
            self._lines += [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", *rows]

    def family(self, name: str, kind: str, help_text: str, samples: Iterable[Sample]) -> None:
        rows = []
        for labels, raw in samples:
            value = _number(raw)
            if value is not None:
                rows.append(_row(name, labels, value))
        self._emit(name, kind, help_text, rows)

    def gauge(self, name: str, help_text: str, value: Any) -> None:
        self.family(name, "gauge", help_text, [({}, value)])

    def counter(self, name: str, help_text: str, value: Any) -> None:
        self.family(name, "counter", help_text, [({}, value)])

    def summary(self, name: str, help_text: str, total: Any, count: Any) -> None:
        total, count = _number(total), _number(count)
        if total is not None and count is not None:
            rows = [_row(f"{name}_sum", {}, total), _row(f"{name}_count", {}, count)]
            self._emit(name, "summary", help_text, rows)

    def text(self) -> str:
        return "\n".join(self._lines) + "\n"


def render_metrics(status: Mapping[str, Any]) -> str:
    """Render a ``/api/status`` snapshot as Prometheus text."""
    out = _Exposition()

    out.family(
        "keystone_build_info",
        "gauge",
        "Keystone version; always 1.",
        [({"version": str(status.get("version") or "")}, 1)],
    )

    control = _sub(status, "control")
    out.gauge("keystone_adopted", "1 when Protect has adopted this AI Key.", control.get("adopted"))
    out.gauge(
        "keystone_controller_connected",
        "1 while the control channel to Protect is connected.",
        control.get("connected"),
    )
    out.counter(
        "keystone_controller_connections_total",
        "Control-channel connections made to Protect.",
        control.get("connections"),
    )
    out.family(
        "keystone_controller_commands_total",
        "counter",
        "Control commands received from Protect, by command.",
        [({"command": str(cmd)}, n) for cmd, n in sorted(_sub(control, "commands").items())],
    )

    discovery = _sub(status, "discovery")
    out.counter(
        "keystone_discovery_datagrams_received_total",
        "UDP 10001 discovery datagrams received.",
        discovery.get("datagramsReceived"),
    )
    out.counter(
        "keystone_discovery_replies_total",
        "UDP 10001 discovery replies attempted.",
        discovery.get("replyAttempts"),
    )
    out.counter(
        "keystone_discovery_socket_errors_total",
        "UDP 10001 discovery socket errors.",
        discovery.get("socketErrors"),
    )

    search = _sub(status, "search")
    out.gauge(
        "keystone_search_connected",
        "1 while Protect's Find Anything channel is connected.",
        search.get("connected"),
    )
    out.family(
        "keystone_search_queries_total",
        "counter",
        "Find Anything queries served, by kind.",
        [
            ({"kind": "text"}, search.get("queriesServed")),
            ({"kind": "image"}, search.get("imageQueriesServed")),
        ],
    )
    out.gauge(
        "keystone_search_semantic_index_ready",
        "1 when the semantic tag index is built.",
        _sub(search, "semanticIndex").get("ready"),
    )

    search_db = _sub(status, "searchDb")
    out.gauge(
        "keystone_search_db_monitored",
        "1 when the search database is monitored.",
        search_db.get("monitored"),
    )
    db_state = search_db.get("state")
    if isinstance(db_state, str):
        out.family(
            "keystone_search_db_state", "gauge", "Current search database state. The active state has value 1.",
            [({"state": db_state}, 1)],
        )
        if db_state not in {"waiting", "not_monitored"}:
            out.gauge(
                "keystone_search_db_healthy",
                "1 when Protect has connected and no search database issue has been detected.",
                db_state == "connected",
            )

    worker = _sub(status, "worker")
    out.family(
        "keystone_jobs_queued",
        "gauge",
        "Jobs waiting, by queue.",
        [({"queue": q}, worker.get(f"{q}Queued")) for q in _QUEUES],
    )
    out.family(
        "keystone_jobs_active",
        "gauge",
        "Jobs running, by queue.",
        [({"queue": q}, worker.get(f"{q}Active")) for q in _QUEUES],
    )
    # All jobs, then subsets of them; the subsets overlap the total, so they are separate families.
    for prefix, metric, help_text in (
        ("", "keystone_jobs_total", "Jobs finished, by result."),
        ("retroactive", "keystone_retroactive_jobs_total", "Retroactive backfill jobs finished, by result."),
        ("stt", "keystone_stt_jobs_total", "Speech-to-text jobs finished, by result."),
        ("enhance", "keystone_enhance_jobs_total", "Face enhancement jobs finished, by result."),
    ):
        out.family(
            metric,
            "counter",
            help_text,
            [
                ({"result": result}, worker.get(prefix + suffix if prefix else result))
                for result, suffix in _RESULTS
            ],
        )
    out.family(
        "keystone_retroactive_images_total",
        "counter",
        "Images handled by retroactive backfill, by result.",
        [
            ({"result": "indexed"}, worker.get("retroactiveImagesIndexed")),
            ({"result": "skipped"}, worker.get("retroactiveImagesSkipped")),
        ],
    )
    out.summary(
        "keystone_caption_duration_seconds",
        "Time spent producing event captions.",
        _seconds(worker.get("captionTotalMs")),
        worker.get("captionCount"),
    )
    out.gauge(
        "keystone_caption_last_duration_seconds",
        "Duration of the most recent event caption.",
        _seconds(worker.get("lastLatencyMs")),
    )
    for service, key, help_text in (
        ("captions", "captionsSkipped", "Event captions skipped by Keystone, by reason."),
        ("enhance", "enhanceSkipped", "Face enhancements skipped by Keystone, by reason."),
        ("stt", "sttSkipped", "Speech-to-text jobs skipped by Keystone, by reason."),
    ):
        out.family(
            f"keystone_{service}_skipped_total",
            "counter",
            help_text,
            [({"reason": reason}, count) for reason, count in sorted(_sub(worker, key).items())],
        )
    out.gauge(
        "keystone_caption_consecutive_failures",
        "Caption jobs failed in a row since the last success.",
        worker.get("captionConsecutiveFailed"),
    )
    out.gauge(
        "keystone_caption_last_success_timestamp_seconds",
        "Unix time of the last successful caption.",
        _seconds(worker.get("captionLastSuccessAt")),
    )
    out.gauge(
        "keystone_caption_last_error_timestamp_seconds",
        "Unix time of the last failed caption.",
        _seconds(worker.get("captionLastErrorAt")),
    )
    out.counter("keystone_stt_segments_total", "Speech segments transcribed.", worker.get("sttSegments"))
    out.counter("keystone_stt_empty_total", "Speech jobs that found no speech.", worker.get("sttEmpty"))
    out.family(
        "keystone_lpr_total",
        "counter",
        "AI Key licence plate work, by stage.",
        [({"stage": s}, worker.get(f"lpr{s.title()}")) for s in ("events", "plates", "uploads")],
    )

    faces = _sub(status, "faces")
    out.counter("keystone_faces_events_scanned_total", "Events scanned for faces.", faces.get("eventsScanned"))
    out.counter("keystone_faces_matched_total", "Faces matched to a known person.", faces.get("facesMatched"))
    out.gauge("keystone_faces_gallery_people", "People in the face gallery.", _sub(faces, "gallery").get("people"))

    for key, help_text in (
        ("enabled", "1 when a feature is enabled in config."),
        ("ready", "1 when a feature is loaded and ready."),
    ):
        out.family(
            f"keystone_feature_{key}",
            "gauge",
            help_text,
            [({"feature": name}, _sub(status, name).get(key)) for name in _FEATURES],
        )

    models = [
        (model, {"model": model, "provider": str(health.get("provider") or "")}, health)
        for model, health in sorted(_sub(status, "inference").items())
        if isinstance(health, Mapping)
    ]
    out.family(
        "keystone_inference_runs_total",
        "counter",
        "Local model inference runs, by model and execution provider.",
        [(labels, health.get("runs")) for _, labels, health in models],
    )
    out.family(
        "keystone_inference_failures_total",
        "counter",
        "Local model inference failures, by model and execution provider.",
        [(labels, health.get("failures")) for _, labels, health in models],
    )
    out.family(
        "keystone_inference_fell_back",
        "gauge",
        "1 when a model fell back from its requested execution provider.",
        [({"model": model}, health.get("fellBack")) for model, _, health in models],
    )

    return out.text()
