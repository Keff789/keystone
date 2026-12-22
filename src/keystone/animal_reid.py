"""Local Pet Recognition Base inference and optional Protect summary enrichment."""

import asyncio
import hashlib
import io
import json
import logging
import os
import threading
import time
import unicodedata
from collections import OrderedDict, deque
from collections.abc import Callable
from uuid import uuid4

import numpy as np
from PIL import Image

from .animal_store import AnimalStore, crop_bytes, unit_vector
from .config import Config
from .ort_runtime import create_onnx_session, session_provider_label

LOG = logging.getLogger(__name__)
MODEL_SHA256 = "8691f5f6d0cebbd1602d21def63a34f7a58f78e08b3d4914cb81adcc2efd83f8"
Region = tuple[float, float, float, float]
Detection = asyncio.Future[str | None]
_NO_VISION_WAIT_S = 0.35
_SUMMARY_LOOKUP_S = 0.05


def decide(candidate, score, margin, limits):
    """Apply the winner's limits once, for both live and retrospective decisions."""
    custom = limits.get(candidate, {})

    def effective(field):
        value = custom.get(field)
        return value if value is not None else limits[""][field]

    similarity = effective("single_min_similarity" if margin is None else "min_similarity")
    gap = None if margin is None else effective("min_margin")
    available = similarity is not None and (margin is None or gap is not None)
    accepted = (
        available and score >= similarity and (margin is None or (margin > 0 and margin >= gap))
    )
    return dict(
        identity=candidate if accepted else "unknown",
        bestCandidate=candidate,
        score=score,
        margin=margin,
        minSimilarity=similarity,
        minMargin=gap,
        recognitionAvailable=available,
    )


def identify(gallery: dict[str, np.ndarray], embedding: np.ndarray, limits: dict) -> dict:
    if not gallery:
        return dict(
            identity="unknown",
            bestCandidate=None,
            score=None,
            margin=None,
            minSimilarity=None,
            minMargin=None,
            recognitionAvailable=False,
        )
    query = unit_vector(embedding)
    scores = sorted(
        (float(np.sort(refs @ query)[-3:].mean()), name) for name, refs in gallery.items()
    )
    best, name = scores[-1]
    return decide(name, best, best - scores[-2][0] if len(scores) > 1 else None, limits)


def _crop(jpeg: bytes, region: Region) -> Image.Image:
    with Image.open(io.BytesIO(jpeg)) as image:
        w, h = image.size
        x, y, r, b = region
        if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
            raise ValueError("Invalid animal crop")
        box = int(x * w), int(y * h), round(r * w), round(b * h)
        return image.crop(box).convert("RGB")


def _preprocess(image: Image.Image) -> np.ndarray:
    rgb = image.resize((224, 224), Image.Resampling.BICUBIC)
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    pixels -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


class AnimalShadow:
    """One lazy session and one bounded, best-effort consumer per worker service."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.directory = config.state_dir / "animal-reid"
        self.store = AnimalStore(self.directory, config.animal_reid, MODEL_SHA256)
        self._inference_lock = threading.Lock()
        self.protect_allowed: Callable[[str | None], bool] = lambda camera: False
        self._seen: OrderedDict[tuple[str, str, int], tuple[int, Region, Detection]] = OrderedDict()
        self._pending: deque[tuple[dict, bytes, Region, Detection]] = deque()
        self._task: asyncio.Task | None = None
        self._session = None
        self._load_error: str | None = None

    def status(self) -> dict:
        return {
            "enabled": self.store.integration.enabled,
            "running": self._inference_lock.locked(),
            "loadError": self._load_error,
        }

    @property
    def cold(self) -> bool:
        # Native session construction can stall the event loop even from a thread.
        return self._session is None and self._load_error is None

    def submit(
        self, event: str, camera: str, tracker: int, ts: int, jpeg: bytes, region: Region
    ) -> Detection | None:
        key = event, camera, tracker
        if key in self._seen:
            old_ts, old_region, result = self._seen[key]
            return result if (old_ts, old_region) == (ts, region) else None
        if len(self._pending) >= 8:
            LOG.warning("Animal shadow queue full, skipping detection")
            return
        result = asyncio.get_running_loop().create_future()
        self._seen[key] = ts, region, result
        if len(self._seen) > 1024:
            self._seen.popitem(last=False)
        row = dict(eventId=event, cameraId=camera, trackerID=tracker, keyMomentMs=ts, box=region)
        self._pending.append((row, jpeg, region, result))
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drain())
        return result

    async def close(self) -> None:
        if self._task is not None:
            await self._task

    async def _drain(self) -> None:
        while self._pending:
            row, jpeg, region, result = self._pending.popleft()
            try:
                key = await asyncio.to_thread(self._process_once, row, jpeg, region)
            except Exception as exc:
                LOG.warning("Animal shadow output unavailable (%s)", type(exc).__name__)
                key = None
            result.set_result(key)

    def _process_once(self, row, jpeg, region):
        # A repeated request after a restart can already have a reviewed crop.
        previous = self.store.previous(row)
        if previous:
            return previous[0] if len(previous) == 1 else None
        self._process(row, jpeg, region)
        return row["detectionId"] if not row["error"] else None

    def _names(self, event, camera, keys, moment, tracker):
        rows, names, limits = self.store.summary_data(event, camera)
        selected = {}
        for key, row, review in rows:
            if keys is not None:
                if key not in keys:
                    continue
            elif row.get("keyMomentMs") != moment or (
                tracker is not None and row.get("trackerID") != tracker
            ):
                continue
            track = row.get("trackerID")
            if type(track) is not int or track in selected:
                return []
            selected[track] = (row, review)
        if keys is not None and len(selected) != len(keys):
            return []
        unique = {}
        for row, review in selected.values():
            if row.get("error") or review in ("unsure", "invalid", "foreign"):
                continue
            identity = review
            if identity is None:
                identity = row.get("identity")
                if not identity or identity == "unknown":
                    continue
                decision = decide(identity, row["score"], row["margin"], limits)
                if decision["identity"] != identity:
                    continue
            name = names.get(identity)
            if name and name.isprintable():
                unique.setdefault(unicodedata.normalize("NFC", name).casefold(), name)
        return list(unique.values())

    async def description(
        self, text: str, event: str, camera: str, deadline: float,
        detections: list[Detection] | None = None, *, moment: int = 0, tracker: int | None = None,
        without_vision: bool = False,
    ) -> str:
        """Enrich only the outgoing copy. Never cancel inference or post a late result."""
        settings = self.store.integration
        if not settings.publishing or not event or event == "?" or not camera:
            return text
        try:
            if not self.protect_allowed(camera):
                return text
            keys = None
            if detections is not None:
                # Without a caption the measured callback precedes even one warm crop.
                # Reserve a second for delivery. asyncio.wait leaves pending work intact.
                if without_vision and detections and deadline - time.monotonic() > 1 + _NO_VISION_WAIT_S:
                    await asyncio.wait(detections, timeout=_NO_VISION_WAIT_S)
                if not detections or not all(item.done() for item in detections):
                    return text
                keys = {item.result() for item in detections}
                if None in keys:
                    return text
            elif moment <= 0:
                return text
            # A busy review database must not hold up the normal callback.
            if deadline - time.monotonic() <= _SUMMARY_LOOKUP_S:
                return text
            async with asyncio.timeout(_SUMMARY_LOOKUP_S):
                names = await asyncio.to_thread(self._names, event, camera, keys, moment, tracker)
            if (
                not names or self.store.integration is not settings
                or not self.protect_allowed(camera) or time.monotonic() >= deadline
            ):
                return text
            language = self.config.vision.localized_description_language.casefold().replace("_", "-")
            if language.split("-")[0] in ("nl", "dutch", "nederlands"):
                label = "Herkend huisdier" if len(names) == 1 else "Herkende huisdieren"
            else:
                label = "Recognized pet" if len(names) == 1 else "Recognized pets"
            space = " " if text and not text[-1].isspace() else ""
            suffix = ", ".join(names)
            punctuation = "" if suffix.endswith((".", "!", "?")) else "."
            return f"{text}{space}{label}: {suffix}{punctuation}"
        except Exception as exc:
            LOG.warning("Animal summary unavailable (%s)", type(exc).__name__)
            return text

    def _load(self) -> None:
        cfg = self.config
        model = self.directory / "model.onnx"
        with model.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError("Wrong Pet Recognition Base checksum")
        self._session, _ = create_onnx_session(
            str(model),
            acceleration=cfg.acceleration,
            threads=cfg.embeddings.threads,
            openvino_require_finite=True,
            label="pet-reid",
        )

    def _embed(self, image: Image.Image, row: dict) -> np.ndarray:
        tensor = _preprocess(image)
        with self._inference_lock:
            if self._load_error:
                raise RuntimeError(self._load_error)
            if self._session is None:
                try:
                    self._load()
                except Exception as exc:
                    self._load_error = f"load: {type(exc).__name__}"
                    raise
            start = time.perf_counter()
            try:
                (output,) = self._session.run(["embedding"], {"input": tensor})
            finally:
                row["inferenceMs"] = round((time.perf_counter() - start) * 1000, 3)
                row["provider"] = session_provider_label(self._session)
        (embedding,) = output
        if abs(float(np.linalg.norm(embedding)) - 1) > 0.02:
            raise ValueError("Invalid Pet embedding norm")
        unit_vector(embedding)
        return embedding

    def preview(self, data: dict) -> dict:
        gallery, revision, legacy_matches, active, proposed, rows = self.store.preview_data(data)
        results = []
        skipped = legacy = 0
        for key, row, review in rows:
            candidate = row.get("bestCandidate") or row["identity"]
            score, margin = row.get("score"), row.get("margin")
            old = "galleryRevision" not in row
            if (
                candidate == "unknown"
                or (old and not legacy_matches)
                or candidate not in gallery
                or score is None
                or row.get("galleryRevision", revision) != revision
                or (margin is None and (old or row.get("candidateCount") != 1))
                or (margin is not None and len(gallery) < 2)
            ):
                skipped += 1
                continue
            current = decide(candidate, score, margin, active)
            simulated = decide(candidate, score, margin, proposed)
            if not simulated["recognitionAvailable"]:
                skipped += 1
                continue
            legacy += int(old)
            results.append(
                dict(
                    id=key,
                    eventId=row["eventId"],
                    review=review,
                    original=row["identity"],
                    current=current["identity"] if current["recognitionAvailable"] else None,
                    simulated=simulated["identity"],
                )
            )
        return dict(rows=results, skipped=skipped, legacy=legacy)

    def upload(self, key: str, raw: bytes) -> None:
        try:
            image = Image.open(io.BytesIO(raw), formats=("JPEG", "PNG"))
        except Image.DecompressionBombError as exc:
            # Pillow rejects absurd headers before the pixel check below; surface it as a 400.
            raise ValueError("Image too large") from exc
        with image:
            if image.width * image.height > 4_000_000:
                raise ValueError("Image too large")
            rgb = image.convert("RGB")
        photo = crop_bytes(rgb)
        self.store.upload(key, self._embed(rgb, {}), photo)

    def _process(self, row: dict, jpeg: bytes, region: Region) -> None:
        row.update(
            detectionId=uuid4().hex,
            identity=None,
            score=None,
            margin=None,
            inferenceMs=None,
            provider=None,
            error=None,
        )
        self.directory.mkdir(mode=0o700, exist_ok=True)
        stage = "crop"
        try:
            image = _crop(jpeg, region)
            stage = "inference"
            embedding = self._embed(image, row)
            stage = "match"
            gallery, revision, limits = self.store.recognition()
            row.update(
                identify(gallery, embedding, limits),
                galleryRevision=revision,
                candidateCount=len(gallery),
            )
        except Exception as exc:
            row["error"] = self._load_error or f"{stage}: {type(exc).__name__}"
        else:
            try:
                self.store.record(row, image, embedding)
            except Exception as exc:
                LOG.warning("Animal review storage unavailable (%s)", type(exc).__name__)
        path = self.directory / "results.jsonl"
        if path.exists() and path.stat().st_size >= 8 * 1024 * 1024:
            path.replace(path.with_suffix(".jsonl.1"))
        with open(
            path, "a", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)
        ) as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
