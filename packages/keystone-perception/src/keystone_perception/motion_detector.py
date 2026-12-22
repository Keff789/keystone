"""Frame-differencing moving-subject detector: pure Pillow/NumPy, no ML model.

For chronological stills that arrive without detector boxes (clip frames, cloud snapshots),
it finds what moved against a still background, which also catches small animals that
general object detectors miss. Boxes are labelled ``motion`` and linked into tracks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

from .config import DetectorConfig
from .reflection import EXPOSURE_GRID_SHAPE, exposure_gain
from .types import BoundingBox

MOTION_LABEL = "motion"
# Greatest normalized center distance between one frame's box and the next on the same track.
_MAX_TRACK_STEP = 0.25
# A vehicle alone in its frame can cross most of the view between sparse frames, or be missed in
# one of them. It continues the only vehicle track when it keeps that track's vertical band, scale
# and direction, moves at least _MIN_TRAVEL, and (with timestamps) follows within _MAX_WIDE_GAP_MS.
_WIDE_STEP_LABELS = frozenset({"vehicle"})
_MIN_TRAVEL = 0.1
_MAX_WIDE_SCALE = 2.0
# Perspective can change height quickly on an angled road. Only relax scale on close adjacent samples.
_MAX_ADJACENT_SCALE = 2.6
_MAX_ADJACENT_GAP_MS = 2_000
_MAX_WIDE_GAP_MS = 10_000


def _luma_grid(image: bytes, grid: tuple[int, int]) -> np.ndarray:
    rows, cols = grid
    with Image.open(BytesIO(image)) as frame:
        frame.draft("L", (cols * 2, rows * 2))
        gray = frame.convert("L").resize((cols, rows), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32)


def _clean(mask: np.ndarray) -> np.ndarray:
    """Remove single-cell noise, then close small gaps inside a subject."""
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    img = img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    return np.asarray(img) > 0


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Return (x1, y1, x2, y2, cells) for each 4-connected region of ``mask``."""
    seen = np.zeros_like(mask, dtype=bool)
    rows, cols = mask.shape
    found: list[tuple[int, int, int, int, int]] = []
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack = [(int(y0), int(x0))]
        x1 = x2 = int(x0)
        y1 = y2 = int(y0)
        cells = 0
        while stack:
            y, x = stack.pop()
            cells += 1
            x1, x2, y1, y2 = min(x1, x), max(x2, x), min(y1, y), max(y2, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < rows and 0 <= nx < cols and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        found.append((x1, y1, x2 + 1, y2 + 1, cells))
    return found


def _center_y(box: BoundingBox) -> float:
    return (box.y1 + box.y2) / 2


def _wide_step(box: BoundingBox, last: BoundingBox, gap_ms: float | None, start_x: float, *, adjacent: bool) -> bool:
    """Whether a sole vehicle continues the sole vehicle track whose latest box is ``last``."""
    close = adjacent and gap_ms is not None and 0 < gap_ms <= _MAX_ADJACENT_GAP_MS
    scale_limit = _MAX_ADJACENT_SCALE if close else _MAX_WIDE_SCALE
    dx = box.center_x - last.center_x
    h, last_h = box.y2 - box.y1, last.y2 - last.y1
    return (
        abs(dx) >= _MIN_TRAVEL
        and abs(_center_y(box) - _center_y(last)) <= min(_MAX_TRACK_STEP, max(h, last_h))
        and min(h, last_h) > 0
        and max(h, last_h) / min(h, last_h) <= scale_limit
        # A track that already moved one way does not jump back across the view.
        and (last.center_x - start_x) * (1 if dx > 0 else -1) > -_MIN_TRAVEL
        and (gap_ms is None or gap_ms <= _MAX_WIDE_GAP_MS)
    )


def link_tracks(
    per_frame: Sequence[Sequence[BoundingBox]], timestamps_ms: Sequence[float] | None = None
) -> list[list[BoundingBox]]:
    """Give each box the track of the nearest same-label box in the previous frame, or a new track.

    A vehicle alone in its frame may also continue the only vehicle track of the previous one or
    two frames across a wide step (see ``_WIDE_STEP_LABELS``). ``timestamps_ms``, one per frame,
    bounds the time such a step may span. Boxes in one frame never share a track.
    """
    linked: list[list[BoundingBox]] = []
    start_x: dict[int | None, float] = {}
    next_id = 1
    for i, boxes in enumerate(per_frame):
        current: list[BoundingBox] = []
        free = list(linked[-1]) if linked else []
        for box in sorted(boxes, key=lambda b: -(b.x2 - b.x1) * (b.y2 - b.y1)):
            cy = _center_y(box)
            nearest = min(
                (p for p in free if p.label == box.label),
                key=lambda p: (p.center_x - box.center_x) ** 2 + (_center_y(p) - cy) ** 2,
                default=None,
            )
            track = None
            if nearest is not None and (
                abs(nearest.center_x - box.center_x) <= _MAX_TRACK_STEP
                and abs(_center_y(nearest) - cy) <= _MAX_TRACK_STEP
            ):
                free.remove(nearest)
                track = nearest.track_id
            elif box.label in _WIDE_STEP_LABELS and sum(b.label == box.label for b in boxes) == 1:
                # The latest of the previous two frames that saw this label, if it saw one such box.
                for j in range(i - 1, max(i - 3, -1), -1):
                    if seen := [b for b in linked[j] if b.label == box.label]:
                        gap = None if timestamps_ms is None else timestamps_ms[i] - timestamps_ms[j]
                        if len(seen) == 1 and _wide_step(
                            box, seen[0], gap, start_x[seen[0].track_id], adjacent=j == i - 1
                        ):
                            track = seen[0].track_id
                        break
            if track is None:
                track, next_id = next_id, next_id + 1
                start_x[track] = box.center_x
            current.append(replace(box, track_id=track))
        linked.append(current)
    return linked


def track_displacement(per_frame: Sequence[Sequence[BoundingBox]], track_id: int) -> tuple[float, float] | None:
    """Normalized (dx, dy) of a track's center from its first to its last box."""
    centers = [
        (b.center_x, (b.y1 + b.y2) / 2) for boxes in per_frame for b in boxes if b.track_id == track_id
    ]
    if len(centers) < 2:
        return None
    return (centers[-1][0] - centers[0][0], centers[-1][1] - centers[0][1])


class MotionDiffDetector:
    """:class:`~keystone_perception.adapters.ObjectDetector` that boxes what moved.

    The background is ``reference`` (an idle frame) when given, else the per-pixel median of
    three or more frames. A single frame without a reference yields no boxes. Exposure changes
    are compensated with the same global gain fit the reflection check uses.
    """

    relink_tracks = True

    def __init__(
        self,
        config: DetectorConfig | None = None,
        *,
        reference: bytes | None = None,
        grid: tuple[int, int] = EXPOSURE_GRID_SHAPE,
    ) -> None:
        self.config = config or DetectorConfig(kind="motion_diff")
        self.reference = reference
        self.grid = grid

    async def detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        return await asyncio.to_thread(self.detect_sync, frames)

    def detect_sync(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        lumas = [_luma_grid(frame, self.grid) for frame in frames]
        if self.reference is not None:
            background = _luma_grid(self.reference, self.grid)
        elif len(lumas) >= 3:
            background = np.median(np.stack(lumas), axis=0)
        else:
            return [[] for _ in frames]
        per_frame = [
            foreground_boxes(foreground_delta(luma, background), self.config) for luma in lumas
        ]
        return link_tracks(per_frame)


def foreground_delta(luma: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Per-pixel luma change of ``luma`` against ``background``, exposure-compensated."""
    predicted = exposure_gain(background, luma) * background
    return np.abs(luma - predicted - float(np.median(luma - predicted)))


def foreground_boxes(delta: np.ndarray, config: DetectorConfig) -> list[BoundingBox]:
    """Unlinked ``motion`` boxes for each connected region of ``delta`` above the threshold."""
    rows, cols = delta.shape
    min_cells = max(2, round(config.min_area * rows * cols))
    threshold = float(config.diff_threshold)
    boxes = []
    for x1, y1, x2, y2, cells in _components(_clean(delta > threshold)):
        if cells < min_cells:
            continue
        confidence = min(1.0, float(delta[y1:y2, x1:x2].mean()) / (2 * threshold))
        if confidence < config.min_confidence:
            continue
        boxes.append(BoundingBox(MOTION_LABEL, x1 / cols, y1 / rows, x2 / cols, y2 / rows, confidence))
    return boxes
