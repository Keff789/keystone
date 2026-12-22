"""Class-agnostic multi-crop selection for a video clip from frame-indexed motion tracks.

The clip is sampled once through an ffmpeg ``fps`` filter. Every candidate keeps the index of the
sampled frame it came from, and its JPEG is decoded again through the same filter chain, so a box
is always cropped from the frame it was found in. Moving regions come from the shared
:mod:`.motion_detector` engine against the clip's median background and are linked into tracks;
the crop budget goes to distinct tracks before any track gets a second view.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import DetectorConfig
from .geometry import iou_xyxy
from .motion_detector import foreground_boxes, foreground_delta, link_tracks

MOTION_GRID_WIDTH = 320
MOTION_GRID_HEIGHT = 180
MOTION_MAX_FRAMES = 48
MOTION_MAX_FPS = 2.0
MAX_CLIP_SEC = 600
# A sample whose foreground covers more than this fraction is a global change (exposure, shake).
MOTION_MAX_AREA = 0.60
MIN_MULTI_CROP_EDGE = 260
MOTION_CONFIG = DetectorConfig(kind="motion_diff")
DECODE_TIMEOUT_SEC = 30


@dataclass(frozen=True)
class MotionCandidate:
    frame_index: int
    timestamp_sec: float
    box: dict[str, float]
    strength: float
    track_id: int


def sample_fps(duration: float | None) -> float:
    """Sampling rate that spreads at most ``MOTION_MAX_FRAMES`` samples across the whole clip.

    With an unknown duration the clip is decoded at the full rate and thinned afterwards.
    """
    if duration is None or duration <= 0:
        return MOTION_MAX_FPS
    return min(MOTION_MAX_FPS, MOTION_MAX_FRAMES / duration)


def _input_args(path: Path) -> list[str]:
    return ["-f", "mov", "-protocol_whitelist", "file", "-i", str(path)]


def _fps_filter(fps: float) -> str:
    # Both decodes must use the identical filter so frame indices agree.
    return f"fps={fps:.6f}"


def motion_grid_command(ffmpeg: str, path: Path, fps: float) -> list[str]:
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *_input_args(path),
        "-vf",
        f"{_fps_filter(fps)},scale={MOTION_GRID_WIDTH}:{MOTION_GRID_HEIGHT}",
        "-frames:v",
        str(math.ceil(MAX_CLIP_SEC * fps) + 1),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]


def sampled_frames_command(
    ffmpeg: str, path: Path, fps: float, indices: Sequence[int], max_width: int
) -> list[str]:
    selected = "+".join(f"eq(n\\,{index})" for index in indices)
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *_input_args(path),
        "-vf",
        f"{_fps_filter(fps)},select={selected},scale='min({max_width},iw)':-2",
        "-fps_mode",
        "passthrough",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "pipe:1",
    ]


def split_jpegs(data: bytes) -> list[bytes]:
    """Split concatenated ffmpeg MJPEG output into its JPEG images."""
    if not data:
        return []
    parts = data.split(b"\xff\xd9\xff\xd8")
    return [
        (b"" if i == 0 else b"\xff\xd8") + part + (b"" if i == len(parts) - 1 else b"\xff\xd9")
        for i, part in enumerate(parts)
    ]


def decode_gray_grid(raw: bytes) -> np.ndarray:
    frame_bytes = MOTION_GRID_WIDTH * MOTION_GRID_HEIGHT
    count = len(raw) // frame_bytes
    return (
        np.frombuffer(raw[: count * frame_bytes], dtype=np.uint8)
        .reshape(count, MOTION_GRID_HEIGHT, MOTION_GRID_WIDTH)
        .astype(np.float32)
    )


def thin_indices(count: int, limit: int = MOTION_MAX_FRAMES) -> list[int]:
    """At most ``limit`` sample indices spread evenly over ``count`` samples."""
    if count <= limit:
        return list(range(count))
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def _pixel_bounds(box, rows: int, cols: int) -> tuple[int, int, int, int]:
    x1 = max(0, math.floor(box["x"] * cols))
    y1 = max(0, math.floor(box["y"] * rows))
    x2 = min(cols, math.ceil((box["x"] + box["w"]) * cols))
    y2 = min(rows, math.ceil((box["y"] + box["h"]) * rows))
    return x1, y1, x2, y2


def find_motion_candidates(
    frames: np.ndarray,
    timestamps: Sequence[float],
    *,
    max_crops: int = 3,
    indices: Sequence[int] | None = None,
    exclude: Sequence[dict[str, float]] = (),
) -> list[MotionCandidate]:
    """Pick up to ``max_crops`` views of what moved: one per track first, strongest track first.

    ``frames`` are luma grids in clip order, ``timestamps`` their times in seconds and
    ``indices`` the sample indices to report (default: positions in ``frames``). Regions in
    ``exclude`` (normalized ``x``/``y``/``w``/``h``) are ignored. Returns candidates in time order.
    """
    count = len(frames)
    if count < 3 or max_crops < 1:
        return []
    indices = list(range(count)) if indices is None else list(indices)
    rows, cols = frames.shape[1], frames.shape[2]
    threshold = float(MOTION_CONFIG.diff_threshold)
    background = np.median(frames, axis=0)
    deltas = np.stack([foreground_delta(frame, background) for frame in frames])
    for region in exclude:
        x1, y1, x2, y2 = _pixel_bounds(region, rows, cols)
        deltas[:, y1:y2, x1:x2] = 0.0
    # Pixels that differ from the background in many samples (foliage, water, flicker) carry
    # less evidence of a subject. This only weighs ranking; no region is removed.
    weight = threshold / (threshold + np.percentile(deltas, 75, axis=0))

    per_frame = [
        [] if float(np.mean(delta > threshold)) > MOTION_MAX_AREA else foreground_boxes(delta, MOTION_CONFIG)
        for delta in deltas
    ]
    views: dict[int, list[MotionCandidate]] = {}
    for i, boxes in enumerate(link_tracks(per_frame, [t * 1000 for t in timestamps])):
        for found in boxes:
            box = {
                "x": round(found.x1, 6),
                "y": round(found.y1, 6),
                "w": round(found.x2 - found.x1, 6),
                "h": round(found.y2 - found.y1, 6),
            }
            x1, y1, x2, y2 = _pixel_bounds(box, rows, cols)
            region = deltas[i, y1:y2, x1:x2] * weight[y1:y2, x1:x2]
            # Matched-filter signal-to-noise ratio of a uniform blob.
            strength = float(region.mean()) / threshold * math.sqrt(region.size)
            views.setdefault(found.track_id, []).append(
                MotionCandidate(indices[i], timestamps[i], box, round(strength, 4), found.track_id)
            )

    tracks = sorted(views.values(), key=lambda v: -max(c.strength for c in v))
    picked = [max(track, key=lambda c: c.strength) for track in tracks[:max_crops]]
    # Further views of each track, strongest track first, as far in time from its picked views.
    while len(picked) < max_crops:
        before = len(picked)
        for track in tracks:
            chosen = [c.timestamp_sec for c in picked if c.track_id == track[0].track_id]
            remaining = [c for c in track if c.timestamp_sec not in chosen]
            if not remaining:
                continue
            picked.append(
                max(
                    remaining,
                    key=lambda c: (min(abs(c.timestamp_sec - t) for t in chosen), c.strength),
                )
            )
            if len(picked) == max_crops:
                break
        if len(picked) == before:
            break
    picked.sort(key=lambda c: (c.timestamp_sec, -c.strength))
    return picked


def match_detector_box(
    detections: list[dict[str, float | str]],
    motion_box: dict[str, float],
    kind: str | None = None,
) -> dict[str, float] | None:
    """Return the closest overlapping detector box to ``motion_box``, or None."""
    mx1 = motion_box["x"]
    my1 = motion_box["y"]
    mx2 = mx1 + motion_box["w"]
    my2 = my1 + motion_box["h"]
    mcx = (mx1 + mx2) / 2
    mcy = (my1 + my2) / 2
    motion_area = max(1e-6, motion_box["w"] * motion_box["h"])
    pad_x = max(0.05, motion_box["w"] * 0.5)
    pad_y = max(0.05, motion_box["h"] * 0.5)
    matches = []
    for det in detections:
        if kind is not None and det["kind"] != kind:
            continue
        x1, y1, x2, y2 = (float(det[k]) for k in ("x1", "y1", "x2", "y2"))
        det_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if det_area <= 0:
            continue
        overlap = iou_xyxy((x1, y1, x2, y2), (mx1, my1, mx2, my2))
        dcx, dcy = (x1 + x2) / 2, (y1 + y2) / 2
        area_ratio = det_area / motion_area
        center_match = (
            (mx1 - pad_x <= dcx <= mx2 + pad_x and my1 - pad_y <= dcy <= my2 + pad_y)
            or (x1 <= mcx <= x2 and y1 <= mcy <= y2)
        )
        if overlap >= 0.15 or (center_match and 0.25 <= area_ratio <= 6.0):
            dist = (dcx - mcx) ** 2 + (dcy - mcy) ** 2
            matches.append((overlap, -dist, float(det["confidence"]), x1, y1, x2, y2))
    if not matches:
        return None
    _, _, _, x1, y1, x2, y2 = max(matches)
    w, h = round(x2 - x1, 6), round(y2 - y1, 6)
    if w <= 0 or h <= 0:
        return None
    return {"x": round(x1, 6), "y": round(y1, 6), "w": w, "h": h}


async def scan_motion_candidates(
    run_process,
    ffmpeg: str,
    path: Path,
    duration: float | None,
    *,
    max_crops: int = 3,
    exclude: Sequence[dict[str, float]] = (),
) -> tuple[list[MotionCandidate], float]:
    """Motion candidates across the whole clip, and the sampling rate their indices refer to."""
    fps = sample_fps(duration)
    code, raw = await run_process(motion_grid_command(ffmpeg, path, fps), timeout=DECODE_TIMEOUT_SEC)
    if code != 0 or not raw:
        return [], fps
    return await asyncio.to_thread(_candidates_from_raw, raw, fps, max_crops, exclude), fps


def _candidates_from_raw(
    raw: bytes, fps: float, max_crops: int, exclude: Sequence[dict[str, float]]
) -> list[MotionCandidate]:
    frames = decode_gray_grid(raw)
    indices = thin_indices(len(frames))
    return find_motion_candidates(
        frames[indices],
        [round(index / fps, 2) for index in indices],
        max_crops=max_crops,
        indices=indices,
        exclude=exclude,
    )


async def extract_sampled_frames(
    run_process,
    ffmpeg: str,
    path: Path,
    fps: float,
    indices: Sequence[int],
    max_width: int,
) -> dict[int, bytes]:
    """JPEGs of the given sample indices, decoded exactly; empty when they cannot be matched."""
    wanted = sorted(set(indices))
    if not wanted:
        return {}
    code, data = await run_process(
        sampled_frames_command(ffmpeg, path, fps, wanted, max_width), timeout=DECODE_TIMEOUT_SEC
    )
    jpegs = split_jpegs(data) if code == 0 else []
    if len(jpegs) != len(wanted):
        return {}
    return dict(zip(wanted, jpegs, strict=True))
