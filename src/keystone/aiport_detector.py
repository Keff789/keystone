"""Apache-2.0 YOLOX ONNX object detector, motion gate, and Protect SmartDetect tracker."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from keystone_perception.color import (
    appearance_signature,
    appearance_similarity,
    classify_person_color,
    classify_vehicle_color,
)
from keystone_perception.model_assets import YOLOX_SHA256, YOLOX_URLS
from keystone_perception.onnx_models import _build_yolox_grids, _nms
from keystone_perception.reflection import EXPOSURE_GRID_SHAPE
from keystone_perception.reflection import exposure_gain as _exposure_gain
from keystone_perception.reflection import roi_bounds as _roi_bounds
from PIL import Image

from .aiport_camera_clock import frame_clock_changed
from .aiport_motion import MATCH_GATE, Box, Kinematics, box_geometry, min_cost_matching, prior_for
from .brand import USER_AGENT
from .config import DEFAULT_THUMBNAIL_PRIORITY, AccelerationConfig
from .face import DetectedFace, crop_square_jpeg
from .lpr import PlateDetection, plate_recognition_attrs
from .native_face import build_face_track_attributes, face_mask, link_person_tracker
from .npu_runtime import NpuGraph
from .ort_runtime import create_onnx_session, session_provider_label

LOG = logging.getLogger(__name__)


def _download_verified(url: str, dest: Path, expected_sha256: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as handle:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                handle.write(chunk)
        digest = hasher.hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}"
            )
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

_REF_ANALYZE_WIDTH = 960.0
_MIN_BOX_PX_AT_REF_WIDTH = 12.0
# Color-name histogram overlap (see appearance_similarity). Measured on MOT17 pedestrians, 0.8 keeps
# half of real returns while accepting ~11% of different people in dim crowds, so a return also has
# to come back where the object left. Below 0.5 two fragments are taken to be different objects.
_SAME_APPEARANCE = 0.8
_DIFFERENT_APPEARANCE = 0.5
# Edges this close to the image boundary may be clipped by the camera.
_FRAME_BORDER = 0.005
# Allow detector jitter at a fixed vehicle corner, relative to the more complete view.
_VEHICLE_EDGE_TOLERANCE = 1 / 8
_REENTRY_REVIEW_MS = 2_500
# Fragments this close in time can be merged at leave on position alone (about two missed samples).
_STITCH_GAP_MS = 2_000

# COCO-80 class index -> (Protect objectType, optional vehicleType or animal subclass)
_COCO_TO_PROTECT: dict[int, tuple[str, str | None]] = {
    0: ("person", None),
    1: ("vehicle", "bike"),
    2: ("vehicle", "car"),
    3: ("vehicle", "motorcycle"),
    5: ("vehicle", "bus"),
    7: ("vehicle", "truck"),
    14: ("animal", "bird"),
    15: ("animal", "cat"),
    16: ("animal", "dog"),
    17: ("animal", "horse"),
    18: ("animal", "sheep"),
    19: ("animal", "cow"),
    21: ("animal", "bear"),
}


@dataclass(frozen=True)
class Detection:
    object_type: str  # "person" | "vehicle" | "animal" | "package"
    confidence: float  # 0.0..1.0
    box_1000: tuple[int, int, int, int]  # Protect 0..1000 integer [x, y, w, h]
    box_norm: tuple[float, float, float, float]  # [x1, y1, x2, y2] in 0..1
    vehicle_type: str | None = None
    plate: PlateDetection | None = None
    from_crop: bool = False
    clip_verified: bool = False
    subclass: str | None = None


def box_norm_to_1000(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Convert normalized ``(x1, y1, x2, y2)`` to Protect 0..1000 integer ``(x, y, w, h)``."""
    x1, y1, x2, y2 = box
    return (
        int(round(x1 * 1000.0)),
        int(round(y1 * 1000.0)),
        max(1, int(round((x2 - x1) * 1000.0))),
        max(1, int(round((y2 - y1) * 1000.0))),
    )


def _iou_norm(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _box_center_shift(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Euclidean distance between box centers in normalized 0..1 coordinates."""
    dx = ((a[0] + a[2]) - (b[0] + b[2])) * 0.5
    dy = ((a[1] + a[3]) - (b[1] + b[3])) * 0.5
    return math.hypot(dx, dy)


def _vehicle_resized_in_place(a: Box, b: Box) -> bool:
    """A partial view can change a vehicle's extent while one corner stays put.

    Require an unclipped edge to agree on each axis. A frame boundary can also
    stay fixed as a vehicle drives into view, and is not evidence of stillness.
    """
    resized = False
    for i in (0, 1):
        lo, hi = a[i], a[i + 2]
        new_lo, new_hi = b[i], b[i + 2]
        tolerance = _VEHICLE_EDGE_TOLERANCE * max(hi - lo, new_hi - new_lo)
        lo_shift, hi_shift = abs(lo - new_lo), abs(hi - new_hi)
        fixed_lo = min(lo, new_lo) > _FRAME_BORDER and lo_shift <= tolerance
        fixed_hi = max(hi, new_hi) < 1 - _FRAME_BORDER and hi_shift <= tolerance
        if not (fixed_lo or fixed_hi):
            return False
        # Translation and head-on motion move opposite edges by similar amounts.
        if abs(lo_shift - hi_shift) > tolerance / 2:
            resized = True
    return resized


def _frame_edges(box: tuple[float, float, float, float]) -> set[tuple[str, int]]:
    """Frame edges a box touches, with tenths of the edge its span covers (within its size, at most 12%)."""
    x1, y1, x2, y2 = box
    mx, my = min(0.12, x2 - x1), min(0.12, y2 - y1)
    edges = set()
    for edge, near, (lo, hi) in (
        ("left", x1 <= mx, (y1, y2)),
        ("right", 1 - x2 <= mx, (y1, y2)),
        ("top", y1 <= my, (x1, x2)),
        ("bottom", 1 - y2 <= my, (x1, x2)),
    ):
        if near:
            edges.update((edge, tenth) for tenth in range(max(0, int(lo * 10)), min(9, int(hi * 10)) + 1))
    return edges


def jpeg_dimensions(image_bytes: bytes) -> tuple[int, int] | None:
    """Read (width, height) from an image header without decoding pixels, or None if invalid."""
    if not image_bytes:
        return None
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            w, h = img.size
    except (OSError, ValueError):
        return None
    return (w, h) if w > 0 and h > 0 else None


def _decode_rgb(frame_bytes: bytes) -> Image.Image | None:
    if not frame_bytes:
        return None
    try:
        with Image.open(BytesIO(frame_bytes)) as img:
            return img.convert("RGB")
    except (OSError, ValueError):
        return None


class YoloxDetector:
    """Thread-safe Apache-2.0 YOLOX detector running on ONNX Runtime."""

    def __init__(
        self,
        *,
        model_dir: Path,
        variant: str = "yolox_tiny",
        auto_download: bool = True,
        threads: int = 2,
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        cache_dir: Path | None = None,
        acceleration: AccelerationConfig | None = None,
        allow_spinning: bool = True,
    ) -> None:
        if variant not in YOLOX_URLS:
            raise ValueError(f"Unsupported YOLOX variant {variant!r}; expected {sorted(YOLOX_URLS)}")
        self.model_dir = model_dir
        self.variant = variant
        self.url, self.input_size = YOLOX_URLS[variant]
        self.auto_download = auto_download
        self.threads = max(1, threads)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.cache_dir = cache_dir
        self.acceleration = acceleration
        self.allow_spinning = allow_spinning

        self._session: Any = None
        self._input_name: str = "images"
        self._grids, self._strides = _build_yolox_grids(self.input_size)
        self._lock = asyncio.Lock()

    @property
    def model_path(self) -> Path:
        return self.model_dir / f"{self.variant}.onnx"

    @property
    def active_provider(self) -> str:
        return session_provider_label(self._session) if self._session is not None else "unloaded"

    async def prepare(self) -> None:
        async with self._lock:
            if self._session is not None:
                return
            await asyncio.to_thread(self._load_sync)

    def _load_sync(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        if not self.model_path.is_file():
            if not self.auto_download:
                raise FileNotFoundError(f"YOLOX model missing: {self.model_path}")
            LOG.info("Downloading Apache-2.0 %s ONNX model -> %s", self.variant, self.model_path)
            _download_verified(self.url, self.model_path, YOLOX_SHA256[self.variant])

        self._session, _ = create_onnx_session(
            self.model_path,
            threads=self.threads,
            allow_spinning=self.allow_spinning,
            acceleration=self.acceleration,
            graph_cache_dir=self.cache_dir,
            allow_openvino=True,
            allow_cuda=True,
            allow_migraphx=True,
            # The CoreML speedup for YOLOX required the ALL compute-unit setting.
            allow_coreml=self.acceleration is not None and self.acceleration.coreml_compute_units == "ALL",
            label=f"aiport:{self.variant}",
            npu_graph=NpuGraph("yolox", self.input_size),
        )
        self._input_name = self._session.get_inputs()[0].name
        LOG.info(
            "Loaded %s ONNX detector from %s (input=%dx%d, provider=%s, threads=%d)",
            self.variant,
            self.model_path,
            self.input_size,
            self.input_size,
            self.active_provider,
            self.threads,
        )

    async def detect(
        self,
        image_bytes: bytes,
        *,
        confidence_threshold: float | Mapping[str, float] | None = None,
    ) -> list[Detection]:
        await self.prepare()
        return await asyncio.to_thread(
            self._detect_sync, image_bytes, confidence_threshold=confidence_threshold
        )

    async def detect_crops(
        self,
        image_bytes: bytes,
        crops: Sequence[tuple[float, float, float, float]],
        *,
        confidence_threshold: float | Mapping[str, float] | None = None,
    ) -> list[Detection]:
        """Detect inside normalized [x1, y1, x2, y2] crops, with boxes on the whole image.

        Objects cut by a crop edge inside the image are dropped: the whole-image pass sees them.
        """
        await self.prepare()
        return await asyncio.to_thread(
            self._detect_crops_sync,
            image_bytes,
            crops,
            confidence_threshold=confidence_threshold,
        )

    def crop_size_for_dimensions(self, width: int, height: int) -> tuple[float, float] | None:
        """Normalized size of a square crop at the model input, if it shows 1.5x the detail."""
        if width <= 0 or height <= 0 or max(width, height) < 1.5 * self.input_size:
            return None
        side = min(self.input_size, width, height)
        return side / width, side / height

    def crop_size(self, image_bytes: bytes) -> tuple[float, float] | None:
        """Normalized size of a square crop at the model input, if it shows 1.5x the detail.

        A whole-image pass shrinks a 1920-pixel frame threefold, losing small objects.
        """
        dims = jpeg_dimensions(image_bytes)
        return self.crop_size_for_dimensions(*dims) if dims is not None else None

    def _detect_sync(
        self,
        image_bytes: bytes,
        *,
        confidence_threshold: float | Mapping[str, float] | None = None,
    ) -> list[Detection]:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
        return self._detections(
            rgb, (0, 0, *rgb.size), rgb.size, confidence_threshold=confidence_threshold
        )

    def _detect_crops_sync(
        self,
        image_bytes: bytes,
        crops: Sequence[tuple[float, float, float, float]],
        *,
        confidence_threshold: float | Mapping[str, float] | None = None,
    ) -> list[Detection]:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
        w, h = rgb.size
        found: list[Detection] = []
        for x1, y1, x2, y2 in crops:
            left = max(0, min(w, round(x1 * w)))
            top = max(0, min(h, round(y1 * h)))
            right = max(0, min(w, round(x2 * w)))
            bottom = max(0, min(h, round(y2 * h)))
            if right <= left or bottom <= top:
                continue
            bounds = (left, top, right, bottom)
            found.extend(
                self._detections(
                    rgb.crop(bounds),
                    bounds,
                    (w, h),
                    from_crop=True,
                    confidence_threshold=confidence_threshold,
                )
            )
        # Crops can overlap, so an object inside two of them is found twice.
        out: list[Detection] = []
        for obj_type in dict.fromkeys(d.object_type for d in found):
            group = [d for d in found if d.object_type == obj_type]
            boxes = np.array([d.box_norm for d in group], dtype=np.float32)
            scores = np.array([d.confidence for d in group], dtype=np.float32)
            out.extend(group[i] for i in _nms(boxes, scores, self.nms_threshold))
        return out

    def _detections(
        self,
        image: Image.Image,
        bounds: tuple[int, int, int, int],
        size: tuple[int, int],
        *,
        from_crop: bool = False,
        confidence_threshold: float | Mapping[str, float] | None = None,
    ) -> list[Detection]:
        """Run YOLOX on ``image``, which covers pixel ``bounds`` of a frame of ``size``."""
        crop_w, crop_h = image.size
        orig_w, orig_h = size
        if crop_w <= 0 or crop_h <= 0:
            return []
        ratio = min(self.input_size / crop_w, self.input_size / crop_h)
        new_w = max(1, int(round(crop_w * ratio)))
        new_h = max(1, int(round(crop_h * ratio)))
        resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

        # Official YOLOX preprocessing: BGR, 0..255 float32, padded with 114
        canvas = np.full((self.input_size, self.input_size, 3), 114.0, dtype=np.float32)
        arr_rgb = np.asarray(resized, dtype=np.float32)
        canvas[:new_h, :new_w, :] = arr_rgb[:, :, ::-1]  # RGB -> BGR
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...])

        raw = self._session.run(None, {self._input_name: blob})[0]
        preds = raw.copy()
        preds[..., :2] = (preds[..., :2] + self._grids) * self._strides
        preds[..., 2:4] = np.exp(np.clip(preds[..., 2:4], -10.0, 10.0)) * self._strides
        pred = preds[0]  # (N, 85)

        obj_conf = pred[:, 4:5]
        cls_probs = pred[:, 5:]
        scores_mat = obj_conf * cls_probs
        cls_ids = scores_mat.argmax(axis=1)
        scores = scores_mat[np.arange(scores_mat.shape[0]), cls_ids]

        threshold = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        if isinstance(threshold, Mapping):
            if not threshold:
                floor = self.confidence_threshold
            elif all(t in threshold for t in ("person", "vehicle", "animal")):
                floor = min(threshold.values())
            else:
                floor = min(self.confidence_threshold, *threshold.values())
            mask = scores >= floor
        else:
            mask = scores >= threshold
        if not np.any(mask):
            return []

        pred_f = pred[mask]
        cls_f = cls_ids[mask]
        scores_f = scores[mask]

        cx, cy, bw, bh = pred_f[:, 0], pred_f[:, 1], pred_f[:, 2], pred_f[:, 3]
        x1 = np.clip((cx - bw * 0.5) / ratio, 0.0, crop_w)
        y1 = np.clip((cy - bh * 0.5) / ratio, 0.0, crop_h)
        x2 = np.clip((cx + bw * 0.5) / ratio, 0.0, crop_w)
        y2 = np.clip((cy + bh * 0.5) / ratio, 0.0, crop_h)
        boxes_xyxy = np.stack((x1, y1, x2, y2), axis=1)

        out: list[Detection] = []
        # Per Protect-class NMS so overlapping car+truck labels collapse cleanly
        grouped: dict[str, list[int]] = {}
        for idx, cid in enumerate(cls_f.tolist()):
            mapped = _COCO_TO_PROTECT.get(cid)
            if mapped is None:
                continue
            obj_type = mapped[0]
            if isinstance(threshold, Mapping):
                cutoff = threshold.get(obj_type, self.confidence_threshold)
                # Match the precision of the vectorized threshold check above.
                if scores_f[idx] < scores_f.dtype.type(cutoff):
                    continue
            grouped.setdefault(obj_type, []).append(idx)

        # Drop boxes under 12px at the historical 960px analyzer width. Scale the floor with the
        # frame so aiport.analyze_max_width=416/640 keeps the same normalized minimum size
        # instead of silently discarding small/distant objects.
        min_side_px = _MIN_BOX_PX_AT_REF_WIDTH * min(1.0, orig_w / _REF_ANALYZE_WIDTH)
        left, top, right, bottom = bounds
        margin = 0.01 * max(crop_w, crop_h)

        for obj_type, indices in grouped.items():
            idx_arr = np.array(indices, dtype=np.int64)
            keep = _nms(boxes_xyxy[idx_arr], scores_f[idx_arr], self.nms_threshold)
            for k in keep:
                orig_idx = int(idx_arr[k])
                bx1, by1, bx2, by2 = boxes_xyxy[orig_idx].tolist()
                if (bx2 - bx1) < min_side_px or (by2 - by1) < min_side_px:
                    continue
                if ((left > 0 and bx1 <= margin) or (top > 0 and by1 <= margin)
                        or (right < orig_w and bx2 >= crop_w - margin)
                        or (bottom < orig_h and by2 >= crop_h - margin)):
                    continue  # cut by a crop edge inside the frame
                nx1, ny1 = (bx1 + left) / orig_w, (by1 + top) / orig_h
                nx2, ny2 = (bx2 + left) / orig_w, (by2 + top) / orig_h
                box_1000 = box_norm_to_1000((nx1, ny1, nx2, ny2))
                _, subtype = _COCO_TO_PROTECT[int(cls_f[orig_idx])]
                out.append(
                    Detection(
                        object_type=obj_type,
                        confidence=float(scores_f[orig_idx]),
                        box_1000=box_1000,
                        box_norm=(nx1, ny1, nx2, ny2),
                        vehicle_type=subtype if obj_type == "vehicle" else None,
                        subclass=subtype if obj_type == "animal" else None,
                        from_crop=from_crop,
                    )
                )
        return out


def _outside_exposure_shift(delta: np.ndarray, bounds: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bounds
    if delta.size - (y2 - y1) * (x2 - x1) >= delta.size * 0.05:
        outside = np.ones(delta.shape, dtype=bool)
        outside[y1:y2, x1:x2] = False
        return float(np.median(delta[outside]))
    # For a nearly full-frame box, only subtract a shift that is uniform across the image.
    shift = float(np.median(delta))
    return shift if np.mean(np.abs(delta - shift) <= 5.0) >= 0.90 else 0.0


_MAX_BLACKOUT_FRAMES = 3
MOTION_GRID_SHAPE = EXPOSURE_GRID_SHAPE
# Apply the compactness fill check only once a component's bounding box reaches this many cells,
# so tiny distant wildlife blobs (e.g. an 8-cell L-shape) are not penalized.
_MIN_BLOB_FILL_BBOX_CELLS = 20


class MotionZoneMask(NamedTuple):
    """Rasterized Protect smart-zone and exclude-zone masks on the MotionGate grid."""

    allow: np.ndarray | None = None
    exclude: np.ndarray | None = None


class MotionGate:
    """Downsampled frame differencing and background model for motion/foreground gating."""

    def __init__(
        self,
        threshold: float = 1.8,
        *,
        pixel_delta: float = 22.0,
        active_fraction: float = 0.012,
    ) -> None:
        self.threshold = threshold
        self.pixel_delta = pixel_delta
        self.active_fraction = active_fraction
        self._prev: np.ndarray | None = None
        self._bg: np.ndarray | None = None
        self._bg_frames: int = 0
        self._last_local_delta: np.ndarray | None = None
        self._local_shift: float = 0.0
        self._last_bg_delta: np.ndarray | None = None
        self._prev_chroma: float = 0.0
        self._blackout_frames: int = 0
        self.scene_transition: bool = False

    def has_motion(self, jpeg_bytes: bytes) -> bool:
        with Image.open(BytesIO(jpeg_bytes)) as img:
            thumb = img.resize((MOTION_GRID_SHAPE[1], MOTION_GRID_SHAPE[0]), Image.Resampling.BILINEAR)
            gray = np.asarray(thumb.convert("L"), dtype=np.float32)
        # Sample the perimeter so a close, colorful object in the middle of the frame
        # cannot by itself look like the camera switched out of monochrome IR.
        rgb = np.asarray(thumb.convert("RGB"))
        border = np.concatenate((rgb[0, ::3], rgb[-1, ::3], rgb[1:-1:3, 0], rgb[1:-1:3, -1]))
        chroma = float(np.median(np.ptp(border, axis=1)))
        previous, previous_chroma = self._prev, self._prev_chroma
        self.scene_transition = False
        if previous is None or self._bg is None:
            self._prev, self._prev_chroma = gray, chroma
            self._bg = gray.copy()
            self._bg_frames = 1
            return True

        delta = gray - previous
        diff = np.abs(delta)
        shift = float(np.median(delta))
        additive_diff = np.abs(delta - shift)

        # A blackout loses usable scene contrast; keep the pre-blackout reference for a few
        # frames so a brief drop recovers cleanly, then settle if the scene stays dark.
        luma = float(gray.mean())
        was_blackout = self._blackout_frames > 0
        is_dark = luma <= 12.0 and gray.std() <= 10.0
        still_blackout = is_dark and (
            was_blackout or (previous.mean() >= 3.0 * luma and np.mean(delta <= -12.0) >= 0.65)
        )
        if still_blackout and self._blackout_frames < _MAX_BLACKOUT_FRAMES:
            self._blackout_frames += 1
            self.scene_transition = True
            return True
        self._blackout_frames = 0
        if still_blackout:
            self._prev, self._prev_chroma = gray, chroma
            self._bg = gray.copy()
            self.scene_transition = True
            return True

        self._prev, self._prev_chroma = gray, chroma

        gain = _exposure_gain(previous, gray)
        local_diff = additive_diff
        raw_shift = shift
        if gain != 1.0:
            raw_shift = float(np.median(gray - gain * previous))
            predicted = np.clip(gain * previous + raw_shift, 0.0, 255.0)
            delta = gray - predicted
            shift = float(np.median(delta))
            local_diff = np.abs(delta - shift)

        low_chroma, high_chroma = sorted((chroma, previous_chroma))
        changed_mode = (
            low_chroma <= 5.0
            and high_chroma - low_chroma >= 3.0
            and low_chroma <= 0.5 * high_chroma
            and np.mean(additive_diff >= 8.0) >= 0.45
        )
        if changed_mode or (was_blackout and float(np.mean(local_diff >= 8.0)) >= 0.45):
            self._bg = gray.copy()
            self.scene_transition = True
            return True

        if gain != 1.0:
            # Keep the background in the current exposure without blending in moving objects.
            prev_bg_delta = previous - self._bg
            prev_bg_shift = float(np.median(prev_bg_delta))
            if float(np.mean(np.abs(prev_bg_delta - prev_bg_shift) <= 8.0)) >= 0.65:
                self._bg += prev_bg_shift
                np.clip(self._bg, 0.0, 255.0, out=self._bg)
            self._bg *= gain
            self._bg += raw_shift
            np.clip(self._bg, 0.0, 255.0, out=self._bg)
        self._last_local_delta, self._local_shift = delta, shift

        bg_delta = gray - self._bg
        self._last_bg_delta = bg_delta
        bg_diff = np.abs(bg_delta - float(np.median(bg_delta)))

        if self._bg_frames < 5:
            # Blend quickly during startup warmup to flush any transient frame-0 artifact.
            alpha: np.float32 | np.ndarray = np.where(
                bg_diff < 10.0, np.float32(0.25), np.float32(0.10)
            )
        elif (
            float(np.mean(local_diff)) < self.threshold
            and float(np.mean(bg_diff >= 8.0)) >= 0.35
        ):
            # Scene settled after a lighting or IR cut-filter switch; fast-adapt the background.
            alpha = np.float32(0.35)
        else:
            alpha = np.where(bg_diff < 10.0, np.float32(0.03), np.float32(0.002))
        self._bg += alpha * bg_delta
        self._bg_frames += 1

        if float(np.mean(diff)) >= self.threshold:
            return True
        return float(np.mean(diff >= self.pixel_delta)) >= self.active_fraction

    def box_has_motion(
        self,
        box_norm: tuple[float, float, float, float],
        *,
        pixel_delta: float = 18.0,
        min_active_fraction: float = 0.04,
        min_mean: float = 3.0,
    ) -> bool:
        """Return True if local (exposure-compensated) motion occurred inside box_norm."""
        if self.scene_transition:
            return False
        delta = self._last_local_delta
        if delta is None:
            return True
        bounds = _roi_bounds(delta.shape, box_norm)
        x1, y1, x2, y2 = bounds
        shift = self._local_shift
        if (x2 - x1) * (y2 - y1) >= delta.size * 0.5:
            shift = _outside_exposure_shift(delta, bounds)
        roi = np.abs(delta[y1:y2, x1:x2] - shift)
        if float(np.mean(roi)) >= min_mean:
            return True
        return float(np.mean(roi >= pixel_delta)) >= min_active_fraction

    def box_has_foreground(
        self,
        box_norm: tuple[float, float, float, float],
        *,
        pixel_delta: float = 14.0,
        min_core_fraction: float = 0.35,
        min_core_median: float = 8.0,
    ) -> bool:
        """Return True if the interior core of box_norm differs materially from the static background."""
        if self.scene_transition:
            return False
        delta = self._last_bg_delta
        if delta is None:
            return True
        bounds = _roi_bounds(delta.shape, box_norm)
        x1, y1, x2, y2 = bounds
        mx = int((x2 - x1) * 0.2)
        my = int((y2 - y1) * 0.2)
        interior = np.s_[y1 + my : y2 - my, x1 + mx : x2 - mx]
        core = delta[interior]
        # Exclude the candidate so a close-up object cannot cancel its own contrast.
        bg_shift = _outside_exposure_shift(delta, bounds)
        core_diff = np.abs(core - bg_shift)
        if (
            float(np.median(core_diff)) < min_core_median
            and float(np.mean(core_diff >= pixel_delta)) < min_core_fraction
        ):
            return False
        # Local lighting and haze can change brightness while preserving detail.
        # Tiny or flat patches can't establish that the background is unchanged.
        changed = core_diff >= min_core_median
        count = np.count_nonzero(changed)
        if self._prev is None or count < 64:
            return True
        current = self._prev[interior]
        background = current - core  # before this frame blended into the background
        # Check the changed cells separately so a fixed highlight can't hide a real arrival.
        now, before = (current, background) if count == core.size else (current[changed], background[changed])
        if min(now.std(), before.std()) < 8.0:
            return True
        if count < core.size and np.corrcoef(now, before)[0, 1] < 0.80:
            return True
        return bool(np.corrcoef(current.ravel(), background.ravel())[0, 1] < 0.90)

    def motion_blobs(
        self,
        limit: int,
        exclude: Sequence[tuple[float, float, float, float]] = (),
        *,
        mask: MotionZoneMask | None = None,
        pixel_delta: float = 18.0,
        fg_delta: float = 14.0,
        min_cells: int = 8,
        max_area_fraction: float = 0.15,
        min_fill_ratio: float = 0.25,
        max_aspect_ratio: float = 8.0,
    ) -> list[tuple[float, float, float, float]]:
        """Compact foreground-moving connected-component boxes outside ``exclude`` and inside ``mask``.

        Intersecting frame-to-frame motion with background foreground drops disoccluded empty wakes
        left behind moving people/vehicles, while requiring contiguous compact cells rejects
        scattered wind, sensor noise, and sparse filamentous trails (such as IR spiderwebs) and
        keeps separate movers from being straddled onto dropped crop edges.
        Zone masks are evaluated on each extracted component (center for exclude zones, center or
        bottom-center for smart zones) so boundary objects keep all their motion cells.
        """
        delta = self._last_local_delta
        bg_delta = self._last_bg_delta
        if self.scene_transition or delta is None or bg_delta is None or limit <= 0:
            return []
        min_count = max(1, int(min_cells))
        active = np.abs(delta - self._local_shift) >= pixel_delta
        active &= np.abs(bg_delta - float(np.median(bg_delta))) >= fg_delta
        for box in exclude:
            x1, y1, x2, y2 = _roi_bounds(active.shape, box)
            active[y1:y2, x1:x2] = False
        if int(active.sum()) < min_count:
            return []
        allow = mask.allow if mask is not None and mask.allow is not None and mask.allow.shape == active.shape else None
        excl = mask.exclude if mask is not None and mask.exclude is not None and mask.exclude.shape == active.shape else None
        if allow is not None and not (np.any(active & allow) or np.any(active[:-1] & allow[1:])):
            return []
        if excl is not None and not np.any(active & ~excl):
            return []
        rows, cols = active.shape
        visited = np.zeros_like(active, dtype=bool)
        comps: list[tuple[int, int, int, int, int]] = []
        ys, xs = np.nonzero(active)
        for y0, x0 in zip(ys.tolist(), xs.tolist(), strict=True):
            if visited[y0, x0]:
                continue
            stack = [(y0, x0)]
            visited[y0, x0] = True
            min_y = max_y = y0
            min_x = max_x = x0
            count = 0
            while stack:
                y, x = stack.pop()
                count += 1
                if y < min_y:
                    min_y = y
                elif y > max_y:
                    max_y = y
                if x < min_x:
                    min_x = x
                elif x > max_x:
                    max_x = x
                for ny in range(max(0, y - 1), min(rows, y + 2)):
                    for nx in range(max(0, x - 1), min(cols, x + 2)):
                        if active[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            if count < min_count:
                continue
            bbox_w = max_x + 1 - min_x
            bbox_h = max_y + 1 - min_y
            bbox_cells = bbox_w * bbox_h
            area_frac = bbox_cells / active.size
            if area_frac > max_area_fraction:
                continue
            if bbox_cells >= _MIN_BLOB_FILL_BBOX_CELLS and (
                count / bbox_cells < min_fill_ratio
                or max(bbox_w, bbox_h) > max_aspect_ratio * min(bbox_w, bbox_h)
            ):
                continue
            cx = (min_x + max_x) // 2
            cy = (min_y + max_y) // 2
            if excl is not None and excl[cy, cx]:
                continue
            if allow is not None and not (allow[cy, cx] or allow[max_y, cx] or allow[min(rows - 1, max_y + 1), cx]):
                continue
            comps.append((count, min_x, min_y, max_x + 1, max_y + 1))
        comps.sort(reverse=True)
        return [(x1 / cols, y1 / rows, x2 / cols, y2 / rows) for _, x1, y1, x2, y2 in comps[:limit]]


def center_crop_box(
    box: tuple[float, float, float, float], width: float, height: float,
) -> tuple[float, float, float, float]:
    """Center a normalized ``width`` x ``height`` crop on ``box`` and clamp inside ``[0, 1]``."""
    width = min(1.0, max(0.0, width))
    height = min(1.0, max(0.0, height))
    x1 = min(max((box[0] + box[2]) * 0.5 - width * 0.5, 0.0), 1.0 - width)
    y1 = min(max((box[1] + box[3]) * 0.5 - height * 0.5, 0.0), 1.0 - height)
    return (x1, y1, x1 + width, y1 + height)


def _polygon_mask(shape: tuple[int, int], polygon: list[tuple[float, float]]) -> np.ndarray:
    """Vectorized ray-casting mask for cell centers on a ``(rows, cols)`` grid in 0..1000 coords."""
    rows, cols = shape
    px = ((np.arange(cols, dtype=np.float32) + 0.5) * (1000.0 / cols))[None, :]
    py = ((np.arange(rows, dtype=np.float32) + 0.5) * (1000.0 / rows))[:, None]
    inside = np.zeros(shape, dtype=bool)
    x1, y1 = polygon[-1]
    for x2, y2 in polygon:
        if y1 != y2:
            crosses = (y1 > py) != (y2 > py)
            x_int = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            inside ^= crosses & (px < x_int)
        x1, y1 = x2, y2
    return inside


def build_motion_zone_mask(
    shape: tuple[int, int],
    zones: list[SmartZone] | None,
    exclude_zones: list[SmartZone],
    object_types: set[str] | frozenset[str],
    *,
    has_lines_or_loiter: bool = False,
) -> MotionZoneMask | None:
    """Smart-zone and exclude-zone masks on the MotionGate grid for ``object_types``."""
    allow: np.ndarray | None = None
    if zones is not None and not has_lines_or_loiter:
        allowed = np.zeros(shape, dtype=bool)
        for z in zones:
            if z.object_types is not None and not (object_types & z.object_types):
                continue
            if len(z.polygon) < 3:
                allowed[:] = True
                break
            allowed |= _polygon_mask(shape, z.polygon)
        allow = allowed
    excl: np.ndarray | None = None
    for ez in exclude_zones:
        if len(ez.polygon) < 3:
            continue
        if ez.object_types is not None and not (object_types <= ez.object_types):
            continue
        if excl is None:
            excl = np.zeros(shape, dtype=bool)
        excl |= _polygon_mask(shape, ez.polygon)
    if allow is None and excl is None:
        return None
    return MotionZoneMask(allow=allow, exclude=excl)


class SnapshotRingBuffer:
    """Bounded LRU cache storing cropped and full-FOV JPEGs for Protect DS GetRequest uploads."""

    def __init__(self, max_items: int = 128) -> None:
        self._max = max_items
        self._store: OrderedDict[str, bytes] = OrderedDict()

    def put(self, filename: str, data: bytes) -> None:
        self._store[filename] = data
        self._store.move_to_end(filename)
        while len(self._store) > self._max:
            self._store.popitem(last=False)

    def get(self, filename: str) -> bytes | None:
        return self._store.get(filename)


_DETECTION_THUMB_MIN_SIDE = 256


def crop_detection_jpeg(
    frame_bytes: bytes, box_norm: tuple[float, float, float, float]
) -> tuple[bytes, int, int]:
    """Square object snapshot from a frame JPEG -> (jpeg_bytes, width, height).

    We advertise ``squareEventThumbnail``, so Protect lays these out as squares; a tall person
    crop would be stretched sideways. The square spans the box's long side plus 15% each way,
    with a context floor (up to 256 px, capped at a quarter of the frame's short side) so tiny
    distant detections stay sharp and recognizable in Protect's UI.
    """
    with Image.open(BytesIO(frame_bytes)) as img:
        w, h = img.size
        x1, y1, x2, y2 = box_norm
        min_side = min(_DETECTION_THUMB_MIN_SIDE, min(w, h) // 4)
        return crop_square_jpeg(
            img, (x1 * w, y1 * h, x2 * w, y2 * h), padding=1.3, min_side=min_side, max_side=512
        )


@dataclass
class SmartZone:
    """Protect smart detection or exclude zone polygon in 0..1000 camera coordinates."""

    zone_id: int
    polygon: list[tuple[float, float]]
    object_types: set[str] | None = None


def point_in_polygon(px: float, py: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test in 2D camera coordinates."""
    n = len(polygon)
    if n < 3:
        return True
    inside = False
    x1, y1 = polygon[-1]
    for x2, y2 in polygon:
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def parse_protect_zones(raw_zones: Any) -> list[SmartZone]:
    """Parse Protect ChangeSmartDetectSettings zones/excludeZones map into SmartZone polygons."""
    if not isinstance(raw_zones, dict):
        return []
    parsed: list[SmartZone] = []
    for key, val in raw_zones.items():
        if not isinstance(val, dict):
            continue
        try:
            zid = int(key)
        except (ValueError, TypeError):
            continue
        coord = val.get("coord")
        polygon: list[tuple[float, float]] = []
        if isinstance(coord, list) and len(coord) >= 6 and len(coord) % 2 == 0:
            try:
                polygon = [
                    (float(coord[i]), float(coord[i + 1]))
                    for i in range(0, len(coord), 2)
                ]
            except (ValueError, TypeError):
                polygon = []
        raw_types = val.get("objectTypes")
        obj_types = (
            {str(t) for t in raw_types if isinstance(t, str)}
            if isinstance(raw_types, list)
            else None
        )
        parsed.append(SmartZone(zone_id=zid, polygon=polygon, object_types=obj_types))
    return sorted(parsed, key=lambda z: z.zone_id)


LINE_DIRECTIONS = ("A2B", "B2A", "none")
DEFAULT_LOITER_TRIGGER_MS = 5_000
MIN_LOITER_TRIGGER_MS = 1_000
MAX_LOITER_TRIGGER_MS = 3_600_000


def _cross(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Z component of (A - O) x (B - O)."""
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """True when finite segment a-b intersects finite segment c-d (touching endpoints counts)."""
    d1 = _cross(c[0], c[1], d[0], d[1], a[0], a[1])
    d2 = _cross(c[0], c[1], d[0], d[1], b[0], b[1])
    d3 = _cross(a[0], a[1], b[0], b[1], c[0], c[1])
    d4 = _cross(a[0], a[1], b[0], b[1], d[0], d[1])
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    def _on_seg(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
        return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])

    return (
        (d1 == 0 and _on_seg(c, d, a))
        or (d2 == 0 and _on_seg(c, d, b))
        or (d3 == 0 and _on_seg(a, b, c))
        or (d4 == 0 and _on_seg(a, b, d))
    )


def _finite_floats(values: list[Any]) -> list[float] | None:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in out):
        return None
    return out


def _parse_object_types(raw: Any) -> set[str] | None:
    if isinstance(raw, list):
        return {str(t) for t in raw if isinstance(t, str)}
    return None


@dataclass
class SmartLine:
    """Protect line-crossing tripwire in 0..1000 camera coordinates.

    ``point_a`` is any point on Side A (Protect sends midpoint + perpendicular). A2B means an object
    moved from the half-plane containing ``point_a`` to the opposite one.
    """

    line_id: int
    p1: tuple[float, float]
    p2: tuple[float, float]
    point_a: tuple[float, float]
    direction: str = "none"  # "A2B" | "B2A" | "none" (both)
    object_types: set[str] | None = None
    sensitivity: int = 50

    @property
    def length(self) -> float:
        return math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])

    def signed_distance(self, px: float, py: float) -> float:
        """Signed perpendicular distance (0..1000 units) of P from the infinite line P1->P2."""
        length = self.length
        if length <= 0:
            return 0.0
        return _cross(self.p1[0], self.p1[1], self.p2[0], self.p2[1], px, py) / length

    @property
    def side_a(self) -> int:
        return 1 if self.signed_distance(*self.point_a) > 0 else -1

    def accepts(self, object_type: str) -> bool:
        return self.object_types is None or object_type in self.object_types

    def allows(self, direction: str) -> bool:
        return self.direction == "none" or self.direction == direction


def default_point_a(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
    """Midpoint offset along the left-hand perpendicular of P1->P2 (used when Protect omits PointA)."""
    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy) or 1.0
    offset = 50.0
    return (mx - dy / length * offset, my + dx / length * offset)


def _normalize_direction(raw: Any) -> str:
    val = str(raw or "").strip()
    upper = val.upper()
    if upper in {"A2B", "B2A"}:
        return upper
    return "none"


def parse_protect_lines(raw_lines: Any) -> list[SmartLine]:
    """Parse Protect smartDetectSettings ``lines`` map into SmartLine tripwires (skips malformed)."""
    if not isinstance(raw_lines, dict):
        return []
    parsed: list[SmartLine] = []
    for key, val in raw_lines.items():
        if not isinstance(val, dict):
            continue
        try:
            lid = int(key)
        except (ValueError, TypeError):
            continue
        coord = val.get("coord")
        if not isinstance(coord, list) or len(coord) not in (4, 6):
            continue
        nums = _finite_floats(coord)
        if nums is None:
            continue
        p1, p2 = (nums[0], nums[1]), (nums[2], nums[3])
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1e-6:
            continue
        line = SmartLine(
            line_id=lid,
            p1=p1,
            p2=p2,
            point_a=default_point_a(p1, p2),
            direction=_normalize_direction(val.get("crosslineDirection")),
            object_types=_parse_object_types(val.get("objectTypes")),
        )
        if len(nums) == 6 and abs(line.signed_distance(nums[4], nums[5])) > 1e-6:
            line.point_a = (nums[4], nums[5])
        sens = val.get("sensitivity")
        if isinstance(sens, (int, float)) and not isinstance(sens, bool):
            line.sensitivity = int(sens)
        parsed.append(line)
    return sorted(parsed, key=lambda ln: ln.line_id)


@dataclass
class SmartLoiterZone:
    """Protect loitering zone polygon (0..1000) with per-object-type dwell trigger times in ms."""

    zone_id: int
    polygon: list[tuple[float, float]]
    object_types: set[str] | None = None
    trigger_ms: dict[str, int] = field(default_factory=dict)
    default_trigger_ms: int = DEFAULT_LOITER_TRIGGER_MS
    sensitivity: int = 50

    def accepts(self, object_type: str) -> bool:
        return self.object_types is None or object_type in self.object_types

    def trigger_ms_for(self, object_type: str) -> int:
        return self.trigger_ms.get(object_type, self.default_trigger_ms)

    def contains(self, px: float, py: float) -> bool:
        return point_in_polygon(px, py, self.polygon)


def _clamp_trigger_ms(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    return int(min(MAX_LOITER_TRIGGER_MS, max(MIN_LOITER_TRIGGER_MS, raw)))


def _parse_loiter_triggers(raw: Any) -> dict[str, int]:
    """Accept Protect's Object.assign({}, [...]) dict-of-dicts, a plain list, or {type: ms}."""
    items: list[Any]
    if isinstance(raw, dict):
        items = list(raw.values()) if all(isinstance(v, dict) for v in raw.values()) else [
            {"objectType": k, "loiterTriggerTime": v} for k, v in raw.items()
        ]
    elif isinstance(raw, list):
        items = raw
    else:
        return {}
    out: dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        obj_type = item.get("objectType")
        if not isinstance(obj_type, str):
            continue
        raw_ms = item.get("loiterTriggerTime", item.get("triggerTime"))
        ms = _clamp_trigger_ms(raw_ms)
        if ms is not None:
            out[obj_type] = ms
    return out


def parse_protect_loiter_zones(raw_zones: Any) -> list[SmartLoiterZone]:
    """Parse Protect smartDetectSettings ``loiterZones`` map into SmartLoiterZone polygons."""
    if not isinstance(raw_zones, dict):
        return []
    parsed: list[SmartLoiterZone] = []
    for key, val in raw_zones.items():
        if not isinstance(val, dict):
            continue
        try:
            zid = int(key)
        except (ValueError, TypeError):
            continue
        coord = val.get("coord")
        if not isinstance(coord, list) or len(coord) < 6 or len(coord) % 2 != 0:
            continue
        nums = _finite_floats(coord)
        if nums is None:
            continue
        polygon = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
        raw_triggers = val.get("loiterTriggerTimeMaps")
        if raw_triggers is None:
            raw_triggers = val.get("loiterTriggers")
        zone = SmartLoiterZone(
            zone_id=zid,
            polygon=polygon,
            object_types=_parse_object_types(val.get("objectTypes")),
            trigger_ms=_parse_loiter_triggers(raw_triggers),
        )
        default_ms = _clamp_trigger_ms(val.get("loiterTriggerTime", val.get("triggerTime")))
        if default_ms is not None:
            zone.default_trigger_ms = default_ms
        sens = val.get("sensitivity")
        if isinstance(sens, (int, float)) and not isinstance(sens, bool):
            zone.sensitivity = int(sens)
        parsed.append(zone)
    return sorted(parsed, key=lambda z: z.zone_id)


_FACE_FIELDS = (
    "face", "face_tracker_id", "face_first_ms", "face_best_wall_ms", "face_best_stream_ms", "face_seen_ms", "face_box_1000",
)


@dataclass
class _Track:
    tracker_id: int
    object_type: str
    vehicle_type: str | None
    box_norm: tuple[float, float, float, float]
    box_1000: tuple[int, int, int, int]
    confidence: float
    first_seen_ms: int
    last_seen_ms: int
    zones: list[int] = field(default_factory=lambda: [1])
    hits: int = 1
    confirmed: bool = False
    best_conf: float = 0.0
    needs_fresh_sighting: bool = False  # retain the association until an object is seen in the new segment
    best_wall_ms: int = 0
    best_stream_ms: int = 0
    best_box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    best_box_1000: tuple[int, int, int, int] = (0, 0, 1000, 1000)
    best_frame_bytes: bytes = b""
    color_wall_ms: int | None = None
    color: tuple[str, int] | None = None
    anchor_box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    last_moved_ms: int = 0
    stationary: bool = False
    wake_hits: int = 0
    missed_frames: int = 0
    has_moved: bool = False  # moved since it appeared or woke
    from_crop: bool = False  # last seen via snapshot-resolution motion crop
    first_box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # box when this event first saw it
    first_motion_ms: int = 0  # motion-clock time of first_box_norm (matches motion.t_ms)
    reentry_pending: bool = False  # defer reporting while checking whether this arrival is a return
    motion: Kinematics | None = None
    appearance: np.ndarray | None = None
    appearance_wall_ms: int | None = None  # best_wall_ms the appearance signature was taken from
    # Line crossing state (0..1000 coords): committed side (+1/-1) and the anchor where it was committed
    line_side: dict[int, int] = field(default_factory=dict)
    line_side_pt: dict[int, tuple[float, float]] = field(default_factory=dict)
    line_last_cross_ms: dict[int, int] = field(default_factory=dict)
    pending_crossings: list[tuple[int, str]] = field(default_factory=list)
    lines_active: set[int] = field(default_factory=set)  # lines crossed and still reported open
    lines_crossed: set[int] = field(default_factory=set)  # every line crossed during this track's life
    # Loitering state: zone -> dwell start ms (continuous inside), zone -> trigger ms (actively loitering)
    loiter_entered: dict[int, int] = field(default_factory=dict)
    loitering: dict[int, int] = field(default_factory=dict)
    loiter_hit: set[int] = field(default_factory=set)
    idle_since_ms: int = 0
    # Native Protect face linked to this person track (best quality face seen during the event)
    face: DetectedFace | None = None
    face_tracker_id: int = 0
    face_first_ms: int = 0
    face_best_wall_ms: int = 0
    face_best_stream_ms: int = 0
    face_seen_ms: int = 0
    face_box_1000: tuple[int, int, int, int] = (0, 0, 0, 0)  # latest face box (live descriptors)

    # Best OCR result for a vehicle or standalone plate track
    plate_text: str = ""
    plate_conf: float = 0.0
    plate_candidates: list[tuple[str, float]] = field(default_factory=list)
    lpr_attempts: int = 0

    def rebase_after_clock_change(
        self, wall_ms: int, delta_ms: int, *, motion_ms: int | None = None
    ) -> None:
        """Keep matching and dwell state while starting a fresh event."""
        self.first_seen_ms = wall_ms
        self.first_box_norm = self.box_norm
        self.last_seen_ms += delta_ms
        self.last_moved_ms += delta_ms
        if motion_ms is not None:
            self.first_motion_ms = motion_ms
        else:
            self.first_motion_ms = wall_ms
            if self.motion is not None:
                self.motion.t_ms += delta_ms
        if self.idle_since_ms:
            self.idle_since_ms += delta_ms
        if self.color_wall_ms is not None:
            self.color_wall_ms += delta_ms
        for timestamps in (self.line_last_cross_ms, self.loiter_entered, self.loitering):
            for zone_id in timestamps:
                timestamps[zone_id] += delta_ms

        self.best_conf = 0.0
        self.best_wall_ms = 0
        self.best_stream_ms = 0
        self.best_frame_bytes = b""
        self.reset_face()
        self.lines_active.clear()
        self.lines_crossed.clear()
        self.loiter_hit = set(self.loitering)

    def capture_best(self, frame_bytes: bytes, *, wall_ms: int, stream_ms: int) -> None:
        """Record the track's current sighting as its best snapshot."""
        self.best_conf = self.confidence
        self.best_wall_ms = wall_ms
        self.best_stream_ms = stream_ms
        self.best_box_norm = self.box_norm
        self.best_box_1000 = self.box_1000
        self.best_frame_bytes = frame_bytes

    def reset_face(self) -> None:
        # Keep in step with _FACE_FIELDS.
        self.face = None
        self.face_tracker_id = 0
        self.face_first_ms = 0
        self.face_best_wall_ms = 0
        self.face_best_stream_ms = 0
        self.face_seen_ms = 0
        self.face_box_1000 = (0, 0, 0, 0)

    def reset_geometry(self, *, keep_event_history: bool = False) -> None:
        self.line_side.clear()
        self.line_side_pt.clear()
        self.line_last_cross_ms.clear()
        self.pending_crossings.clear()
        self.lines_active.clear()
        if not keep_event_history:
            self.lines_crossed.clear()
            self.loiter_hit.clear()
        self.loiter_entered.clear()
        self.loitering.clear()
        self.idle_since_ms = 0


@dataclass
class _CameraMotionInterval:
    start_wall_ms: int
    start_stream_ms: int
    inherited_smart_event: bool
    published_smart: bool


@dataclass
class SmartDetectTracker:
    """Multi-object tracker emitting Protect 7.3.74 EventSmartDetect enter/moving/leave payloads."""

    device_id: str
    snapshots: SnapshotRingBuffer
    allowed_types: set[str] = field(default_factory=lambda: {"person", "vehicle", "animal"})
    zones: list[SmartZone] | None = None
    exclude_zones: list[SmartZone] = field(default_factory=list)
    confirm_hits: int = 2
    instant_confirm_conf: float = 0.80
    leave_grace_ms: int = 3500
    max_event_ms: int = 60_000
    moving_interval_ms: int = 500
    stationary_timeout_ms: int = 12_000
    stationary_iou: float = 0.80
    stationary_shift: float = 0.035
    wake_iou: float = 0.72
    wake_shift: float = 0.05
    stationary_expire_frames: int = 5
    stationary_expire_ms: int = 15_000
    lines: list[SmartLine] = field(default_factory=list)
    loiter_zones: list[SmartLoiterZone] = field(default_factory=list)
    line_hysteresis: float = 6.0  # 0..1000 units an anchor must clear the line by to commit a side
    line_cooldown_ms: int = 1_500  # per-track per-line minimum gap between counted crossings
    face_good_quality: int = 90  # stop re-scanning a person once its face reaches this qualityScore

    # Hold an event open this long after its objects leave view, for a return that looks the same.
    reentry_ms: int = field(default=0, kw_only=True)
    frame_aspect: float = field(default=16 / 9, kw_only=True)  # frame width / height
    thumbnail_priority: Sequence[str] = field(default=DEFAULT_THUMBNAIL_PRIORITY, kw_only=True)
    camera_motion: bool | None = field(default=None, init=False)
    _camera_interval: _CameraMotionInterval | None = field(default=None, init=False)
    _last_camera_edge_ms: int | None = field(default=None, init=False)
    _camera_epoch_floor: tuple[int, int] | None = field(default=None, init=False)

    _next_id: int = 1000
    _tracks: dict[int, _Track] = field(default_factory=dict)
    _event_open: bool = False
    _event_started_ms: int = 0
    _event_tracks: dict[int, _Track] = field(default_factory=dict)
    _held_until_ms: int | None = None  # event waiting for a departed object to return
    _last_moving_ms: int = 0
    _published_boxes: dict[int, tuple[int, int, int, int]] = field(default_factory=dict, init=False)
    _published_face_ids: set[int] = field(default_factory=set, init=False)
    _last_frame_clocks: tuple[int, int, object | None] | None = None
    _last_frame_timeline_ms: int | None = None
    # Per line -> per objectType -> [cumulative A2B, cumulative B2A]
    _line_counts: dict[int, dict[str, list[int]]] = field(default_factory=dict)
    # Per line -> per objectType -> [A2B add, B2A add] not yet reported
    _line_deltas: dict[int, dict[str, list[int]]] = field(default_factory=dict)
    _line_open: set[int] = field(default_factory=set)
    _line_level: dict[int, int] = field(default_factory=dict)
    _loiter_open: set[int] = field(default_factory=set)
    _loiter_level: dict[int, int] = field(default_factory=dict)

    @property
    def lpr_enabled(self) -> bool:
        return "licensePlate" in self.allowed_types

    @property
    def last_frame_wall_ms(self) -> int | None:
        return self._last_frame_clocks[0] if self._last_frame_clocks is not None else None

    def lpr_candidates(
        self, wall_ms: int, *, lock_conf: float, max_attempts: int = 20
    ) -> list[tuple[int, tuple[float, float, float, float]]]:
        """Moving vehicle tracks seen in the frame at ``wall_ms`` that still need a plate read."""
        if not self.lpr_enabled:
            return []
        return [
            (tid, tr.box_norm)
            for tid, tr in self._tracks.items()
            if tr.object_type == "vehicle"
            and tr.last_seen_ms == wall_ms
            and not tr.stationary
            and tr.plate_conf < lock_conf
            and tr.lpr_attempts < max_attempts
        ]

    def note_lpr_attempt(self, tracker_id: int) -> None:
        tr = self._tracks.get(tracker_id)
        if tr is not None:
            tr.lpr_attempts += 1

    def set_plate(
        self, tracker_id: int, text: str, confidence: float, candidates: list[tuple[str, float]]
    ) -> bool:
        """Keep the best OCR result for a vehicle or standalone plate track."""
        tr = self._tracks.get(tracker_id)
        if tr is None or tr.object_type not in {"vehicle", "licensePlate"} or not text:
            return False
        if text == tr.plate_text:
            # Same plate again: keep the best confidence, refresh alternates.
            if confidence > tr.plate_conf:
                tr.plate_conf = confidence
                tr.plate_candidates = list(candidates) or [(text, confidence)]
            return True
        if confidence <= tr.plate_conf:
            return False
        tr.plate_text = text
        tr.plate_conf = confidence
        tr.plate_candidates = list(candidates) or [(text, confidence)]
        return True

    def _plate_for(self, tr: _Track) -> str:
        return tr.plate_text if (self.lpr_enabled and tr.object_type in {"vehicle", "licensePlate"}) else ""

    def set_lines(self, lines: list[SmartLine]) -> None:
        """Replace tripwires; keep counts/side state only for lines whose geometry is unchanged."""
        old = {ln.line_id: ln for ln in self.lines}
        new = {ln.line_id: ln for ln in lines}
        changed = {lid for lid in old if lid not in new or old[lid] != new[lid]}
        self.lines = list(lines)
        for lid in changed:
            self._line_counts.pop(lid, None)
            self._line_deltas.pop(lid, None)
            self._line_open.discard(lid)
            self._line_level.pop(lid, None)
            for tr in self._tracks.values():
                tr.line_side.pop(lid, None)
                tr.line_side_pt.pop(lid, None)
                tr.line_last_cross_ms.pop(lid, None)
                tr.lines_active.discard(lid)
                tr.pending_crossings = [pc for pc in tr.pending_crossings if pc[0] != lid]

    def set_loiter_zones(self, zones: list[SmartLoiterZone]) -> None:
        """Replace loiter zones; dwell timers survive only for zones whose definition is unchanged."""
        old = {z.zone_id: z for z in self.loiter_zones}
        new = {z.zone_id: z for z in zones}
        changed = {zid for zid in old if zid not in new or old[zid] != new[zid]}
        self.loiter_zones = list(zones)
        for zid in changed:
            self._loiter_open.discard(zid)
            self._loiter_level.pop(zid, None)
            for tr in self._tracks.values():
                tr.loiter_entered.pop(zid, None)
                tr.loitering.pop(zid, None)

    @property
    def active(self) -> bool:
        """True while tracking an object or an event still needs to be closed."""
        return self._event_open or self.needs_inference

    @property
    def needs_inference(self) -> bool:
        """Keep sampling open events and pending tracks, except during a hold with no active tracks."""
        return (
            (self._event_open and self._held_until_ms is None)
            or any(not tr.stationary for tr in self._tracks.values())
        )

    def _clock_changed(self, wall_ms: int, stream_ms: int, clock_epoch: object | None) -> bool:
        return frame_clock_changed(self._last_frame_clocks, wall_ms, stream_ms, clock_epoch)

    def hold_due(self, wall_ms: int, stream_ms: int, clock_epoch: object | None) -> bool:
        """True when a held event needs an update even if inference is skipped."""
        return self._held_until_ms is not None and (
            wall_ms >= self._held_until_ms or self._clock_changed(wall_ms, stream_ms, clock_epoch)
        )

    def _finish_overdue_camera_segment(self, wall_ms: int, stream_ms: int, motion_ms: int) -> dict[str, Any] | None:
        # The sampler can miss the segment deadline while the alarm and recording continue.
        if self.camera_motion is not True or not self._event_open or self._last_frame_clocks is None:
            return None
        last_wall, last_stream, _ = self._last_frame_clocks
        deadline = self._event_started_ms + self.max_event_ms
        if not last_wall < deadline < wall_ms or stream_ms < last_stream:
            return None
        end_stream = last_stream + (stream_ms - last_stream) * (deadline - last_wall) // (wall_ms - last_wall)
        leave = self._finish_event(deadline, end_stream, observed_durations=True)
        self._reset_tracks_for_new_event(
            self._live_tracks(), set(), b"", wall_ms=wall_ms, stream_ms=stream_ms, motion_ms=motion_ms,
        )
        return leave

    def interrupt_camera_motion(self) -> dict[str, Any] | None:
        """Release sensor control at a media discontinuity; no motion-only end is known."""
        interval = self._camera_interval
        held = self.camera_motion is True and interval is not None and not interval.inherited_smart_event
        self.camera_motion = None
        self._camera_interval = None
        self._last_camera_edge_ms = None
        if held and self._event_open and self._last_frame_clocks is not None:
            wall_ms, stream_ms, _ = self._last_frame_clocks
            return self._finish_event(wall_ms, stream_ms, observed_durations=True)
        return None

    def set_camera_motion(
        self, active: bool | None, *, wall_ms: int, stream_ms: int
    ) -> list[tuple[str, dict[str, Any]]]:
        """Accept a camera alarm edge; None releases control to the ordinary frame tracker.

        Callers serialize this with update() and send the returned messages in order. A camera
        supplies a binary alarm; the publisher selects the controller-enabled basic motion zones.
        A healthy camera keeps its level until a clear or loss of the property.
        """
        interval = self._camera_interval
        if active is not None and (
            wall_ms < 0 or stream_ms < 0
            or (self._last_camera_edge_ms is not None and wall_ms < self._last_camera_edge_ms)
            or (self._camera_epoch_floor is not None
                and (wall_ms < self._camera_epoch_floor[0] or stream_ms < self._camera_epoch_floor[1]))
        ):
            return []
        self._last_camera_edge_ms = None if active is None else wall_ms
        was_active = self.camera_motion is True
        if active is True:
            if interval is not None:
                return []
            prior = []
            if self._held_until_ms is not None:
                # A timely ON takes over an open visit. A hold that already
                # reached its deadline belongs to the preceding visit.
                if wall_ms >= self._held_until_ms:
                    prior.append(("EventSmartDetect", self._close_event(wall_ms=wall_ms, stream_ms=stream_ms)))
                self._held_until_ms = None
            self._camera_interval = _CameraMotionInterval(
                wall_ms, stream_ms, inherited_smart_event=self._event_open, published_smart=self._event_open
            )
            self.camera_motion = True
            return prior

        timely_clear = self.camera_motion is True and active is False
        overdue = self._finish_overdue_camera_segment(wall_ms, stream_ms, wall_ms) if timely_clear else None
        self.camera_motion = active
        self._camera_interval = None
        if overdue is not None:
            return [("EventSmartDetect", overdue)]
        if not was_active or interval is None:
            return []

        if self._event_open:
            # A pre-existing native episode or a lost subscription can continue on live objects.
            if not timely_clear or interval.inherited_smart_event:
                if any(
                    (tr.zones or tr.lines_active or tr.loitering)
                    and wall_ms - tr.last_seen_ms <= self.leave_grace_ms
                    for tr in self._live_tracks()
                ):
                    return []
            if self._last_moving_ms > wall_ms or any(
                tr.last_seen_ms > wall_ms or tr.best_stream_ms > stream_ms
                for tr in self._event_tracks.values()
            ):
                return []  # a delayed edge cannot close a smart event before an observed object
            # A clear ends this episode even if the detector's leave grace has not run yet.
            # Retire only its active tracks. Keep stationary baselines and unrelated geometry.
            retired = self._event_tracks.keys() & self._tracks.keys()
            leave = self._finish_event(wall_ms, stream_ms, observed_durations=True)
            for tid in retired:
                if not self._tracks[tid].stationary:
                    del self._tracks[tid]
            return [("EventSmartDetect", leave)]

        if (
            timely_clear and not interval.published_smart
            and wall_ms > interval.start_wall_ms and stream_ms >= interval.start_stream_ms
        ):
            return [
                ("EventSmartMotion", self._motion_edge("start", interval.start_wall_ms, interval.start_stream_ms)),
                ("EventSmartMotion", self._motion_edge("stop", wall_ms, stream_ms)),
            ]
        return []

    def _motion_edge(self, edge: str, wall_ms: int, stream_ms: int) -> dict[str, Any]:
        return {
            "deviceID": self.device_id,
            "eventId": 0,
            "eventType": "motion",
            "edgeType": edge,
            "clockWall": wall_ms,
            "clockBestWall": wall_ms,
            "clockStream": stream_ms,
            "clockMonotonic": stream_ms,
            "clockBestMonotonic": stream_ms,
            "clockStreamRate": 1000,
            "motionHeatmap": "",
            "motionSnapshot": "",
        }

    def has_active_person(self) -> bool:
        """True while any non-stationary person track is active."""
        return any(
            tr.object_type == "person" and not tr.stationary for tr in self._tracks.values()
        )

    def crop_focus_boxes(
        self, object_types: set[str] | frozenset[str], limit: int,
    ) -> list[tuple[float, float, float, float]]:
        """Boxes of active, non-stationary crop-discovered tracks to keep re-scanning if they pause."""
        if limit <= 0 or not object_types:
            return []
        active = [
            tr for tr in self._tracks.values()
            if tr.from_crop and not tr.stationary and tr.object_type in object_types
        ]
        active.sort(key=lambda tr: (tr.last_seen_ms, tr.confidence), reverse=True)
        return [tr.box_norm for tr in active[:limit]]

    def matches_zone(self, det: Detection) -> bool:
        """True when ``det`` is allowed and falls inside at least one non-excluded zone."""
        return bool(self._matching_zones(det))

    def tracks_detection(self, det: Detection) -> bool:
        """Include candidates used only by a tripwire or loiter rule."""
        return self.matches_zone(det) or self._line_or_loiter_eligible(det)

    def needs_face_scan(self) -> bool:
        """False once every moving person track already holds a sharp, frontal face."""
        persons = [
            tr for tr in self._tracks.values() if tr.object_type == "person" and not tr.stationary
        ]
        if not persons:
            return True  # a person in this frame may not be tracked yet
        return any(
            tr.face is None or tr.face.quality_score < self.face_good_quality for tr in persons
        )

    def _attach_faces(
        self,
        faces: Sequence[DetectedFace],
        matched_tids: set[int],
        *,
        wall_ms: int,
        stream_ms: int,
    ) -> set[int]:
        """Link this frame's faces to the person tracks that unambiguously contain them."""
        updated: set[int] = set()
        persons = [
            tr
            for tid, tr in self._tracks.items()
            if tid in matched_tids and tr.object_type == "person" and not tr.stationary
        ]
        if not persons:
            return updated
        boxes = [(wall_ms, tr.tracker_id, tr.box_1000) for tr in persons]
        by_tid = {tr.tracker_id: tr for tr in persons}
        for face in faces:
            if face.embedding is None:
                continue
            tid = link_person_tracker(face.box_1000(), wall_ms, boxes)
            tr = by_tid.get(tid) if tid is not None else None
            if tr is None:
                continue
            tr.face_seen_ms = wall_ms
            tr.face_box_1000 = face.box_1000()
            if tr.face is None:
                tr.face_tracker_id = self._next_id
                self._next_id += 1
                tr.face_first_ms = wall_ms
            elif face.quality_score <= tr.face.quality_score:
                continue
            if tr.face_best_wall_ms != wall_ms:
                updated.add(tr.tracker_id)
            tr.face = face
            tr.face_best_wall_ms = wall_ms
            tr.face_best_stream_ms = stream_ms
        return updated

    def seed_baseline(self, detections: list[Detection], *, wall_ms: int) -> None:
        """Seed pre-existing objects on startup as stationary so parked cars do not alert on restart."""
        if self._tracks or self._event_open:
            return
        for det in detections:
            zids = self._matching_zones(det)
            if not zids and not self._line_or_loiter_eligible(det):
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(
                tracker_id=tid,
                object_type=det.object_type,
                vehicle_type=det.vehicle_type,
                box_norm=det.box_norm,
                box_1000=det.box_1000,
                confidence=det.confidence,
                first_seen_ms=wall_ms,
                last_seen_ms=wall_ms,
                zones=zids,
                hits=1,
                confirmed=True,
                anchor_box_norm=det.box_norm,
                first_box_norm=det.box_norm,
                last_moved_ms=wall_ms,
                stationary=True,
            )

    def _matching_zones(self, det: Detection) -> list[int]:
        if det.object_type not in self.allowed_types:
            return []
        x, y, w, h = det.box_1000
        cx, cy = x + w * 0.5, y + h * 0.5
        bx, by = cx, min(1000.0, float(y + h))

        for ez in self.exclude_zones:
            if ez.object_types is not None and det.object_type not in ez.object_types:
                continue
            if len(ez.polygon) >= 3 and point_in_polygon(cx, cy, ez.polygon):
                return []

        if self.zones is None:
            return [1]

        matched: list[int] = []
        for z in self.zones:
            if z.object_types is not None and det.object_type not in z.object_types:
                continue
            if len(z.polygon) < 3 or point_in_polygon(cx, cy, z.polygon) or point_in_polygon(bx, by, z.polygon):
                matched.append(z.zone_id)
        return matched

    @staticmethod
    def _anchors(box_norm: tuple[float, float, float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
        """(bottom-center ground anchor, box center) in Protect 0..1000 coordinates."""
        x1, y1, x2, y2 = box_norm
        cx = (x1 + x2) * 500.0
        return (cx, min(1000.0, y2 * 1000.0)), (cx, (y1 + y2) * 500.0)

    def _excluded(self, det: Detection) -> bool:
        x, y, w, h = det.box_1000
        cx, cy = x + w * 0.5, y + h * 0.5
        for ez in self.exclude_zones:
            if ez.object_types is not None and det.object_type not in ez.object_types:
                continue
            if len(ez.polygon) >= 3 and point_in_polygon(cx, cy, ez.polygon):
                return True
        return False

    def _line_or_loiter_eligible(self, det: Detection) -> bool:
        """Detections outside smart zones are still tracked when a tripwire/loiter zone could use them."""
        if not self.lines and not self.loiter_zones:
            return False
        if det.object_type not in self.allowed_types or self._excluded(det):
            return False
        if any(ln.accepts(det.object_type) for ln in self.lines):
            return True
        (bx, by), (cx, cy) = self._anchors(det.box_norm)
        return any(
            z.accepts(det.object_type) and (z.contains(bx, by) or z.contains(cx, cy))
            for z in self.loiter_zones
        )

    def _observe_geometry(self, tr: _Track, wall_ms: int) -> None:
        """Update loiter dwell timers and line-crossing side state from the track's current box."""
        (ax, ay), (cx, cy) = self._anchors(tr.box_norm)

        inside = {
            z.zone_id
            for z in self.loiter_zones
            if z.accepts(tr.object_type) and (z.contains(ax, ay) or z.contains(cx, cy))
        }
        for zid in list(tr.loiter_entered):
            if zid not in inside:
                del tr.loiter_entered[zid]
                tr.loitering.pop(zid, None)
        for zid in inside:
            tr.loiter_entered.setdefault(zid, wall_ms)

        for ln in self.lines:
            if not ln.accepts(tr.object_type):
                continue
            lid = ln.line_id
            dist = ln.signed_distance(ax, ay)
            if abs(dist) < self.line_hysteresis:
                continue  # inside the jitter band: keep the previously committed side
            side = 1 if dist > 0 else -1
            prev = tr.line_side.get(lid)
            if prev is not None and prev != side:
                last_cross = tr.line_last_cross_ms.get(lid)
                if last_cross is not None and wall_ms - last_cross < self.line_cooldown_ms:
                    continue  # bounce right after a crossing: keep committed side, count nothing
                if segments_intersect(tr.line_side_pt[lid], (ax, ay), ln.p1, ln.p2):
                    direction = "A2B" if prev == ln.side_a else "B2A"
                    tr.pending_crossings.append((lid, direction))
                    tr.line_last_cross_ms[lid] = wall_ms
            tr.line_side[lid] = side
            tr.line_side_pt[lid] = (ax, ay)

    def _may_go_stationary(self, tr: _Track, wall_ms: int) -> bool:
        """Stationary suppression waits for longer pauses and for loitering to be reported.

        People and animals that have moved get their type's pause_factor stationary timeouts of
        stillness, so a walker who stops briefly keeps their event. Before every entered loiter zone
        has triggered the track can never go stationary. After the trigger it needs a full
        stationary_timeout of stillness measured from the trigger, so a loitering person stays
        reported while a frozen object (parked car) gets one alert then goes quiet.
        """
        if not tr.loiter_entered:
            pause = prior_for(tr.object_type).pause_factor if tr.has_moved else 1.0
            return wall_ms - tr.last_moved_ms >= pause * self.stationary_timeout_ms
        if any(zid not in tr.loitering for zid in tr.loiter_entered):
            return False
        last_trigger = max(tr.loitering.values())
        return wall_ms - max(tr.last_moved_ms, last_trigger) >= self.stationary_timeout_ms

    def _apply_line_and_loiter_triggers(self, wall_ms: int) -> None:
        lines_by_id = {ln.line_id: ln for ln in self.lines}
        loiter_by_id = {z.zone_id: z for z in self.loiter_zones}
        for tr in self._tracks.values():
            if tr.stationary or not tr.confirmed:
                continue
            level = max(1, min(99, round(tr.confidence * 100)))
            for lid, direction in tr.pending_crossings:
                ln = lines_by_id.get(lid)
                if ln is None or not ln.allows(direction):
                    continue
                idx = 0 if direction == "A2B" else 1
                self._line_counts.setdefault(lid, {}).setdefault(tr.object_type, [0, 0])[idx] += 1
                self._line_deltas.setdefault(lid, {}).setdefault(tr.object_type, [0, 0])[idx] += 1
                self._line_level[lid] = level
                tr.lines_active.add(lid)
                tr.lines_crossed.add(lid)
            tr.pending_crossings.clear()
            if tr.last_seen_ms != wall_ms:
                continue  # only trigger loitering on frames where the object is actually observed inside
            for zid, entered_ms in tr.loiter_entered.items():
                if zid in tr.loitering:
                    continue
                zone = loiter_by_id.get(zid)
                if zone is not None and wall_ms - entered_ms >= zone.trigger_ms_for(tr.object_type):
                    tr.loitering[zid] = wall_ms
                    tr.loiter_hit.add(zid)
                    if not tr.idle_since_ms:
                        tr.idle_since_ms = entered_ms

    def _live_tracks(self) -> list[_Track]:
        return [tr for tr in self._tracks.values() if tr.confirmed and not tr.stationary]

    def _line_loiter_changed(self) -> bool:
        """True when a crossing, loiter trigger, or line/loiter leave must be reported right away."""
        if self._line_deltas:
            return True
        live = self._live_tracks()
        live_lines = {lid for tr in live for lid in tr.lines_active}
        live_loiter = {zid for tr in live for zid in tr.loitering}
        return bool(
            (self._line_open - live_lines)
            or (live_loiter - self._loiter_open)
            or (self._loiter_open - live_loiter)
        )

    def _lines_status(self, *, final: bool) -> dict[str, Any] | None:
        live = self._live_tracks()
        live_lines: dict[int, int] = {}
        for tr in live:
            lvl = max(1, min(99, round(tr.confidence * 100)))
            for lid in tr.lines_active:
                live_lines[lid] = max(live_lines.get(lid, 0), lvl)
        known = {ln.line_id for ln in self.lines}
        ids = (self._line_open | set(live_lines) | set(self._line_deltas)) & known
        out: dict[str, Any] = {}
        for lid in sorted(ids):
            deltas = self._line_deltas.get(lid, {})
            if final:
                status = "leave"
            elif deltas:
                status = "enter"
            elif lid not in live_lines:
                status = "leave"
            else:
                status = "moving"
            level = live_lines.get(lid) or self._line_level.get(lid, 0)
            entry: dict[str, Any] = {"status": status, "level": level}
            for obj_type, (a2b, b2a) in sorted(self._line_counts.get(lid, {}).items()):
                add = deltas.get(obj_type, [0, 0])
                entry[obj_type] = {
                    "crosslineA2B": a2b,
                    "crosslineB2A": b2a,
                    "crosslineA2BAdd": add[0],
                    "crosslineB2AAdd": add[1],
                }
            out[str(lid)] = entry
            if status == "leave":
                self._line_open.discard(lid)
            else:
                self._line_open.add(lid)
        self._line_deltas.clear()
        if final:
            self._line_open.clear()
            for tr in self._tracks.values():
                tr.lines_active.clear()
        return out or None

    def _loiter_zones_status(self, *, final: bool) -> dict[str, Any] | None:
        live: dict[int, int] = {}
        for tr in self._live_tracks():
            lvl = max(1, min(99, round(tr.confidence * 100)))
            for zid in tr.loitering:
                live[zid] = max(live.get(zid, 0), lvl)
        known = {z.zone_id for z in self.loiter_zones}
        out: dict[str, Any] = {}
        for zid in sorted((self._loiter_open | set(live)) & known):
            if final or zid not in live:
                if zid not in self._loiter_open:
                    continue  # never announced: nothing to close
                status = "leave"
                self._loiter_open.discard(zid)
            elif zid in self._loiter_open:
                status = "moving"
            else:
                status = "enter"
                self._loiter_open.add(zid)
            if zid in live:
                self._loiter_level[zid] = live[zid]
            out[str(zid)] = {"status": status, "level": live.get(zid) or self._loiter_level.get(zid, 0)}
        if final:
            self._loiter_open.clear()
        return out or None

    def _desc_zones(self, tr: _Track) -> list[int]:
        if tr.zones:
            return list(tr.zones)
        # Line/loiter-only tracks sit outside every smart zone; never attribute them to zone 1.
        return [1] if self.zones is None else []

    def _motion_cost(self, tr: _Track, det: Detection, motion_ms: int) -> float | None:
        if tr.stationary:
            # Parked objects keep their place: match on overlap with the latest or anchored box.
            overlap = max(_iou_norm(tr.box_norm, det.box_norm), _iou_norm(tr.anchor_box_norm, det.box_norm))
            return MATCH_GATE * (1.0 - overlap) / 0.75 if overlap > 0.25 else None
        assert tr.motion is not None
        if tr.missed_frames and tr.motion.has_left_frame(motion_ms, tr.box_norm):
            return None  # it walked or drove out of view; a later arrival is someone else
        return tr.motion.match_cost(det.box_norm, motion_ms)

    def _kinematics(self, object_type: str, box: tuple[float, float, float, float], t_ms: int) -> Kinematics:
        return Kinematics(box, t_ms, prior_for(object_type), self.frame_aspect)

    def _associate(self, filtered: list[tuple[Detection, list[int]]], motion_ms: int) -> dict[int, int]:
        """Assign detections to same-type tracks at the lowest total distance from where each was expected."""
        costs: dict[tuple[int, int], float] = {}
        for index, (det, _) in enumerate(filtered):
            for tid, tr in self._tracks.items():
                if tr.object_type == det.object_type and (cost := self._motion_cost(tr, det, motion_ms)) is not None:
                    costs[index, tid] = cost
        matches = min_cost_matching(costs)
        # Second pass: a fast crop-tracked mover (e.g. a darting animal) can stop abruptly right
        # where it was last seen, falling outside its constant-velocity prediction. Only pair
        # still-unmatched detections and active tracks so valid Kalman predictions always win.
        matched_tids = set(matches.values())
        fallback: dict[tuple[int, int], float] = {}
        for index, (det, _) in enumerate(filtered):
            if index in matches:
                continue
            for tid, tr in self._tracks.items():
                if (
                    tid in matched_tids
                    or tr.object_type != det.object_type
                    or tr.stationary
                    or tr.missed_frames
                    or not (tr.from_crop or det.from_crop)
                ):
                    continue
                overlap = _iou_norm(tr.box_norm, det.box_norm)
                if overlap >= 0.5:
                    fallback[index, tid] = MATCH_GATE * (1.0 - overlap)
        if fallback:
            matches.update(min_cost_matching(fallback))
        return matches

    def _track_appearance(self, tr: _Track) -> np.ndarray | None:
        if tr.appearance_wall_ms != tr.best_wall_ms:
            tr.appearance_wall_ms = tr.best_wall_ms
            rgb = _decode_rgb(tr.best_frame_bytes)
            sig = None if rgb is None else appearance_signature(rgb, tr.best_box_norm, tr.object_type)
            if sig is not None:
                tr.appearance = sig
        return tr.appearance

    def _similarity(self, a: _Track, b: _Track) -> float | None:
        """How alike two tracks look at their best frames, or None when either cannot be sampled."""
        sig_a, sig_b = self._track_appearance(a), self._track_appearance(b)
        return None if sig_a is None or sig_b is None else appearance_similarity(sig_a, sig_b)

    def _returns_where_it_left(self, tr: _Track, box: tuple[float, float, float, float]) -> bool:
        """Whether ``box`` is at the spot ``tr`` was last seen, or comes in through the edge it left by."""
        lx, ly, lsize = box_geometry(tr.box_norm, self.frame_aspect)
        ax, ay, asize = box_geometry(box, self.frame_aspect)
        if math.hypot(ax - lx, ay - ly) <= 1.5 * max(lsize, asize):
            return True
        exits = _frame_edges(tr.box_norm)
        if tr.motion is not None:
            exits |= _frame_edges(tr.motion.heading_box(tr.box_norm))
        return bool(exits & _frame_edges(box))

    def _reattach(
        self,
        filtered: list[tuple[Detection, list[int]]],
        matches: dict[int, int],
        frame_bytes: bytes,
        wall_ms: int,
        box_motion_fn: Callable[[tuple[float, float, float, float]], bool] | None,
    ) -> set[int]:
        """Restore returning IDs and return indexes of arrivals still under review."""
        waiting: set[int] = set()
        if not (filtered and self.reentry_ms and self._event_open):
            return waiting
        holding = self._held_until_ms is not None
        departed = {tr.tracker_id: tr for tr in self._departed() if wall_ms - tr.last_seen_ms <= self.reentry_ms}
        types = {tr.object_type for tr in departed.values()}
        arrivals = []
        for index, (det, _) in enumerate(filtered):
            if det.object_type not in types:
                continue
            arrival = self._tracks[matches[index]] if index in matches else None
            if arrival is not None and (
                not holding or arrival.stationary or arrival.tracker_id in self._event_tracks
                or (arrival.confirmed and not arrival.reentry_pending)
            ):
                continue
            if box_motion_fn is None or box_motion_fn(det.box_norm):
                arrivals.append((index, det, arrival))
        rgb = _decode_rgb(frame_bytes) if arrivals else None
        if rgb is None:
            return waiting
        costs: dict[tuple[int, int], float] = {}
        for index, det, arrival in arrivals:
            first_box = det.box_norm if arrival is None else arrival.first_box_norm
            first_seen_ms = wall_ms if arrival is None else arrival.first_seen_ms
            x1, y1, x2, y2 = first_box
            review = (
                holding and det.object_type == "person"
                and wall_ms - first_seen_ms < _REENTRY_REVIEW_MS
            )
            clipped = min(x1, y1, 1 - x2, 1 - y2) <= _FRAME_BORDER
            seen = appearance_signature(rgb, det.box_norm, det.object_type)
            for tid, tr in departed.items():
                if tr.object_type != det.object_type or first_seen_ms <= tr.last_seen_ms:
                    continue  # the visits must not overlap
                same_origin = self._returns_where_it_left(tr, first_box)
                if not same_origin and (arrival is None or not self._returns_where_it_left(tr, det.box_norm)):
                    continue
                known = self._track_appearance(tr)
                if known is None:
                    continue
                similarity = appearance_similarity(seen, known) if seen is not None else 0.0
                if review and same_origin and (
                    clipped or (arrival is not None and arrival.reentry_pending)
                    or (similarity >= _DIFFERENT_APPEARANCE and _frame_edges(first_box))
                ):
                    # Motion gating can skip the clipped sample. In that case, review a near-edge
                    # arrival only when its appearance is still ambiguous.
                    waiting.add(index)
                if similarity >= _SAME_APPEARANCE:
                    costs[index, tid] = MATCH_GATE * (1.0 - similarity)
        for index, tid in min_cost_matching(costs).items():
            provisional = self._tracks.pop(matches[index]) if index in matches else None
            tr = departed[tid]
            # The unseen path cannot count toward line crossings or dwell, and its old velocity is stale.
            tr.reset_geometry(keep_event_history=True)
            if provisional is not None:
                tr.line_side = provisional.line_side
                tr.line_side_pt = provisional.line_side_pt
                tr.line_last_cross_ms = provisional.line_last_cross_ms
                tr.pending_crossings = provisional.pending_crossings
                tr.loiter_entered = provisional.loiter_entered
            tr.motion = None
            tr.last_moved_ms = wall_ms
            self._tracks[tid] = tr
            matches[index] = tid
            waiting.discard(index)
        return waiting

    def _hold_for_return(self, wall_ms: int) -> bool:
        """Keep an emptied event open while a departed object may still come back, when reentry is on."""
        if (
            not self.reentry_ms
            or self._line_open
            or self._loiter_open
            or wall_ms - self._event_started_ms >= self.max_event_ms
        ):
            return False  # an alarm still closes on ordinary expiry, and long events still close promptly
        last_departure = max((tr.last_seen_ms for tr in self._departed()), default=None)
        if last_departure is None:
            return False
        deadline = min(last_departure + self.reentry_ms, self._event_started_ms + self.max_event_ms)
        if wall_ms >= deadline:
            return False
        self._held_until_ms = deadline
        return True

    def _departed(self) -> list[_Track]:
        """Objects of the open event that have left view (expired rather than parked)."""
        # Skip the stale key a stationary wake leaves behind under the object's old tracker ID.
        return [
            tr
            for tid, tr in self._event_tracks.items()
            if tid == tr.tracker_id and tid not in self._tracks and not tr.stationary
        ]

    def update(
        self,
        detections: list[Detection],
        frame_bytes: bytes,
        *,
        wall_ms: int,
        stream_ms: int,
        clock_epoch: object | None = None,
        frame_timeline_ms: int | None = None,
        box_motion_fn: Callable[[tuple[float, float, float, float]], bool] | None = None,
        box_foreground_fn: Callable[[tuple[float, float, float, float]], bool] | None = None,
        faces: Sequence[DetectedFace] | None = None,
        camera_source: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Process one frame's detections; returns 0..2 EventSmartDetect payload dicts.

        ``faces`` (optional) are native Protect face observations for this same frame; each is
        linked to the person track containing it and reported as an ``objectType: "face"`` track.
        The analyzer supplies ``camera_source`` because an alarm-controlled stream can temporarily
        have an unknown alarm level after its recording clock resets.
        """
        events: list[dict[str, Any]] = []
        if camera_source is None:
            camera_source = self.camera_motion is not None
        previous_wall_ms, previous_stream_ms, _ = self._last_frame_clocks or (wall_ms, stream_ms, clock_epoch)
        if self._clock_changed(wall_ms, stream_ms, clock_epoch):
            # Finish the old event in its own clock domain before tracking this frame.
            interrupted = self.interrupt_camera_motion()
            if interrupted is not None:
                events.append(interrupted)
            self._camera_epoch_floor = (wall_ms, stream_ms)
            if self._event_open:
                events.append(self._close_event(wall_ms=previous_wall_ms, stream_ms=previous_stream_ms))
            else:
                self._held_until_ms = None
                self._event_tracks.clear()
            elapsed_ms = 0
            if frame_timeline_ms is not None and self._last_frame_timeline_ms is not None:
                elapsed_ms = max(0, frame_timeline_ms - self._last_frame_timeline_ms)
            clock_offset_ms = wall_ms - previous_wall_ms - elapsed_ms
            for track in self._tracks.values():
                track.rebase_after_clock_change(wall_ms, clock_offset_ms, motion_ms=frame_timeline_ms)
                if camera_source:
                    track.needs_fresh_sighting = True
        else:
            wall_ms = max(wall_ms, previous_wall_ms)
            stream_ms = max(stream_ms, previous_stream_ms)
            overdue = self._finish_overdue_camera_segment(
                wall_ms, stream_ms, wall_ms if frame_timeline_ms is None else frame_timeline_ms,
            )
            if overdue is not None:
                events.append(overdue)
        self._last_frame_clocks = wall_ms, stream_ms, clock_epoch
        self._last_frame_timeline_ms = frame_timeline_ms
        motion_ms = frame_timeline_ms if frame_timeline_ms is not None else wall_ms

        if self._held_until_ms is not None and wall_ms >= self._held_until_ms:
            # A new sighting at or after the deadline belongs to the next event.
            events.append(self._close_event(wall_ms=wall_ms, stream_ms=stream_ms))

        was_camera_motion = self.camera_motion is True
        filtered: list[tuple[Detection, list[int]]] = []
        for d in detections:
            zids = self._matching_zones(d)
            if zids or self._line_or_loiter_eligible(d):
                filtered.append((d, zids))
        matched_tids: set[int] = set()
        best_updated: set[int] = set()
        matches = self._associate(filtered, motion_ms)
        waiting = self._reattach(filtered, matches, frame_bytes, wall_ms, box_motion_fn)

        for index, (det, zids) in enumerate(filtered):
            exempt = det.object_type == "package" or det.plate is not None
            best_tid = matches.get(index)

            if best_tid is not None:
                tr = self._tracks[best_tid]
                if tr.needs_fresh_sighting:
                    tr.needs_fresh_sighting = False
                    if tr.confirmed and not tr.stationary:
                        tr.first_seen_ms, tr.first_motion_ms = wall_ms, motion_ms
                        tr.first_box_norm = det.box_norm
                iou_anchor = _iou_norm(tr.anchor_box_norm, det.box_norm)
                shift_anchor = _box_center_shift(tr.anchor_box_norm, det.box_norm)
                resize_only = tr.object_type == "vehicle" and _vehicle_resized_in_place(
                    tr.anchor_box_norm, det.box_norm
                )
                waking = False
                if tr.stationary:
                    clip_moving = (
                        not det.clip_verified
                        or exempt
                        or box_motion_fn is None
                        or box_motion_fn(det.box_norm)
                    )
                    if clip_moving and not resize_only and (
                        iou_anchor < self.wake_iou or shift_anchor >= self.wake_shift
                    ):
                        tr.wake_hits += 1
                        waking = tr.wake_hits >= 2 or (
                            not det.clip_verified and (iou_anchor < 0.45 or shift_anchor >= 0.12)
                        )
                    else:
                        tr.wake_hits = 0
                    if waking and was_camera_motion and self._event_tracks.get(best_tid) is tr:
                        # Freeze the old fragment at its last actual sighting, just before rekeying.
                        self._event_tracks[best_tid] = deepcopy(tr)
                elif tr.motion is None or tr.motion.match_cost(det.box_norm, motion_ms) is None:
                    # Just reattached or stopped abruptly after a fast move: reset stale velocity.
                    tr.motion = self._kinematics(tr.object_type, det.box_norm, motion_ms)
                else:
                    tr.motion.correct(det.box_norm, motion_ms)
                tr.box_norm = det.box_norm
                tr.box_1000 = det.box_1000
                tr.confidence = det.confidence
                tr.last_seen_ms = wall_ms
                tr.zones = zids
                tr.hits += 1
                tr.missed_frames = 0
                was_pending = tr.reentry_pending
                tr.reentry_pending = index in waiting
                if det.vehicle_type:
                    tr.vehicle_type = det.vehicle_type

                was_from_crop = tr.from_crop
                tr.from_crop = det.from_crop
                if det.plate is not None:
                    self.set_plate(best_tid, det.plate.text, det.plate.confidence, det.plate.candidates)

                if tr.stationary:
                    if waking:
                        # Stationary object started moving -> promote to fresh active track
                        del self._tracks[best_tid]
                        new_tid = self._next_id
                        self._next_id += 1
                        tr.tracker_id = new_tid
                        tr.stationary = False
                        tr.wake_hits = 0
                        tr.confirmed = True
                        tr.first_seen_ms = wall_ms
                        tr.first_box_norm = det.box_norm
                        tr.first_motion_ms = motion_ms
                        tr.last_moved_ms = wall_ms
                        tr.has_moved = False
                        tr.motion = self._kinematics(tr.object_type, det.box_norm, motion_ms)
                        tr.anchor_box_norm = det.box_norm
                        tr.capture_best(frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms)
                        tr.reset_geometry()
                        tr.reset_face()
                        self._observe_geometry(tr, wall_ms)
                        self._tracks[new_tid] = tr
                        matched_tids.add(new_tid)
                        continue
                    matched_tids.add(best_tid)
                    continue

                self._observe_geometry(tr, wall_ms)
                moved = not resize_only and (
                    iou_anchor < self.stationary_iou or shift_anchor >= self.stationary_shift
                )
                anchor_locked = False
                if not tr.confirmed:
                    has_fg = (
                        exempt
                        or box_foreground_fn is None
                        or box_foreground_fn(det.box_norm)
                    )
                    has_motion = exempt or box_motion_fn is None or box_motion_fn(det.box_norm)
                    # A small object first spotted moving in a YOLOX crop can pause before frame 2
                    # confirms it; CLIP-only blob spots do not localize shapes and must show motion.
                    if not has_motion and not (
                        was_from_crop and det.from_crop and not det.clip_verified and has_fg
                    ):
                        del self._tracks[best_tid]
                        continue
                    clear_move = not resize_only and (iou_anchor < 0.65 or shift_anchor >= self.wake_shift)
                    if not has_fg and not clear_move:
                        # Interior still matches the static background and the box has not
                        # translated (e.g. spiderweb, foliage, or codec glitch over a fixed patch).
                        tr.hits = 0
                        anchor_locked = True
                    else:
                        if not has_fg:
                            # Clear translation proves at least two distinct positions (anchor -> now).
                            tr.hits = max(tr.hits, 2)
                        required_hits = self.confirm_hits
                        if det.object_type == "person" and not moved and not tr.pending_crossings:
                            # Two brief classifications of a fixed patch can coincide with IR noise.
                            required_hits = max(3, required_hits)
                        if (
                            exempt
                            or tr.hits >= required_hits
                            or det.confidence >= self.instant_confirm_conf
                        ):
                            tr.confirmed = True

                if moved and not anchor_locked:
                    tr.anchor_box_norm = det.box_norm
                    tr.last_moved_ms = wall_ms
                    tr.has_moved = True
                elif (
                    tr.confirmed
                    and not (was_pending or tr.reentry_pending)
                    and self.stationary_timeout_ms > 0
                    and (wall_ms - tr.last_moved_ms) >= self.stationary_timeout_ms
                    and self._may_go_stationary(tr, wall_ms)
                ):
                    tr.stationary = True
                    tr.wake_hits = 0
                    tr.loiter_entered.clear()
                    tr.loitering.clear()
                    tr.lines_active.clear()
                    tr.pending_crossings.clear()

                if not tr.stationary and (
                    (moved and det.confidence >= tr.best_conf)
                    or det.confidence >= tr.best_conf + 0.01
                ):
                    if tr.best_wall_ms != wall_ms:
                        best_updated.add(best_tid)
                    tr.capture_best(frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms)
                matched_tids.add(best_tid)
            else:
                if (
                    not exempt
                    and box_motion_fn is not None
                    and not box_motion_fn(det.box_norm)
                ):
                    # Ignore static background false positives that show no local pixel motion
                    continue
                has_fg = exempt or box_foreground_fn is None or box_foreground_fn(det.box_norm)
                tid = self._next_id
                self._next_id += 1
                confirmed = exempt or (
                    has_fg
                    and (det.confidence >= self.instant_confirm_conf or self.confirm_hits <= 1)
                )
                tr = _Track(
                    tracker_id=tid,
                    object_type=det.object_type,
                    vehicle_type=det.vehicle_type,
                    box_norm=det.box_norm,
                    box_1000=det.box_1000,
                    confidence=det.confidence,
                    first_seen_ms=wall_ms,
                    last_seen_ms=wall_ms,
                    zones=zids,
                    hits=1 if has_fg else 0,
                    confirmed=confirmed,
                    best_conf=det.confidence,
                    best_wall_ms=wall_ms,
                    best_stream_ms=stream_ms,
                    best_box_norm=det.box_norm,
                    best_box_1000=det.box_1000,
                    best_frame_bytes=frame_bytes,
                    anchor_box_norm=det.box_norm,
                    last_moved_ms=wall_ms,
                    first_box_norm=det.box_norm,
                    first_motion_ms=motion_ms,
                    reentry_pending=index in waiting,
                    motion=self._kinematics(det.object_type, det.box_norm, motion_ms),
                    from_crop=det.from_crop,
                )
                self._tracks[tid] = tr
                if det.plate is not None:
                    self.set_plate(tid, det.plate.text, det.plate.confidence, det.plate.candidates)
                self._observe_geometry(tr, wall_ms)
                matched_tids.add(tid)

        # Expire stale tracks (keep stationary parked tracks across brief occlusions/sleeps)
        expired: list[int] = []
        for tid, tr in self._tracks.items():
            if tid in matched_tids:
                continue
            # Release a confirmed arrival if we ran out of observations to compare.
            tr.reentry_pending = False
            tr.missed_frames += 1
            if tr.stationary:
                if (
                    tr.missed_frames >= self.stationary_expire_frames
                    and (wall_ms - tr.last_seen_ms) > self.stationary_expire_ms
                ):
                    expired.append(tid)
            # Tentative hits must be consecutive; only confirmed tracks get occlusion grace.
            elif not tr.confirmed or wall_ms - tr.last_seen_ms > self.leave_grace_ms:
                expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        if faces:
            best_updated.update(self._attach_faces(faces, matched_tids, wall_ms=wall_ms, stream_ms=stream_ms))

        if self._held_until_ms is not None:
            live = [tr for tr in self._live_tracks() if not tr.reentry_pending]
            arrived = any(
                self._event_tracks.get(tr.tracker_id) is not tr
                and (tr.zones or tr.pending_crossings or tr.loiter_entered)
                for tr in live
            )
            if arrived:
                # Close the earlier visit before a new arrival can contribute line or loiter triggers.
                closed = {id(tr) for tr in self._event_tracks.values()}
                events.append(self._close_event(wall_ms=wall_ms, stream_ms=stream_ms))
                surviving = [tr for tr in self._tracks.values() if id(tr) in closed]
                self._reset_tracks_for_new_event(
                    surviving, matched_tids, frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms, motion_ms=motion_ms,
                )
            elif live:
                self._held_until_ms = None  # a departed object came back
            else:
                return events  # still waiting; publish no boxes for the empty scene

        self._apply_line_and_loiter_triggers(wall_ms)
        urgent = self._line_loiter_changed()

        # Tracks outside every smart zone only drive events while crossing a line or loitering
        confirmed_active = [
            tr for tr in self._live_tracks()
            if not tr.needs_fresh_sighting and (tr.zones or tr.lines_active or tr.loitering)
        ]
        for tr in confirmed_active:
            if tr.tracker_id not in self._event_tracks and tr.tracker_id in matched_tids:
                if self.reentry_ms and tr.best_wall_ms != wall_ms and tr.best_frame_bytes:
                    # Cache a usable color signature from the earlier frame before re-anchoring
                    # in case the confirming frame is monochrome or too small to sample.
                    self._track_appearance(tr)
                # Re-anchor best_wall_ms on first publish in this event so clockBestWall matches
                # an enter/moving descriptor timestamp in Protect's smartDetectTracks.
                tr.capture_best(frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms)
            self._event_tracks[tr.tracker_id] = tr

        if self._event_open and self.camera_motion is not True and not confirmed_active and self._hold_for_return(wall_ms):
            return events
        # Force-close very long events so Protect + AI Key caption them promptly
        if self._event_open and (
            wall_ms - self._event_started_ms >= self.max_event_ms
            or (not confirmed_active and self.camera_motion is not True)
        ):
            events.append(self._finish_event(wall_ms, stream_ms, observed_durations=was_camera_motion))
            # Leave closed every line; zone-less survivors only continue if still loitering
            survivors = [tr for tr in confirmed_active if tr.zones or tr.loitering]
            if not survivors:
                return events
            # Reset best-snapshot state on surviving tracks so the new event never reuses old snapshots
            self._reset_tracks_for_new_event(
                survivors, matched_tids, frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms, motion_ms=motion_ms,
            )
            confirmed_active = [tr for tr in survivors if not tr.needs_fresh_sighting]
            for tr in confirmed_active:
                self._event_tracks[tr.tracker_id] = tr

        if confirmed_active and not self._event_open:
            self._event_open = True
            enter = self._build_payload("enter", confirmed_active, wall_ms=wall_ms, stream_ms=stream_ms)
            interval = self._camera_interval
            if self.camera_motion is True and interval is not None:
                # A line crossing/loiter trigger also uses this packet's clock. Keep its real time.
                if (
                    not interval.published_smart and not enter["linesStatus"] and not enter["loiterZonesStatus"]
                    and 0 <= wall_ms - interval.start_wall_ms < self.max_event_ms and interval.start_stream_ms <= stream_ms
                ):
                    enter["clockWall"] = interval.start_wall_ms
                    enter["clockStream"] = interval.start_stream_ms
                interval.published_smart = True
                interval.inherited_smart_event = False
            self._event_started_ms = enter["clockWall"]
            events.append(enter)
        elif self._event_open:
            moving = confirmed_active
            if self.camera_motion is True:
                moving = [tr for tr in moving if tr.tracker_id in matched_tids]
            if (
                urgent
                or (moving and wall_ms - self._last_moving_ms >= self.moving_interval_ms)
                or any(
                    self._published_boxes.get(tr.tracker_id) != tr.box_1000
                    or tr.tracker_id in best_updated
                    or self._published_boxes.get(tr.face_tracker_id, tr.face_box_1000) != tr.face_box_1000
                    for tr in moving
                    if tr.tracker_id in matched_tids
                )
            ):
                events.append(self._build_payload("moving", moving, wall_ms=wall_ms, stream_ms=stream_ms))

        return events

    def _finish_event(
        self, wall_ms: int, stream_ms: int, *, observed_durations: bool
    ) -> dict[str, Any]:
        leave = self._close_event(wall_ms=wall_ms, stream_ms=stream_ms, observed_durations=observed_durations)
        for tr in self._tracks.values():
            # Per-event descriptor history restarts; an ongoing loiter can continue in the next event.
            tr.lines_crossed.clear()
            tr.loiter_hit = set(tr.loitering)
        return leave

    def _descriptor(self, tr: _Track, wall_ms: int, *, use_best: bool = False) -> dict[str, Any]:
        conf_val = tr.best_conf if (use_best and tr.best_conf > 0) else tr.confidence
        box_1000 = tr.best_box_1000 if (use_best and tr.best_conf > 0) else tr.box_1000
        ts_val = tr.best_wall_ms if (use_best and tr.best_wall_ms > 0) else wall_ms
        conf_int = max(1, min(99, round(conf_val * 100)))
        attrs: dict[str, Any] = {"color": None, "faceMask": None, "vehicleType": None}
        if tr.color is not None:
            name, confidence = tr.color
            attrs["color"] = {"confidence": confidence, "val": name}
        if tr.object_type == "vehicle" and tr.vehicle_type:
            attrs["vehicleType"] = {"confidence": conf_int, "val": tr.vehicle_type}
        if use_best:
            line_ids = sorted(tr.lines_crossed)
            loiter_ids = sorted(tr.loiter_hit)
            idle_since = tr.idle_since_ms
        else:
            line_ids = sorted(tr.lines_active)
            loiter_ids = sorted(tr.loitering)
            idle_since = min((tr.loiter_entered[z] for z in tr.loitering if z in tr.loiter_entered), default=0)
        return {
            "attributes": attrs,
            "confidenceLevel": conf_int,
            "coord": [int(v) for v in box_1000],
            "coord3d": [-1, -1],
            "depth": None,
            "duration": max(500, wall_ms - tr.first_seen_ms),
            "firstShownTimeMs": tr.first_seen_ms,
            "idleSinceTimeMs": idle_since,
            "intelligenceZones": [],
            "licensePlate": None,
            "lines": line_ids,
            "loiterZones": loiter_ids,
            "matchedId": None,
            "name": self._plate_for(tr),
            "objectType": tr.object_type,
            "speed": None,
            "stationary": False,
            "timestamp": ts_val,
            "trackerID": int(tr.tracker_id),
            "zones": self._desc_zones(tr),
        }

    def _face_descriptor(self, tr: _Track, wall_ms: int, *, use_best: bool = False) -> dict[str, Any] | None:
        """``objectType: "face"`` descriptor for the face linked to person track ``tr``."""
        face = tr.face
        if face is None or not tr.face_tracker_id:
            return None
        if not use_best and wall_ms - tr.face_seen_ms > self.leave_grace_ms:
            return None  # face no longer visible; the person descriptor carries on alone
        box = face.box_1000() if use_best else tr.face_box_1000
        conf_int = max(1, min(99, round(face.score * 100)))
        return {
            "attributes": {"color": None, "faceMask": face_mask(face.score), "vehicleType": None},
            "confidenceLevel": conf_int,
            "coord": [int(v) for v in box],
            "coord3d": [-1, -1],
            "depth": None,
            "duration": max(500, wall_ms - tr.face_first_ms),
            "firstShownTimeMs": tr.face_first_ms,
            "idleSinceTimeMs": 0,
            "intelligenceZones": [],
            "licensePlate": None,
            "lines": [],
            "loiterZones": [],
            "matchedId": None,
            "name": "",
            "objectType": "face",
            "speed": None,
            "stationary": False,
            "timestamp": tr.face_best_wall_ms if use_best else wall_ms,
            "trackerID": int(tr.face_tracker_id),
            "zones": self._desc_zones(tr),
        }

    def _descriptors(
        self, tracks: list[_Track], wall_ms: int, *, use_best: bool = False, observed_durations: bool = False
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # Several tracks commonly share the same best JPEG. Decode it once per payload
        # and cache only the small classification result between events.
        decoded_frame = None
        rgb = None
        for tr in tracks:
            if tr.object_type in {"vehicle", "person"} and tr.color_wall_ms != tr.best_wall_ms:
                tr.color_wall_ms = tr.best_wall_ms
                tr.color = None
                if decoded_frame is not tr.best_frame_bytes:
                    decoded_frame = tr.best_frame_bytes
                    rgb = _decode_rgb(decoded_frame)
                if rgb is not None:
                    classify = classify_vehicle_color if tr.object_type == "vehicle" else classify_person_color
                    tr.color = classify(rgb, tr.best_box_norm)
            out.append(self._descriptor(tr, tr.last_seen_ms if observed_durations else wall_ms, use_best=use_best))
            face_desc = self._face_descriptor(tr, tr.face_seen_ms if observed_durations else wall_ms, use_best=use_best)
            if face_desc is not None:
                out.append(face_desc)
        return out

    def _zones_status(self, tracks: list[_Track], edge_type: str, *, use_best: bool = False) -> dict[str, Any]:
        per_zone: dict[int, int] = {}
        for tr in tracks:
            lvl = max(1, min(99, round((tr.best_conf if use_best else tr.confidence) * 100)))
            for zid in self._desc_zones(tr):
                if lvl > per_zone.get(zid, 0):
                    per_zone[zid] = lvl
        if not per_zone:
            if any(not tr.zones for tr in tracks):
                return {}  # line/loiter-only event: report no smart zone activity
            per_zone[1] = 0
        return {str(zid): {"level": lvl, "status": edge_type} for zid, lvl in sorted(per_zone.items())}

    def _track_attributes(self, tr: _Track, confidence: int) -> dict[str, Any]:
        return {
            "objectType": tr.object_type,
            "confidence": confidence,
            "zone": self._desc_zones(tr),
            "trackerId": int(tr.tracker_id),
        }

    def _build_payload(
        self,
        edge_type: str,
        tracks: list[_Track],
        *,
        wall_ms: int,
        stream_ms: int,
    ) -> dict[str, Any]:
        descriptors = self._descriptors(tracks, wall_ms)
        self._published_boxes = {desc["trackerID"]: tuple(desc["coord"]) for desc in descriptors}
        self._last_moving_ms = wall_ms
        snaps: list[dict[str, Any]] = []
        attr_map: dict[str, dict[str, Any]] = {}
        # Protect runs face alarm matching on live payloads. Publish once per face track.
        for tr in tracks:
            face_id = tr.face_tracker_id
            if not face_id or face_id in self._published_face_ids:
                continue
            person_entry = self._track_attributes(tr, max(1, min(99, round(tr.confidence * 100))))
            if self._add_face_entries(tr, person_entry, snaps, attr_map):
                attr_map[str(tr.tracker_id)] = person_entry
                self._published_face_ids.add(face_id)

        return {
            "deviceID": self.device_id,
            "clockWall": wall_ms,
            "clockStream": stream_ms,
            "clockStreamRate": 1000,
            "edgeType": edge_type,
            "descriptors": descriptors,
            "zonesStatus": self._zones_status(tracks, edge_type) if tracks else {},
            "linesStatus": self._lines_status(final=False),
            "loiterZonesStatus": self._loiter_zones_status(final=False),
            "intelligenceZonesStatus": None,
            "tamperStatus": None,
            "smartDetectSnapshots": snaps or None,
            "smartDetectSnapshotFullFoV": "",
            "trackerIDAttrMap": attr_map or None,
        }

    def _continues(self, earlier: _Track, later: _Track) -> bool:
        """Whether ``later`` is plausibly ``earlier`` seen again after the tracker lost it."""
        if earlier.object_type != later.object_type or earlier.last_seen_ms >= later.first_seen_ms:
            return False  # different kinds of object, or both in view at once
        gap_ms = later.first_seen_ms - earlier.last_seen_ms
        if gap_ms > max(_STITCH_GAP_MS, self.reentry_ms):
            return False
        # Geometry first: colors need the best frames decoded.
        if gap_ms > _STITCH_GAP_MS:
            # A longer absence needs a return where the object left, in the same colors.
            if not self._returns_where_it_left(earlier, later.first_box_norm):
                return False
            return (self._similarity(earlier, later) or 0.0) >= _SAME_APPEARANCE
        motion = earlier.motion
        if motion is None or motion.has_left_frame(later.first_motion_ms, earlier.box_norm):
            return False  # it left view; a later arrival is someone else
        # The later track must start next to where the earlier one was last seen or was heading.
        lx, ly, lsize = box_geometry(later.first_box_norm, self.frame_aspect)
        ex, ey = motion.predicted_center(later.first_motion_ms)
        (px, *_), (py, *_) = motion.axes
        motion_gap_ms = max(0, later.first_motion_ms - motion.t_ms)
        reach = (motion.prior.speed * motion_gap_ms / 1000 + 1.0) * math.sqrt(motion.size * lsize)
        distance = min(math.hypot(lx - ex, ly - ey), math.hypot(lx - px, ly - py))
        if not (0.4 <= lsize / motion.size <= 2.5 and distance <= reach):
            return False
        similarity = self._similarity(earlier, later)
        return similarity is None or similarity >= _DIFFERENT_APPEARANCE

    def _leave_tracks(self) -> list[_Track]:
        """This event's objects for the leave payload, with each object's fragments merged into one.

        The merged entry keeps the best snapshot and every fragment's line, loiter, plate and face history.
        """
        tracks = sorted(
            {id(tr): tr for tr in self._event_tracks.values()}.values(),
            key=lambda tr: (tr.first_seen_ms, tr.tracker_id),
        )
        chains: list[list[_Track]] = []
        for tr in tracks:
            # Continue the candidate chain whose last fragment was seen most recently.
            candidates = [chain for chain in chains if self._continues(chain[-1], tr)]
            if candidates:
                max(candidates, key=lambda chain: chain[-1].last_seen_ms).append(tr)
            else:
                chains.append([tr])
        merged = []
        for chain in chains:
            best = max(chain, key=lambda tr: (bool(tr.best_frame_bytes), tr.best_conf))
            if len(chain) > 1:
                faced = max(chain, key=lambda tr: tr.face.quality_score if tr.face is not None else -1)
                plated = max(chain, key=lambda tr: (bool(tr.plate_text), tr.plate_conf))
                best = replace(
                    best,
                    first_seen_ms=min(tr.first_seen_ms for tr in chain),
                    lines_crossed=set().union(*(tr.lines_crossed for tr in chain)),
                    loiter_hit=set().union(*(tr.loiter_hit for tr in chain)),
                    plate_text=plated.plate_text,
                    plate_conf=plated.plate_conf,
                    plate_candidates=list(plated.plate_candidates),
                    **{name: getattr(faced, name) for name in _FACE_FIELDS},
                )
            merged.append(best)
        return merged

    def _reset_tracks_for_new_event(
        self,
        tracks: list[_Track],
        matched_tids: set[int],
        frame_bytes: bytes,
        *,
        wall_ms: int,
        stream_ms: int,
        motion_ms: int,
    ) -> None:
        """Reset per-event history and best-snapshot state on tracks carrying into a new event."""
        for tr in tracks:
            tr.first_seen_ms = wall_ms
            tr.first_box_norm = tr.box_norm
            tr.first_motion_ms = motion_ms
            tr.lines_crossed.clear()
            tr.loiter_hit = set(tr.loitering)
            tr.reset_face()  # a new event publishes a fresh face track
            if tr.tracker_id in matched_tids:
                tr.capture_best(frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms)
            else:
                if self.camera_motion is True:
                    tr.needs_fresh_sighting = True
                tr.best_conf = 0.0
                tr.best_wall_ms = wall_ms
                tr.best_stream_ms = stream_ms
                tr.best_frame_bytes = b""

    def _close_event(
        self, *, wall_ms: int, stream_ms: int, observed_durations: bool = False
    ) -> dict[str, Any]:
        """Build the leave payload and reset per-event open/hold state."""
        payload = self._build_leave_payload(wall_ms=wall_ms, stream_ms=stream_ms, observed_durations=observed_durations)
        self._event_open = False
        self._held_until_ms = None
        self._event_tracks.clear()
        self._published_boxes.clear()
        self._published_face_ids.clear()
        return payload

    def _build_leave_payload(
        self, *, wall_ms: int, stream_ms: int, observed_durations: bool = False
    ) -> dict[str, Any]:
        snaps: list[dict[str, Any]] = []
        attr_map: dict[str, dict[str, Any]] = {}
        full_fov_name = ""
        full_fov_w = 0
        full_fov_h = 0

        priority: dict[str, int] = {}
        for object_type in self.thumbnail_priority:
            priority.setdefault(object_type, len(priority))
        default_rank = len(priority)

        def _type_rank(track: _Track) -> int:
            rank = priority.get(track.object_type, default_rank)
            if self._plate_for(track):
                rank = min(rank, priority.get("licensePlate", default_rank))
            return rank

        def _not_special(track: _Track) -> bool:
            return not (track.lines_crossed or track.loiter_hit or track.object_type == "package")

        leave_tracks = self._leave_tracks()
        selected = (
            sorted(leave_tracks, key=lambda t: (_not_special(t), _type_rank(t), -t.best_conf))[:4]
            if len(leave_tracks) > 4
            else leave_tracks
        )
        ranked = sorted(selected, key=lambda t: (_type_rank(t), _not_special(t), -t.best_conf))
        descriptors = self._descriptors(ranked, wall_ms, use_best=True, observed_durations=observed_durations)
        for tr in ranked:
            if not tr.best_frame_bytes:
                continue
            crop_bytes, cw, ch = crop_detection_jpeg(tr.best_frame_bytes, tr.best_box_norm)
            fname = f"smartdetectsnap_zone_{tr.tracker_id}_{tr.best_wall_ms}.jpg"
            self.snapshots.put(fname, crop_bytes)

            if not full_fov_name:
                full_fov_name = f"smartdetectsnap_zone_fullfov_{tr.tracker_id}_{tr.best_wall_ms}.jpg"
                self.snapshots.put(full_fov_name, tr.best_frame_bytes)
                with Image.open(BytesIO(tr.best_frame_bytes)) as full_img:
                    full_fov_w, full_fov_h = full_img.size

            conf_int = max(1, min(99, round(tr.best_conf * 100)))
            x, y, bw, bh = tr.best_box_1000
            plate = self._plate_for(tr)
            snap: dict[str, Any] = {
                "trackerID": int(tr.tracker_id),
                "clockBestWall": tr.best_wall_ms,
                "clockBestMonotonic": tr.best_stream_ms,
                "smartDetectSnapshot": fname,
                "smartDetectSnapshotType": tr.object_type,
                "smartDetectSnapshotWidth": cw,
                "smartDetectSnapshotHeight": ch,
                "smartDetectHeatmap": "",
                "boundingBox": [int(x), int(y), int(bw), int(bh)],
            }
            if plate:
                # Protect's parseSnapshotSmartDetectTypes: vehicle snapshot + name -> licensePlate
                snap["smartDetectSnapshotName"] = plate
            snaps.append(snap)
            entry = self._track_attributes(tr, conf_int)
            if tr.color is not None:
                name, confidence = tr.color
                entry["color"] = {"confidence": confidence, "val": name}
            if tr.object_type == "vehicle" and tr.vehicle_type:
                entry["vehicleType"] = {"confidence": conf_int, "val": tr.vehicle_type}
            if plate:
                # VehicleRecognizer: matchedName on a vehicle joins smartDetectObjectGroup vehicle_LPR-<PLATE>
                entry.update(plate_recognition_attrs(tr.object_type, plate, tr.plate_candidates))
            attr_map[str(tr.tracker_id)] = entry
            self._add_face_entries(tr, entry, snaps, attr_map)

        return {
            "deviceID": self.device_id,
            "clockWall": wall_ms,
            "clockStream": stream_ms,
            "clockStreamRate": 1000,
            "edgeType": "leave",
            "descriptors": descriptors,
            "zonesStatus": self._zones_status(leave_tracks, "leave", use_best=True),
            "linesStatus": self._lines_status(final=True),
            "loiterZonesStatus": self._loiter_zones_status(final=True),
            "intelligenceZonesStatus": None,
            "tamperStatus": None,
            "smartDetectSnapshots": snaps or None,
            "smartDetectSnapshotFullFoV": full_fov_name,
            "smartDetectSnapshotFullFoVWidth": full_fov_w,
            "smartDetectSnapshotFullFoVHeight": full_fov_h,
            "trackerIDAttrMap": attr_map or None,
        }

    def _add_face_entries(
        self,
        tr: _Track,
        person_entry: dict[str, Any],
        snaps: list[dict[str, Any]],
        attr_map: dict[str, dict[str, Any]],
    ) -> bool:
        """Add a linked face's square crop and tracker attributes to a smart event payload."""
        face = tr.face
        if face is None or not tr.face_tracker_id or face.embedding is None:
            return False
        try:
            crop = face.crop_jpeg()
            with Image.open(BytesIO(crop)) as im:
                cw, ch = im.size
            entry = build_face_track_attributes(
                tr.face_tracker_id,
                face,
                linked_person_tracker_id=tr.tracker_id,
                zones=self._desc_zones(tr),
            )
        except Exception as exc:  # a bad face must never drop the person event
            LOG.warning("Skipping AI Port face track %s: %s", tr.face_tracker_id, exc)
            return False
        # Same name in live and leave payloads. Cameras share the snapshot cache and number
        # tracks from the same start, so the camera and first-seen time keep names apart.
        fname = f"smartdetectsnap_face_{self.device_id}_{tr.face_tracker_id}_{tr.face_first_ms}.jpg"
        self.snapshots.put(fname, crop)
        snaps.append(
            {
                "trackerID": int(tr.face_tracker_id),
                "clockBestWall": tr.face_best_wall_ms,
                "clockBestMonotonic": tr.face_best_stream_ms,
                "smartDetectSnapshot": fname,
                "smartDetectSnapshotType": "face",
                "smartDetectSnapshotWidth": cw,
                "smartDetectSnapshotHeight": ch,
                "smartDetectHeatmap": "",
                "boundingBox": [int(v) for v in face.box_1000()],
            }
        )
        attr_map[str(tr.face_tracker_id)] = entry
        person_entry["associatedFaceTrackerID"] = int(tr.face_tracker_id)
        return True
