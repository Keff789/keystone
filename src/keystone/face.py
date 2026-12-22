"""Local face detection (SCRFD) + 512-dim ArcFace recognition with a known-faces gallery.

This module is deliberately self-contained (onnxruntime + numpy + Pillow only) so the same
detector/embedder can back:

* Phase 1 — local identity captions, cross-camera propagation, webhooks (worker.py)
* Phase 2 — AI Key ``supportFaceRecognition`` (512-dim embeddings for Protect face groups)
* Phase 3 — AI Port ``face`` smart detections

Model weights are NOT bundled. They are downloaded at runtime from the official InsightFace
v0.7 GitHub release and verified against pinned SHA-256 digests. Note that InsightFace
publishes its pretrained packs for non-commercial research use only; operators are
responsible for complying with that license (see NOTICE).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
from keystone_perception.geometry import iou_xyxy as iou_xyxy
from keystone_perception.text_utils import compile_names_pattern, find_mentioned_names, redact_names
from PIL import Image, ImageOps

from .brand import USER_AGENT
from .config import AccelerationConfig, FacesConfig
from .npu_runtime import NpuGraph
from .ort_runtime import create_onnx_session, session_provider_label

LOG = logging.getLogger(__name__)

FACE_EMBED_DIM = 512
ALIGNED_FACE_SIZE = 112
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
CACHE_VERSION = 2  # v2: native-resolution face sharpness (re-evaluates previously rejected small refs)

# Canonical ArcFace 5-point template for 112x112 crops (left eye, right eye, nose, mouth L/R).
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)

_INSIGHTFACE_RELEASE = "https://github.com/deepinsight/insightface/releases/download/v0.7"
_OPENCV_ZOO_MODELS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "48b10fa505aeb51fbd127fc60a5c660040e823b7/models"
)


@dataclass(frozen=True)
class FaceModelSpec:
    """An ONNX file from an InsightFace pack or directly from the pinned OpenCV Zoo."""

    pack: str | None
    member: str
    sha256: str

    @property
    def url(self) -> str:
        if self.pack is None:
            return f"{_OPENCV_ZOO_MODELS}/{self.member}"
        return f"{_INSIGHTFACE_RELEASE}/{self.pack}.zip"

    @property
    def filename(self) -> str:
        return Path(self.member).name


DETECTOR_MODELS: dict[str, FaceModelSpec] = {
    "scrfd_2.5g": FaceModelSpec(
        "buffalo_m",
        "buffalo_m/det_2.5g.onnx",
        "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9",
    ),
    "scrfd_500m": FaceModelSpec(
        "buffalo_sc",
        "det_500m.onnx",
        "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
    ),
    "yunet": FaceModelSpec(
        None,
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
}

RECOGNIZER_MODELS: dict[str, FaceModelSpec] = {
    "w600k_r50": FaceModelSpec(
        "buffalo_m",
        "buffalo_m/w600k_r50.onnx",
        "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    ),
    "w600k_mbf": FaceModelSpec(
        "buffalo_sc",
        "w600k_mbf.onnx",
        "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
    ),
    "sface": FaceModelSpec(
        None,
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


# --------------------------------------------------------------------------------------
# Data structures (shared with Phase 2/3)
# --------------------------------------------------------------------------------------


@dataclass
class FaceDetection:
    """One detected face in source-image pixel coordinates."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
    score: float  # detector confidence 0..1
    landmarks: np.ndarray  # (5, 2) pixels: left eye, right eye, nose, mouth L, mouth R
    image_size: tuple[int, int]  # (width, height) of the source image
    embedding: np.ndarray | None = None  # (512,) float32, L2-normalized
    sharpness: float = 0.0  # Laplacian variance of the native-resolution face crop (downscaled only if > 112px)
    yaw: float = 0.0  # signed frontalness proxy (0 = frontal, |1| ~ strong profile)
    quality_ok: bool = False
    reject_reason: str = ""
    detector_face_px: float | None = None  # short side in detector space before oblique box mapping
    detector_sharpness: float | None = None  # sharpness measured inside the rotated detector box

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def face_px(self) -> float:
        """Short side of the face box in pixels (bounded by detector-space size on rotated passes)."""
        mapped = min(self.width, self.height)
        if self.detector_face_px is None:
            return mapped
        return min(mapped, self.detector_face_px)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    def bbox_norm(self) -> tuple[float, float, float, float]:
        w, h = self.image_size
        return (
            self.bbox[0] / max(1, w),
            self.bbox[1] / max(1, h),
            self.bbox[2] / max(1, w),
            self.bbox[3] / max(1, h),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(v, 1) for v in self.bbox],
            "score": round(self.score, 4),
            "facePx": round(self.face_px, 1),
            "sharpness": round(self.sharpness, 1),
            "yaw": round(self.yaw, 3),
            "qualityOk": self.quality_ok,
            "rejectReason": self.reject_reason,
        }


@dataclass
class FaceMatch:
    """Gallery decision for one detection."""

    name: str
    similarity: float  # combined score (top-k mean + centroid) / 2
    margin: float  # gap to the runner-up identity
    detection: FaceDetection
    best_template: float = 0.0
    centroid: float = 0.0
    runner_up: str = ""
    frame_ts: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "similarity": round(self.similarity, 4),
            "margin": round(self.margin, 4),
            "bestTemplate": round(self.best_template, 4),
            "centroid": round(self.centroid, 4),
            "runnerUp": self.runner_up,
            "frameTs": self.frame_ts,
            "face": self.detection.to_dict(),
        }


@dataclass
class PersonScore:
    name: str
    score: float
    best_template: float
    topk_mean: float
    centroid: float


@dataclass
class Identity:
    """An identity attached to an event (face, Protect-native, LPR, or propagated)."""

    name: str
    source: str  # "face" | "protect" | "lpr" | "propagated"
    similarity: float = 0.0
    margin: float = 0.0
    faces: int = 0
    from_camera: str = ""
    seconds_ago: int | None = None
    kind: str = "person"  # "person" | "vehicle" (Protect LPR names)
    plate: str = ""  # License plate read by local LPR (source "lpr")
    via_class: str = ""  # Companion object class linking a propagated identity (e.g. "vehicle", "animal")
    tentative: bool = False  # Requires VLM visual corroboration when propagated below strong CLIP threshold

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "source": self.source}
        if self.kind != "person":
            out["kind"] = self.kind
        if self.plate:
            out["plate"] = self.plate
        if self.source != "protect":
            out["similarity"] = round(self.similarity, 4)
        if self.source == "face":
            out["margin"] = round(self.margin, 4)
            out["faces"] = self.faces
        if self.from_camera:
            out["fromCamera"] = self.from_camera
        if self.seconds_ago is not None:
            out["secondsAgo"] = self.seconds_ago
        if self.via_class:
            out["viaClass"] = self.via_class
        return out

    def prompt_label(self) -> str:
        if self.source == "propagated" and self.from_camera:
            when = (
                f" {self.seconds_ago}s earlier"
                if self.seconds_ago and self.seconds_ago > 2
                else ""
            )
            if self.kind == "vehicle":
                plate_note = (
                    f" (plate {self.plate})" if self.plate and self.plate != self.name else ""
                )
                return (
                    f"{self.name}{plate_note} (vehicle identified on {self.from_camera}{when}; "
                    "use ONLY if the vehicle here is visually consistent)"
                )
            if self.via_class and self.via_class != "person":
                return (
                    f"{self.name} (identified on {self.from_camera}{when} with a matching "
                    f"{self.via_class}; use this name ONLY if the {self.via_class} and person "
                    "here are visually consistent)"
                )
            return (
                f"{self.name} (identified by face on {self.from_camera}{when}; "
                "same person by appearance)"
            )
        if self.source == "lpr":
            plate = self.plate or self.name
            if self.name != plate:
                return f"{self.name} (vehicle identified by license plate {plate})"
            return f"the vehicle with license plate {plate} (read by license plate recognition)"
        if self.source == "protect":
            if self.kind == "vehicle":
                return f"{self.name} (vehicle identified by UniFi Protect license plate)"
            return f"{self.name} (identified by UniFi Protect)"
        return f"{self.name} (identified by face recognition)"


@dataclass
class DetectedFace:
    """A quality-gated, embedded face plus everything needed to publish it to Protect natively.

    Produced for every quality face (gallery match or not) so Protect's own Faces / Known Faces
    UI works even when the local gallery is empty.
    """

    detection: FaceDetection
    image: bytes  # Source frame bytes (the face crop is cut from this lazily)
    frame_ts: int | None = None
    match: FaceMatch | None = None

    @property
    def embedding(self) -> np.ndarray | None:
        return self.detection.embedding

    @property
    def score(self) -> float:
        return self.detection.score

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.detection.bbox

    @property
    def pose(self) -> dict[str, float]:
        return estimate_face_pose(self.detection.landmarks)

    @property
    def blurness(self) -> float:
        return sharpness_to_blurness(self.detection.sharpness)

    @property
    def quality_score(self) -> int:
        return face_quality_score(self.detection)

    def box_1000(self) -> tuple[int, int, int, int]:
        """Protect 0..1000 integer ``[x, y, w, h]`` of the face box."""
        x1, y1, x2, y2 = self.detection.bbox_norm()
        x = max(0, min(999, round(x1 * 1000)))
        y = max(0, min(999, round(y1 * 1000)))
        w = max(1, min(1000 - x, round((x2 - x1) * 1000)))
        h = max(1, min(1000 - y, round((y2 - y1) * 1000)))
        return (x, y, w, h)

    def crop_jpeg(self, *, padding: float = 1.7, max_side: int = 320) -> bytes:
        return crop_square_face_jpeg(self.image, self.detection.bbox, padding=padding, max_side=max_side)


@dataclass
class FaceEventResult:
    frames_scanned: int = 0
    detections: int = 0
    quality_faces: int = 0
    matches: list[FaceMatch] = field(default_factory=list)
    faces: list[DetectedFace] = field(default_factory=list)  # every quality face, matched or not
    unknown_quality_faces: int = 0
    rejected_reasons: dict[str, int] = field(default_factory=dict)
    elapsed_ms: int = 0

    @property
    def identities(self) -> list[Identity]:
        return summarize_matches(self.matches)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "framesScanned": self.frames_scanned,
            "detections": self.detections,
            "qualityFaces": self.quality_faces,
            "unknownQualityFaces": self.unknown_quality_faces,
            "matches": [m.to_dict() for m in self.matches],
            "elapsedMs": self.elapsed_ms,
        }
        if self.rejected_reasons:
            out["rejectedReasons"] = dict(sorted(self.rejected_reasons.items()))
        return out


# --------------------------------------------------------------------------------------
# Geometry / image helpers
# --------------------------------------------------------------------------------------


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares 2-D similarity transform (Umeyama, no reflection) mapping src -> dst.

    Returns a 2x3 matrix ``M`` such that ``dst ~= M @ [x, y, 1]``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 2:
        raise ValueError("src and dst must both be (N>=2, 2) point arrays")
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:
        d[-1] = -1.0
    rot = u @ np.diag(d) @ vt
    src_var = (src_c**2).sum() / n
    if src_var <= 0:
        raise ValueError("Degenerate source landmarks")
    scale = float((s * d).sum() / src_var)
    trans = dst_mean - scale * rot @ src_mean
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * rot
    m[:, 2] = trans
    return m


def apply_affine(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ m[:, :2].T + m[:, 2]


def invert_affine(m: np.ndarray) -> np.ndarray:
    full = np.vstack([m, [0.0, 0.0, 1.0]])
    return np.linalg.inv(full)[:2]


def rotate_image_cw(image: Image.Image, degrees: float) -> tuple[Image.Image, np.ndarray]:
    """Rotate ``image`` clockwise by ``degrees``, expanding the canvas so no pixels clip.

    Returns ``(rotated, inv_affine)`` where ``inv_affine`` is a ``(2, 3)`` matrix mapping
    rotated coordinates ``(x', y')`` back to original image pixels ``(x, y)``. Multiples of
    90 degrees use lossless pixel transposes.
    """
    w, h = image.size
    deg = float(degrees) % 360.0
    if deg == 0.0:
        return image, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if deg == 90.0:
        return (
            image.transpose(Image.Transpose.ROTATE_270),
            np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(h)]], dtype=np.float64),
        )
    if deg == 180.0:
        return (
            image.transpose(Image.Transpose.ROTATE_180),
            np.array([[-1.0, 0.0, float(w)], [0.0, -1.0, float(h)]], dtype=np.float64),
        )
    if deg == 270.0:
        return (
            image.transpose(Image.Transpose.ROTATE_90),
            np.array([[0.0, -1.0, float(w)], [1.0, 0.0, 0.0]], dtype=np.float64),
        )

    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    new_w = max(1, int(math.ceil(abs(w * c) + abs(h * s))))
    new_h = max(1, int(math.ceil(abs(w * s) + abs(h * c))))
    cx, cy = w / 2.0, h / 2.0
    ncx, ncy = new_w / 2.0, new_h / 2.0
    inv = np.array(
        [
            [c, s, cx - c * ncx - s * ncy],
            [-s, c, cy + s * ncx - c * ncy],
        ],
        dtype=np.float64,
    )
    coeffs = (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2])
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    rotated = rgb.transform(
        (new_w, new_h),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    return rotated, inv


def map_rotated_detection(
    box: Sequence[float],
    landmarks: np.ndarray,
    inv_affine: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Map a rotated-space face ``(box, landmarks)`` back into source image pixels.

    Uses the axis-aligned bounding box of the ellipse inscribed in the rotated face box:
    identical to exact corner mapping at multiples of 90 degrees while avoiding ``sqrt(2)``
    box inflation at oblique angles such as 45 or 60 degrees. Size eligibility still uses
    the detector-space short side via ``FaceDetection.detector_face_px``.
    """
    w, h = image_size
    rx1, ry1, rx2, ry2 = (float(v) for v in box[:4])
    center = apply_affine(inv_affine, np.array([(rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0]))
    a, b = max(0.0, rx2 - rx1) / 2.0, max(0.0, ry2 - ry1) / 2.0
    c, s = float(inv_affine[0, 0]), float(inv_affine[0, 1])
    half_w = math.hypot(a * c, b * s)
    half_h = math.hypot(a * s, b * c)
    x1 = max(0.0, min(float(w), float(center[0]) - half_w))
    y1 = max(0.0, min(float(h), float(center[1]) - half_h))
    x2 = max(0.0, min(float(w), float(center[0]) + half_w))
    y2 = max(0.0, min(float(h), float(center[1]) + half_h))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    kps = apply_affine(inv_affine, landmarks)
    return np.array([x1, y1, x2, y2], dtype=np.float64), kps


def align_face(
    image: Image.Image, landmarks: np.ndarray, size: int = ALIGNED_FACE_SIZE
) -> Image.Image:
    """Warp ``image`` so the 5 landmarks land on the ArcFace template (size x size RGB)."""
    dst = ARCFACE_TEMPLATE * (size / ALIGNED_FACE_SIZE)
    m = estimate_similarity_transform(np.asarray(landmarks, dtype=np.float64), dst)
    inv = invert_affine(m)  # output pixel -> source pixel, as Pillow AFFINE expects
    coeffs = (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2])
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return rgb.transform(
        (size, size),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )


def _laplacian_map(gray: np.ndarray) -> np.ndarray:
    g = np.asarray(gray, dtype=np.float32)
    if g.ndim != 2 or g.shape[0] < 3 or g.shape[1] < 3:
        return np.empty((0, 0), dtype=np.float32)
    return g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian (higher = sharper)."""
    lap = _laplacian_map(gray)
    return float(lap.var()) if lap.size else 0.0


def _binomial_smooth_3x3(gray: np.ndarray) -> np.ndarray:
    """Separable 3x3 binomial filter ([1, 2, 1]/4) to suppress single-pixel sensor noise."""
    if gray.shape[0] < 5 or gray.shape[1] < 5:
        return gray
    horiz = 0.25 * gray[:, :-2] + 0.5 * gray[:, 1:-1] + 0.25 * gray[:, 2:]
    return 0.25 * horiz[:-2, :] + 0.5 * horiz[1:-1, :] + 0.25 * horiz[2:, :]


def face_sharpness(
    image: Image.Image,
    bbox: Sequence[float],
    *,
    max_side: int = ALIGNED_FACE_SIZE,
) -> float:
    """Measure noise-robust Laplacian variance on the face crop at native resolution.

    Upscaling small camera faces (e.g. 40-65 px) into the 112x112 ArcFace crop
    with bilinear interpolation collapses second-order derivatives by ~4-30x,
    rejecting crisp faces as blurry. Measuring on the native source pixels
    (capping the longer side at ArcFace scale for large portraits, and applying
    a 3x3 binomial pre-smooth to reject single-pixel sensor noise and keep
    scores comparable across face sizes) avoids upscaling distortion and
    synthetic black fill borders when a face sits near the frame edge.
    """
    if len(bbox) < 4:
        return 0.0
    bx1, by1, bx2, by2 = (float(v) for v in bbox[:4])
    if not all(math.isfinite(v) for v in (bx1, by1, bx2, by2)):
        return 0.0
    bw, bh = bx2 - bx1, by2 - by1
    if bw < 3.0 or bh < 3.0:
        return 0.0
    w, h = image.size
    # Trim 10% off each side so the measurement stays inside the face oval rather
    # than picking up sharp background texture in the corners of the bounding box.
    box: tuple[int, int, int, int] | None = None
    used_inset = 0.0
    for inset in (0.1, 0.0):
        x1 = max(0, int(math.floor(bx1 + bw * inset)))
        y1 = max(0, int(math.floor(by1 + bh * inset)))
        x2 = min(w, int(math.ceil(bx2 - bw * inset)))
        y2 = min(h, int(math.ceil(by2 - bh * inset)))
        if x2 - x1 >= 3 and y2 - y1 >= 3:
            box = (x1, y1, x2, y2)
            used_inset = inset
            break
    if box is None:
        return 0.0
    crop = image.crop(box).convert("L")
    # Cap the longer side at the equivalent inset ArcFace scale so tall rectangular
    # faces and high-megapixel portraits are evaluated at consistent resolution.
    target_max = max(3, round(max_side * (1.0 - 2.0 * used_inset))) if max_side > 0 else 0
    long_side = max(crop.size)
    if target_max > 0 and long_side > target_max:
        ratio = target_max / long_side
        crop = crop.resize(
            (max(3, round(crop.width * ratio)), max(3, round(crop.height * ratio))),
            Image.Resampling.LANCZOS,
        )
    gray = np.asarray(crop, dtype=np.float32)
    return laplacian_variance(_binomial_smooth_3x3(gray))


def _project_grid_to_rotated(
    fwd: np.ndarray,
    x_origin: float,
    y_origin: float,
    height: int,
    width: int,
    sx: float = 1.0,
    sy: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    xs = x_origin + (np.arange(width, dtype=np.float64) + 0.5) / sx
    ys = y_origin + (np.arange(height, dtype=np.float64) + 0.5) / sy
    u = fwd[0, 0] * xs[None, :] + fwd[0, 1] * ys[:, None] + fwd[0, 2]
    v = fwd[1, 0] * xs[None, :] + fwd[1, 1] * ys[:, None] + fwd[1, 2]
    return u, v


def rotated_face_sharpness(
    image: Image.Image,
    rot_bbox: Sequence[float],
    inv_affine: np.ndarray,
    *,
    max_side: int = ALIGNED_FACE_SIZE,
) -> float:
    """Measure native-resolution face sharpness strictly inside a rotated detector box.

    Multiples of 90 degrees map to exact axis-aligned source boxes and delegate directly
    to :func:`face_sharpness`. Oblique angles measure the smoothed 4-neighbour Laplacian
    variance on un-resampled source pixels whose entire filter stencil lies inside
    ``rot_bbox`` (preferring the same 10% inset as :func:`face_sharpness`), preventing
    background texture in the corners of the axis-aligned Protect box or black fill
    borders near the frame edge from inflating sharpness.
    """
    if len(rot_bbox) < 4:
        return 0.0
    rx1, ry1, rx2, ry2 = (float(v) for v in rot_bbox[:4])
    if not all(math.isfinite(v) for v in (rx1, ry1, rx2, ry2)):
        return 0.0
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 3.0 or rh < 3.0:
        return 0.0

    corners = apply_affine(
        inv_affine,
        np.array([[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]], dtype=np.float64),
    )
    c, s = float(inv_affine[0, 0]), float(inv_affine[0, 1])
    if abs(c) < 1e-9 or abs(s) < 1e-9:
        return face_sharpness(
            image,
            (
                float(corners[:, 0].min()),
                float(corners[:, 1].min()),
                float(corners[:, 0].max()),
                float(corners[:, 1].max()),
            ),
            max_side=max_side,
        )

    w, h = image.size
    cx1 = max(0, int(math.floor(float(corners[:, 0].min()))))
    cy1 = max(0, int(math.floor(float(corners[:, 1].min()))))
    cx2 = min(w, int(math.ceil(float(corners[:, 0].max()))))
    cy2 = min(h, int(math.ceil(float(corners[:, 1].max()))))
    if cx2 - cx1 < 3 or cy2 - cy1 < 3:
        return 0.0

    crop_img = image.crop((cx1, cy1, cx2, cy2)).convert("L")
    cw, ch = crop_img.size
    fwd = invert_affine(inv_affine)

    sx = 1.0
    sy = 1.0
    downscaled = False
    used_inset = 0.1 if (rw * 0.8 >= 3.0 and rh * 0.8 >= 3.0) else 0.0
    target_max = max(3, round(max_side * (1.0 - 2.0 * used_inset))) if max_side > 0 else 0
    det_long_inset = max(rw, rh) * (1.0 - 2.0 * used_inset)
    if target_max > 0 and det_long_inset > target_max:
        ratio = target_max / det_long_inset
        arr0 = np.asarray(crop_img, dtype=np.uint8)
        u0, v0 = _project_grid_to_rotated(fwd, cx1, cy1, ch, cw)
        inside0 = (u0 >= rx1) & (u0 <= rx2) & (v0 >= ry1) & (v0 <= ry2)
        if not np.any(inside0):
            return 0.0
        fill = int(round(float(arr0[inside0].mean())))
        masked = np.where(inside0, arr0, fill).astype(np.uint8)
        new_w = max(3, round(cw * ratio))
        new_h = max(3, round(ch * ratio))
        crop_img = Image.fromarray(masked, mode="L").resize(
            (new_w, new_h), Image.Resampling.LANCZOS
        )
        sx = new_w / cw
        sy = new_h / ch
        downscaled = True

    gray = np.asarray(crop_img, dtype=np.float32)
    smooth = _binomial_smooth_3x3(gray)
    pad = (gray.shape[0] - smooth.shape[0]) // 2
    lap = _laplacian_map(smooth)
    if lap.size == 0:
        return 0.0

    lh, lw = lap.shape
    offset = pad + 1
    u, v = _project_grid_to_rotated(fwd, cx1 + offset / sx, cy1 + offset / sy, lh, lw, sx, sy)
    # Keep the binomial + Laplacian stencil (plus half-pixel boundary slack, and LANCZOS
    # support when downscaled) strictly inside rot_bbox.
    radii = (offset + 3.5, offset + 0.5) if downscaled else (offset + 0.5,)
    for stencil_r in radii:
        radius_x = stencil_r / sx
        radius_y = stencil_r / sy
        stencil_u = abs(fwd[0, 0]) * radius_x + abs(fwd[0, 1]) * radius_y
        stencil_v = abs(fwd[1, 0]) * radius_x + abs(fwd[1, 1]) * radius_y
        for inset in (0.1, 0.0):
            min_u = max(rx1 + rw * inset, rx1 + stencil_u)
            max_u = min(rx2 - rw * inset, rx2 - stencil_u)
            min_v = max(ry1 + rh * inset, ry1 + stencil_v)
            max_v = min(ry2 - rh * inset, ry2 - stencil_v)
            if max_u <= min_u or max_v <= min_v:
                continue
            mask = (u >= min_u) & (u <= max_u) & (v >= min_v) & (v <= max_v)
            if int(mask.sum()) >= 4:
                return float(lap[mask].var())
    return 0.0


def estimate_yaw(landmarks: np.ndarray) -> float:
    """Signed head-yaw proxy from 5-point landmarks (0 frontal, ~±1 near-profile)."""
    lm = np.asarray(landmarks, dtype=np.float64)
    le, re_, nose = lm[0], lm[1], lm[2]
    axis = re_ - le
    iod = float(np.hypot(*axis))
    if iod < 1e-6:
        return 2.0
    ux = axis / iod
    mid = (le + re_) / 2.0
    offset = float(np.dot(nose - mid, ux))
    return max(-2.0, min(2.0, offset / (iod / 2.0)))


# Nose height between the eye line (0) and the mouth line (1) on the frontal ArcFace template.
_TEMPLATE_NOSE_RATIO = float(
    (ARCFACE_TEMPLATE[2, 1] - ARCFACE_TEMPLATE[:2, 1].mean())
    / (ARCFACE_TEMPLATE[3:, 1].mean() - ARCFACE_TEMPLATE[:2, 1].mean())
)


def estimate_face_pose(kps: np.ndarray) -> dict[str, float]:
    """Approximate head pose in degrees from SCRFD's 5 landmarks.

    * roll: angle of the eye axis.
    * yaw: ``atan`` of the nose's sideways offset relative to half the inter-ocular distance
      (nose depth ~= half IOD, so offset/half-IOD ~= tan(yaw)); positive = nose to image right.
    * pitch: the nose's height between the eye and mouth lines versus the frontal template,
      measured perpendicular to the eye axis; positive = looking up.
    """
    lm = np.asarray(kps, dtype=np.float64).reshape(5, 2)
    le, re_, nose, ml, mr = lm
    axis = re_ - le
    iod = float(np.hypot(*axis))
    if iod < 1e-6:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    ux = axis / iod
    uy = np.array([-ux[1], ux[0]])  # perpendicular (points "down" the face for upright faces)
    roll = math.degrees(math.atan2(axis[1], axis[0]))
    eye_mid = (le + re_) / 2.0
    mouth_mid = (ml + mr) / 2.0
    yaw = math.degrees(math.atan(float(np.dot(nose - eye_mid, ux)) / (iod / 2.0)))
    span = float(np.dot(mouth_mid - eye_mid, uy))
    pitch = 0.0
    if abs(span) > 1e-6:
        ratio = float(np.dot(nose - eye_mid, uy)) / span
        pitch = -math.degrees(math.asin(max(-1.0, min(1.0, (ratio - _TEMPLATE_NOSE_RATIO) * 2.5))))
    return {"yaw": round(yaw, 2), "pitch": round(pitch, 2), "roll": round(roll, 2)}


def sharpness_to_blurness(sharpness: float) -> float:
    """Map native-resolution face Laplacian variance onto Protect's positive ``blurness`` scale.

    Protect's own G6 faces report roughly 20 (soft) .. 50 (crisp); sqrt compresses our
    variance so min_sharpness=15 -> ~10, 150 -> ~31, 400 -> 50 (capped at 80).
    """
    return round(min(80.0, math.sqrt(max(0.0, float(sharpness))) * 2.5), 2)


def face_quality_score(det: FaceDetection) -> int:
    """0..100 blend of detector confidence, sharpness, frontalness and resolution."""
    score_n = max(0.0, min(1.0, (det.score - 0.5) / 0.4))
    sharp_n = max(0.0, min(1.0, det.sharpness / 120.0))
    frontal_n = max(0.0, 1.0 - min(1.0, abs(det.yaw)))
    size_n = max(0.0, min(1.0, det.face_px / float(ALIGNED_FACE_SIZE)))
    q = 0.35 * score_n + 0.25 * sharp_n + 0.25 * frontal_n + 0.15 * size_n
    return int(max(0, min(100, round(q * 100))))


def crop_square_jpeg(
    image_bytes: bytes | Image.Image,
    bbox_px: Sequence[float],
    *,
    padding: float,
    max_side: int,
    min_side: int = 1,
    quality: int = 90,
    y_bias: float = 0.0,
) -> tuple[bytes, int, int]:
    """Square JPEG around a box (``padding`` x the box's long side) -> (jpeg, width, height).

    The square is at least ``min_side`` px (clamped to the frame), shifted (never squashed) to
    stay inside the image, and shrinks only when the image itself is smaller; output is at most
    ``max_side`` px square. ``y_bias`` moves the center down by that fraction of the side.
    """
    img = load_image(image_bytes)
    w, h = img.size
    x1, y1, x2, y2 = (float(v) for v in bbox_px[:4])
    target = max(float(min_side), max(x2 - x1, y2 - y1, 1.0) * max(1.0, float(padding)))
    side = max(1, min(round(target), w, h))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0 + y_bias * side
    left = min(max(0, round(cx - side / 2.0)), w - side)
    top = min(max(0, round(cy - side / 2.0)), h - side)
    crop = img.crop((left, top, left + side, top + side))
    if crop.size[0] > max_side or crop.size[1] > max_side:
        crop = crop.resize((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    crop.save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue(), crop.size[0], crop.size[1]


def crop_square_face_jpeg(
    image_bytes: bytes | Image.Image,
    bbox_px: Sequence[float],
    *,
    padding: float = 1.7,
    max_side: int = 320,
    quality: int = 90,
) -> bytes:
    """Square head-and-shoulders JPEG around a face box (``padding`` x the box's long side)."""
    # Bias downwards a little to include the chin/shoulders.
    jpeg, _, _ = crop_square_jpeg(
        image_bytes, bbox_px, padding=padding, max_side=max_side, quality=quality, y_bias=0.1
    )
    return jpeg


def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][ovr <= thresh]
    return keep


def load_image(data: bytes | str | Path | Image.Image) -> Image.Image:
    """Decode bytes/path/PIL into an EXIF-upright RGB image."""
    if isinstance(data, Image.Image):
        img = data
    elif isinstance(data, (bytes, bytearray)):
        img = Image.open(BytesIO(data))
    else:
        img = Image.open(Path(data))
    img.load()
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:  # pragma: no cover - malformed EXIF
        pass
    return img if img.mode == "RGB" else img.convert("RGB")


# --------------------------------------------------------------------------------------
# Model download
# --------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_face_model(spec: FaceModelSpec, model_dir: Path, *, auto_download: bool) -> Path:
    """Return a verified local path for ``spec``, downloading the selected model if allowed."""
    target = model_dir / spec.filename
    if target.is_file():
        digest = _sha256_file(target)
        if digest == spec.sha256:
            return target
        LOG.warning("Face model %s has unexpected SHA-256 %s; re-fetching", target, digest)
    if not auto_download:
        raise FileNotFoundError(f"Missing face model {target} (faces.auto_download is false)")

    model_dir.mkdir(parents=True, exist_ok=True)
    if spec.pack is None:
        from .embedder import _download_file

        # Standalone devices can share the model directory. Give each download its own staging path.
        with tempfile.TemporaryDirectory(dir=model_dir) as staging:
            downloaded = Path(staging) / spec.filename
            _download_file(spec.url, downloaded, expected_sha256=spec.sha256)
            downloaded.replace(target)
        return target

    zip_path = model_dir / f".{spec.pack}.zip.part"
    LOG.info("Downloading face model pack %s -> %s", spec.url, model_dir)
    req = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp, zip_path.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        with zipfile.ZipFile(zip_path) as zf:
            wanted = [spec] + [
                other for other in (*DETECTOR_MODELS.values(), *RECOGNIZER_MODELS.values())
                if other.pack == spec.pack and other != spec
            ]
            names = set(zf.namelist())
            if spec.member not in names:
                raise FileNotFoundError(f"{spec.member} not found in {spec.pack}.zip")
            for other in wanted:
                if other.member not in names:
                    continue
                dest = model_dir / other.filename
                if dest.is_file() and _sha256_file(dest) == other.sha256:
                    continue
                tmp = dest.with_suffix(dest.suffix + ".part")
                with zf.open(other.member) as src, tmp.open("wb") as out:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                digest = _sha256_file(tmp)
                if digest != other.sha256:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 mismatch for {other.member}: got {digest}, expected {other.sha256}"
                    )
                tmp.replace(dest)
    finally:
        zip_path.unlink(missing_ok=True)
    return target


def _default_ort_session(path: Path, threads: int) -> Any:
    sess, _ = create_onnx_session(path, threads=threads, label=f"face:{path.stem}")
    return sess


_ort_session = _default_ort_session


# --------------------------------------------------------------------------------------
# SCRFD detector
# --------------------------------------------------------------------------------------


class ScrfdDetector:
    """SCRFD (InsightFace) face detector with 5-point landmarks, pure numpy post-processing."""

    _STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2

    def __init__(self, session: Any, *, input_size: int = 640, nms_threshold: float = 0.4) -> None:
        self.session = session
        self.input_size = int(input_size)
        if self.input_size % 32:
            raise ValueError("faces.det_size must be a multiple of 32")
        self.nms_threshold = nms_threshold
        self.input_name = session.get_inputs()[0].name
        self.output_names = [o.name for o in session.get_outputs()]
        if len(self.output_names) != 9:
            raise ValueError(
                f"Expected a 9-output SCRFD model with keypoints, got {len(self.output_names)} outputs"
            )
        self._centers: dict[tuple[int, int, int], np.ndarray] = {}

    def _anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        cached = self._centers.get(key)
        if cached is None:
            ys, xs = np.mgrid[:h, :w]
            centers = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 2) * stride
            cached = np.repeat(centers, self._NUM_ANCHORS, axis=0)
            self._centers[key] = cached
        return cached

    def detect(
        self, image: Image.Image, *, score_threshold: float = 0.5, max_upscale: float = 4.0
    ) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """Detect faces; returns (bbox_xyxy, score, landmarks(5,2)) in ``image`` pixels."""
        w, h = image.size
        if w < 8 or h < 8:
            return []
        size = self.input_size
        scale = min(size / w, size / h, max_upscale)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        canvas[:nh, :nw] = np.asarray(resized, dtype=np.float32)
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.session.run(self.output_names, {self.input_name: blob})

        all_scores: list[np.ndarray] = []
        all_boxes: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []
        for idx, stride in enumerate(self._STRIDES):
            scores = np.asarray(outs[idx]).reshape(-1)
            bbox_d = np.asarray(outs[idx + 3]).reshape(-1, 4) * stride
            kps_d = np.asarray(outs[idx + 6]).reshape(-1, 10) * stride
            centers = self._anchor_centers(size // stride, size // stride, stride)
            keep = np.where(scores >= score_threshold)[0]
            if keep.size == 0:
                continue
            c = centers[keep]
            d = bbox_d[keep]
            boxes = np.stack(
                [c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]],
                axis=-1,
            )
            k = kps_d[keep].reshape(-1, 5, 2) + c[:, None, :]
            all_scores.append(scores[keep])
            all_boxes.append(boxes)
            all_kps.append(k)
        if not all_scores:
            return []
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        kps = np.concatenate(all_kps) / scale
        keep_idx = _nms(boxes, scores, self.nms_threshold)
        results: list[tuple[np.ndarray, float, np.ndarray]] = []
        for i in keep_idx:
            box = boxes[i].copy()
            box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            results.append((box, float(scores[i]), kps[i].astype(np.float64)))
        return results


class YuNetDetector:
    """Decode score, box and five landmarks at strides 8, 16, 32 (FaceDetectorYN)."""

    _STRIDES = (8, 16, 32)

    def __init__(self, session: Any, *, input_size: int) -> None:
        inp = session.get_inputs()[0]
        if list(inp.shape) != [1, 3, input_size, input_size]:
            raise ValueError(f"faces.det_size={input_size} is incompatible with YuNet {inp.shape}")
        self.size = input_size
        self.input = inp.name
        self.session = session
        self.outputs = [f"{head}_{s}" for s in self._STRIDES for head in ("cls", "obj", "bbox", "kps")]
        if set(self.outputs) != {output.name for output in session.get_outputs()}:
            raise ValueError("Expected YuNet score, box, and landmark outputs at strides 8, 16, and 32")

    def detect(
        self, image: Image.Image, *, score_threshold: float = 0.5, max_upscale: float = 4.0
    ) -> list[tuple[np.ndarray, float, np.ndarray]]:
        w, h = image.size
        if min(w, h) < 8:
            return []
        scale = min(self.size / max(w, h), max_upscale)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = np.asarray(image.resize((nw, nh), Image.Resampling.BILINEAR))
        # OpenCV blobFromImage consumes unscaled BGR, padding the bottom / right with zeros.
        blob = np.zeros((1, 3, self.size, self.size), np.float32)
        blob[0, :, :nh, :nw] = resized[:, :, ::-1].transpose(2, 0, 1)
        outputs = self.session.run(self.outputs, {self.input: blob})
        scores, boxes, landmarks = [], [], []
        for stride, (cls, obj, box, kps) in zip(self._STRIDES, batched(outputs, 4), strict=True):
            confidence = np.sqrt(np.clip(cls.ravel(), 0, 1) * np.clip(obj.ravel(), 0, 1))
            keep = np.flatnonzero(confidence >= score_threshold)
            if not keep.size:
                continue
            row, col = np.divmod(keep, self.size // stride)
            grid = np.column_stack((col, row))
            box = box.reshape(-1, 4)[keep]
            centers = (grid + box[:, :2]) * stride
            half_sizes = np.exp(box[:, 2:]) * (stride / 2)
            boxes.append(np.column_stack((centers - half_sizes, centers + half_sizes)))
            landmarks.append((grid[:, None, :] + kps.reshape(-1, 5, 2)[keep]) * stride)
            scores.append(confidence[keep])
        if not scores:
            return []
        scores = np.concatenate(scores)
        boxes = np.concatenate(boxes) * np.array([w / nw, h / nh] * 2)
        landmarks = np.concatenate(landmarks) * np.array([w / nw, h / nh])
        detections = []
        for i in _nms(boxes, scores, 0.3):
            box = np.clip(boxes[i], 0, [w, h, w, h])
            if min(box[2:] - box[:2]) >= 2:
                detections.append((box, float(scores[i]), landmarks[i]))
        return detections


# --------------------------------------------------------------------------------------
# ArcFace embedder
# --------------------------------------------------------------------------------------


class ArcFaceEmbedder:
    """512-dim ArcFace (InsightFace w600k_*) embedder for aligned 112x112 RGB faces."""

    def __init__(self, session: Any) -> None:
        self.session = session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = session.get_outputs()[0].name
        if list(inp.shape[1:]) != [3, ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE]:
            raise ValueError(f"Unexpected ArcFace input shape {inp.shape}")

    def embed(self, faces: Sequence[Image.Image]) -> np.ndarray:
        if not faces:
            return np.zeros((0, FACE_EMBED_DIM), dtype=np.float32)
        rows: list[np.ndarray] = []
        for face in faces:  # batch=1 keeps peak RAM flat; models export a fixed batch of 1
            arr = np.asarray(face.convert("RGB"), dtype=np.float32)
            blob = ((arr - 127.5) / 127.5).transpose(2, 0, 1)[None]
            out = np.asarray(self.session.run([self.output_name], {self.input_name: blob})[0])
            rows.append(out.reshape(-1)[:FACE_EMBED_DIM])
        emb = np.stack(rows).astype(np.float32)
        if emb.shape[1] != FACE_EMBED_DIM:
            raise ValueError(f"Expected {FACE_EMBED_DIM}-dim face embeddings, got {emb.shape}")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
            raise ValueError("Face embedding has zero or non-finite norm")
        return emb / norms


class SFaceEmbedder:
    """OpenCV FaceRecognizerSF input and cosine metric in Keystone's 512-float wire format."""

    def __init__(self, session: Any) -> None:
        inp, out = session.get_inputs()[0], session.get_outputs()[0]
        if list(inp.shape) != [1, 3, ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE] or list(out.shape) != [1, 128]:
            raise ValueError(f"Unexpected SFace graph {inp.shape} -> {out.shape}")
        self.input, self.output = inp.name, out.name
        self.session = session

    def embed(self, faces: Sequence[Image.Image]) -> np.ndarray:
        result = np.zeros((len(faces), FACE_EMBED_DIM), np.float32)
        for index, face in enumerate(faces):
            # Keystone align_face uses the same five-point 112x112 template as OpenCV.
            # SFace normalizes pixels inside the ONNX graph. Input is raw RGB, 0..255.
            rgb = np.asarray(face.convert("RGB"), dtype=np.float32)
            blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
            vector = self.session.run([self.output], {self.input: blob})[0].reshape(128)
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Invalid SFace embedding norm")
            # Fixed zero extension is an isometry for SFace cosine and L2 distances.
            # This model space is distinct from InsightFace / Ubiquiti embeddings.
            result[index, :128] = vector / norm
        return result


# --------------------------------------------------------------------------------------
# Analyzer (detect -> align -> quality -> embed)
# --------------------------------------------------------------------------------------


class FaceAnalyzer:
    """Reusable face pipeline: ``detect_and_embed()`` is the Phase 2/3 entry point."""

    def __init__(
        self,
        config: FacesConfig,
        *,
        acceleration: AccelerationConfig | None = None,
    ) -> None:
        if config.detector not in DETECTOR_MODELS:
            raise ValueError(f"Unsupported faces.detector {config.detector!r}; use {sorted(DETECTOR_MODELS)}")
        if config.recognizer not in RECOGNIZER_MODELS:
            raise ValueError(
                f"Unsupported faces.recognizer {config.recognizer!r}; use {sorted(RECOGNIZER_MODELS)}"
            )
        self.config = config
        self.acceleration = acceleration
        self.model_dir = Path(config.model_dir)
        self.detector: ScrfdDetector | YuNetDetector | None = None
        self.embedder: ArcFaceEmbedder | SFaceEmbedder | None = None
        self._load_lock = threading.Lock()

    @property
    def model_id(self) -> str:
        det = DETECTOR_MODELS[self.config.detector]
        rec = RECOGNIZER_MODELS[self.config.recognizer]
        return f"{self.config.detector}:{det.sha256[:12]}+{self.config.recognizer}:{rec.sha256[:12]}"

    @property
    def ready(self) -> bool:
        return self.detector is not None and self.embedder is not None

    @property
    def detector_provider(self) -> str:
        return session_provider_label(self.detector.session) if self.detector else "unloaded"

    @property
    def recognizer_provider(self) -> str:
        return session_provider_label(self.embedder.session) if self.embedder else "unloaded"

    def prepare_sync(self) -> None:
        with self._load_lock:
            if self.ready:
                return
            det_path = ensure_face_model(
                DETECTOR_MODELS[self.config.detector], self.model_dir, auto_download=self.config.auto_download
            )
            rec_path = ensure_face_model(
                RECOGNIZER_MODELS[self.config.recognizer], self.model_dir, auto_download=self.config.auto_download
            )
            threads = max(1, int(self.config.threads))
            if _ort_session is _default_ort_session:
                det_sess, _ = create_onnx_session(
                    det_path,
                    threads=threads,
                    acceleration=self.acceleration,
                    allow_cuda=True,
                    allow_migraphx=True,
                    allow_openvino=True,
                    # Both SCRFD exports benefited at Keystone's 640px input size.
                    allow_coreml=self.config.detector != "yunet" and self.config.det_size == 640,
                    label=f"face:{self.config.detector}",
                    npu_graph=(
                        NpuGraph("scrfd", self.config.det_size, mean=127.5, std=128.0)
                        if self.config.detector != "yunet" else None
                    ),
                )
                rec_sess, _ = create_onnx_session(
                    rec_path,
                    threads=threads,
                    acceleration=self.acceleration,
                    allow_cuda=True,
                    allow_migraphx=True,
                    allow_openvino=True,
                    allow_coreml=self.config.recognizer == "w600k_r50",
                    label=f"face:{self.config.recognizer}",
                )
            else:
                det_sess = _ort_session(det_path, threads)
                rec_sess = _ort_session(rec_path, threads)
            detector = YuNetDetector if self.config.detector == "yunet" else ScrfdDetector
            embedder = SFaceEmbedder if self.config.recognizer == "sface" else ArcFaceEmbedder
            self.detector, self.embedder = (
                detector(det_sess, input_size=self.config.det_size), embedder(rec_sess),
            )
            LOG.info(
                "Loaded face models %s (%s) + %s (%s) from %s (threads=%d)",
                self.config.detector,
                self.detector_provider,
                self.config.recognizer,
                self.recognizer_provider,
                self.model_dir,
                threads,
            )

    async def prepare(self) -> None:
        await asyncio.to_thread(self.prepare_sync)

    def assess_quality(self, det: FaceDetection) -> None:
        cfg = self.config
        reasons: list[str] = []
        if det.score < cfg.min_det_score:
            reasons.append("low_score")
        if det.face_px < cfg.min_face_px:
            reasons.append("small")
        if abs(det.yaw) > cfg.max_yaw:
            reasons.append("profile")
        if det.sharpness < cfg.min_sharpness:
            reasons.append("blurry")
        det.quality_ok = not reasons
        det.reject_reason = ",".join(reasons)

    def detect(
        self,
        image: Image.Image,
        *,
        regions: Iterable[tuple[float, float, float, float]] | None = None,
        full_frame: bool = True,
        rotations: Sequence[int | float] = (),
    ) -> list[FaceDetection]:
        """Detect faces on the full frame and/or on normalized sub-regions (e.g. person boxes).

        Region passes letterbox a crop into the detector input, which recovers small faces
        that a single full-frame 640px pass would miss. When ``rotations`` is non-empty,
        each non-zero clockwise angle adds one rotated detector pass whose boxes and
        5-point landmarks are mapped back into original image coordinates before NMS.
        Results are de-duplicated by IoU and always expressed in source-image pixels.
        """
        if self.detector is None:
            raise RuntimeError("FaceAnalyzer.prepare() has not been called")
        w, h = image.size
        cfg = self.config
        thr = min(0.5, cfg.min_det_score)
        raw: list[tuple[np.ndarray, float, np.ndarray, float | None, float | None]] = []
        extra_angles: list[float] = []
        if rotations:
            seen_mod: set[float] = set()
            for angle in rotations:
                mod = float(angle) % 360.0
                if mod != 0.0 and mod not in seen_mod:
                    seen_mod.add(mod)
                    extra_angles.append(float(angle))

        def _box_short_side(box: Sequence[float] | np.ndarray) -> float:
            return min(max(0.0, float(box[2] - box[0])), max(0.0, float(box[3] - box[1])))

        def _detect_rotated(
            img: Image.Image, deg: float, offset: tuple[int, int] = (0, 0)
        ) -> None:
            rot_img, inv = rotate_image_cw(img, deg)
            ox, oy = offset
            box_off = np.array([ox, oy, ox, oy], dtype=np.float64) if ox or oy else None
            kps_off = np.array([ox, oy], dtype=np.float64) if ox or oy else None
            for box, score, kps in self.detector.detect(rot_img, score_threshold=thr):  # type: ignore[union-attr]
                mapped = map_rotated_detection(box, kps, inv, img.size)
                if mapped is None:
                    continue
                mbox, mkps = mapped
                if box_off is not None and kps_off is not None:
                    mbox, mkps = mbox + box_off, mkps + kps_off
                raw.append(
                    (
                        mbox,
                        score,
                        mkps,
                        _box_short_side(box),
                        rotated_face_sharpness(img, box, inv),
                    )
                )

        if full_frame:
            raw.extend(
                (box, score, kps, None, None)
                for box, score, kps in self.detector.detect(image, score_threshold=thr)
            )
            for deg in extra_angles:
                _detect_rotated(image, deg)
        for region in regions or ():
            x1 = max(0, int(math.floor(region[0] * w)))
            y1 = max(0, int(math.floor(region[1] * h)))
            x2 = min(w, int(math.ceil(region[2] * w)))
            y2 = min(h, int(math.ceil(region[3] * h)))
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            if (x2 - x1) * (y2 - y1) >= 0.8 * w * h and full_frame:
                continue  # effectively the full frame; already scanned
            crop = image.crop((x1, y1, x2, y2))
            for box, score, kps in self.detector.detect(crop, score_threshold=thr):
                raw.append(
                    (
                        box + np.array([x1, y1, x1, y1]),
                        score,
                        kps + np.array([x1, y1], dtype=np.float64),
                        None,
                        None,
                    )
                )
            if not full_frame:
                for deg in extra_angles:
                    _detect_rotated(crop, deg, (x1, y1))

        if len(raw) > 1:
            if extra_angles:
                # Prefer candidates passing all quality gates (score, size, yaw, sharpness)
                # before raw score so a rejected detection from one orientation cannot
                # suppress a valid face from another.
                def _rotated_rank(
                    cand: tuple[np.ndarray, float, np.ndarray, float | None, float | None],
                ) -> tuple[bool, float]:
                    box, score, kps, det_face_px, det_sharpness = cand
                    face_px = _box_short_side(box)
                    if det_face_px is not None:
                        face_px = min(face_px, det_face_px)
                    sharpness = (
                        det_sharpness if det_sharpness is not None else face_sharpness(image, box)
                    )
                    ok = (
                        score >= cfg.min_det_score
                        and face_px >= cfg.min_face_px
                        and abs(estimate_yaw(kps)) <= cfg.max_yaw
                        and sharpness >= cfg.min_sharpness
                    )
                    return (ok, score)

                raw.sort(key=_rotated_rank, reverse=True)
            else:
                raw.sort(key=lambda r: -r[1])

        kept: list[tuple[np.ndarray, float, np.ndarray, float | None, float | None]] = []
        for cand in raw:
            if all(iou_xyxy(cand[0], k[0]) < 0.4 for k in kept):
                kept.append(cand)

        detections: list[FaceDetection] = []
        for box, score, kps, det_face_px, det_sharpness in kept[: max(1, cfg.max_faces_per_frame)]:
            det = FaceDetection(
                bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                score=score,
                landmarks=kps,
                image_size=(w, h),
                yaw=estimate_yaw(kps),
                detector_face_px=det_face_px,
                detector_sharpness=det_sharpness,
            )
            detections.append(det)
        return detections

    def embed_detections(
        self, image: Image.Image, detections: Sequence[FaceDetection], *, quality_only: bool = True
    ) -> None:
        if self.embedder is None:
            raise RuntimeError("FaceAnalyzer.prepare() has not been called")
        pending: list[tuple[FaceDetection, Image.Image]] = []
        for det in detections:
            det.sharpness = (
                det.detector_sharpness
                if det.detector_sharpness is not None
                else face_sharpness(image, det.bbox)
            )
            self.assess_quality(det)
            if det.quality_ok or not quality_only:
                pending.append((det, align_face(image, det.landmarks)))
        if not pending:
            return
        vectors = self.embedder.embed([a for _, a in pending])
        for (det, _), vec in zip(pending, vectors, strict=True):
            det.embedding = vec

    def detect_and_embed(
        self,
        image: bytes | Image.Image,
        *,
        regions: Iterable[tuple[float, float, float, float]] | None = None,
        full_frame: bool = True,
        quality_only: bool = True,
        rotations: Sequence[int | float] = (),
    ) -> list[FaceDetection]:
        """Detect, align, quality-gate and embed faces (synchronous; call via a thread)."""
        img = load_image(image)
        dets = self.detect(img, regions=regions, full_frame=full_frame, rotations=rotations)
        self.embed_detections(img, dets, quality_only=quality_only)
        return dets


# --------------------------------------------------------------------------------------
# Gallery
# --------------------------------------------------------------------------------------


@dataclass
class GalleryEntry:
    path: str  # relative to gallery_dir
    person: str
    mtime_ns: int
    size: int
    embedding: np.ndarray | None
    status: str  # "ok" | reason for rejection
    face_px: float = 0.0
    score: float = 0.0


@dataclass
class GalleryPerson:
    name: str
    templates: np.ndarray  # (n, 512)
    centroid: np.ndarray  # (512,)
    sources: list[str]


def _valid_person_dir(p: Path) -> bool:
    return p.is_dir() and not p.name.startswith(".") and bool(p.name.strip())


def _scan_gallery_files(gallery_dir: Path) -> list[tuple[str, str, int, int]]:
    """Return sorted (relpath, person, mtime_ns, size) for every reference image."""
    found: list[tuple[str, str, int, int]] = []
    if not gallery_dir.is_dir():
        return found
    for person_dir in sorted(gallery_dir.iterdir()):
        if not _valid_person_dir(person_dir):
            continue
        for f in sorted(person_dir.iterdir()):
            if f.name.startswith(".") or not f.is_file() or f.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            st = f.stat()
            found.append((f"{person_dir.name}/{f.name}", person_dir.name, st.st_mtime_ns, st.st_size))
    return found


def _encode_vec(vec: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")


def _decode_vec(raw: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(raw), dtype=np.float32)
    if arr.shape != (FACE_EMBED_DIM,):
        raise ValueError("bad cached vector")
    return arr.copy()


def select_reference_face(
    detections: Sequence[FaceDetection], *, dominance: float = 0.6
) -> tuple[FaceDetection | None, str]:
    """Pick the single dominant face in a reference photo, or explain why none qualifies."""
    if not detections:
        return None, "no_face"
    ranked = sorted(detections, key=lambda d: d.width * d.height, reverse=True)
    best = ranked[0]
    if len(ranked) > 1:
        second = ranked[1]
        if second.width * second.height >= dominance * best.width * best.height:
            return None, "multiple_faces"
    return best, "ok"


class FaceGallery:
    """Known-faces gallery: ``<gallery_dir>/<Person Name>/*.{jpg,jpeg,png,webp}``.

    Embeddings are cached on disk keyed by (relpath, mtime_ns, size, model id) and the
    gallery re-syncs automatically (throttled) whenever files are added/changed/removed.
    """

    def __init__(self, config: FacesConfig, analyzer: FaceAnalyzer) -> None:
        self.config = config
        self.analyzer = analyzer
        self.gallery_dir = Path(config.gallery_dir)
        self.cache_path = self.gallery_dir / ".cache" / "embeddings.json"
        self.entries: dict[str, GalleryEntry] = {}
        self.people: dict[str, GalleryPerson] = {}
        self._signature = ""
        self._last_check = 0.0
        self._lock = threading.RLock()
        self.last_sync_ms = 0
        self.last_error: str | None = None
        self._names_pattern: re.Pattern[str] | None = None

    # -- persistence ---------------------------------------------------------------

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}
        except OSError as exc:
            LOG.warning("Could not read face gallery cache %s: %s", self.cache_path, exc)
            return {}
        if raw.get("version") != CACHE_VERSION or raw.get("model") != self.analyzer.model_id:
            return {}
        entries = raw.get("entries")
        return entries if isinstance(entries, dict) else {}

    def _save_cache(self) -> None:
        payload = {
            "version": CACHE_VERSION,
            "model": self.analyzer.model_id,
            "entries": {
                rel: {
                    "person": e.person,
                    "mtime_ns": e.mtime_ns,
                    "size": e.size,
                    "status": e.status,
                    "face_px": round(e.face_px, 1),
                    "score": round(e.score, 4),
                    "embedding": _encode_vec(e.embedding) if e.embedding is not None else None,
                }
                for rel, e in self.entries.items()
            },
        }
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(self.cache_path.parent, 0o700)
            tmp = self.cache_path.with_suffix(".json.part")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.chmod(tmp, 0o600)
            tmp.replace(self.cache_path)
        except OSError as exc:
            LOG.warning("Could not write face gallery cache %s: %s", self.cache_path, exc)

    # -- syncing ---------------------------------------------------------------------

    @staticmethod
    def _signature_of(files: list[tuple[str, str, int, int]]) -> str:
        h = hashlib.sha1()
        for rel, _person, mtime, size in files:
            h.update(f"{rel}\0{mtime}\0{size}\n".encode())
        return h.hexdigest()

    def _embed_reference(self, path: Path) -> tuple[np.ndarray | None, str, float, float]:
        try:
            img = load_image(path)
        except Exception as exc:
            return None, f"unreadable:{type(exc).__name__}", 0.0, 0.0
        dets = self.analyzer.detect(img, full_frame=True)
        best, reason = select_reference_face(dets)
        if best is None:
            return None, reason, 0.0, 0.0
        self.analyzer.embed_detections(img, [best], quality_only=False)
        if best.face_px < self.config.min_reference_face_px:
            return None, "small", best.face_px, best.score
        if best.score < self.config.min_det_score:
            return None, "low_score", best.face_px, best.score
        if best.sharpness < self.config.min_sharpness:
            return None, "blurry", best.face_px, best.score
        if best.embedding is None:
            return None, "no_embedding", best.face_px, best.score
        return best.embedding, "ok", best.face_px, best.score

    def sync(self, *, force: bool = False) -> bool:
        """Re-scan the gallery; returns True when templates changed."""
        with self._lock:
            files = _scan_gallery_files(self.gallery_dir)
            signature = self._signature_of(files)
            self._last_check = time.monotonic()
            if not force and signature == self._signature and self._signature:
                return False
            if not self.analyzer.ready:
                self.analyzer.prepare_sync()
            cached = {} if force else self._load_cache()
            new_entries: dict[str, GalleryEntry] = {}
            embedded = 0
            for rel, person, mtime, size in files:
                prev = cached.get(rel)
                if (
                    prev
                    and prev.get("mtime_ns") == mtime
                    and prev.get("size") == size
                    and prev.get("person") == person
                ):
                    try:
                        vec = _decode_vec(prev["embedding"]) if prev.get("embedding") else None
                        new_entries[rel] = GalleryEntry(
                            rel, person, mtime, size, vec, str(prev.get("status") or "ok"),
                            float(prev.get("face_px") or 0.0), float(prev.get("score") or 0.0),
                        )
                        continue
                    except (ValueError, KeyError, TypeError):
                        pass
                vec, status, face_px, score = self._embed_reference(self.gallery_dir / rel)
                embedded += 1
                if status != "ok":
                    LOG.warning("Face gallery: skipping %s (%s)", rel, status)
                new_entries[rel] = GalleryEntry(rel, person, mtime, size, vec, status, face_px, score)
            self.entries = new_entries
            self._rebuild_people()
            self._signature = signature
            self.last_sync_ms = int(time.time() * 1000)
            self.last_error = None
            self._save_cache()
            LOG.info(
                "Face gallery synced: %d people, %d templates (%d newly embedded, %d rejected)",
                len(self.people),
                sum(len(p.templates) for p in self.people.values()),
                embedded,
                sum(1 for e in self.entries.values() if e.status != "ok"),
            )
            return True

    def maybe_refresh(self) -> None:
        """Cheap throttled stat-scan; re-embeds only when files changed."""
        interval = max(1.0, float(self.config.refresh_interval_seconds))
        if (time.monotonic() - self._last_check) < interval:
            return
        try:
            self.sync()
        except Exception as exc:  # keep serving the previous gallery
            self.last_error = str(exc)
            LOG.warning("Face gallery refresh failed: %s", exc)

    def _rebuild_people(self) -> None:
        grouped: dict[str, list[tuple[str, np.ndarray]]] = {}
        for rel, e in self.entries.items():
            if e.status == "ok" and e.embedding is not None:
                grouped.setdefault(e.person, []).append((rel, e.embedding))
        people: dict[str, GalleryPerson] = {}
        for name, items in grouped.items():
            templates = np.stack([v for _, v in items]).astype(np.float32)
            centroid = templates.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            centroid = centroid / norm if norm > 0 else centroid
            people[name] = GalleryPerson(name, templates, centroid, [r for r, _ in items])
        self.people = people
        self._names_pattern = compile_names_pattern(people)

    # -- matching --------------------------------------------------------------------

    @property
    def names(self) -> list[str]:
        return sorted(self.people)

    def score(self, embedding: np.ndarray) -> list[PersonScore]:
        """Per-person scores sorted best-first.

        score = (mean of the top-k template similarities + centroid similarity) / 2 with
        k = min(top_k, templates). Averaging rewards consistent agreement with several
        references rather than one lucky template, which keeps strangers from matching.
        """
        e = np.asarray(embedding, dtype=np.float32).reshape(-1)
        out: list[PersonScore] = []
        with self._lock:
            people = list(self.people.values())
        k_cfg = max(1, int(self.config.top_k))
        for p in people:
            sims = p.templates @ e
            k = min(k_cfg, len(sims))
            topk = float(np.sort(sims)[-k:].mean())
            cen = float(p.centroid @ e)
            out.append(PersonScore(p.name, (topk + cen) / 2.0, float(sims.max()), topk, cen))
        out.sort(key=lambda s: s.score, reverse=True)
        return out

    def match(self, det: FaceDetection, *, frame_ts: int | None = None) -> FaceMatch | None:
        """Return a confirmed FaceMatch, or None for unknown/ambiguous faces."""
        if det.embedding is None or not det.quality_ok:
            return None
        scores = self.score(det.embedding)
        return decide_match(
            scores,
            det,
            min_similarity=self.config.min_similarity,
            min_margin=self.config.min_margin,
            frame_ts=frame_ts,
        )

    def redact_names(self, text: str, replacement: str = "a person") -> str:
        """Replace any gallery name in ``text`` (used to keep names out of shared context)."""
        return redact_names(text, replacement=replacement, pattern=self._names_pattern)

    def mentioned_names(self, text: str) -> set[str]:
        pat = self._names_pattern
        if not text or pat is None:
            return set()
        return find_mentioned_names(text, self.people, pattern=pat)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            per_person = {
                name: len(p.templates) for name, p in sorted(self.people.items())
            }
            rejected = {
                rel: e.status for rel, e in sorted(self.entries.items()) if e.status != "ok"
            }
        return {
            "people": len(per_person),
            "templates": sum(per_person.values()),
            "perPerson": per_person,
            "rejected": rejected,
            "lastSyncMs": self.last_sync_ms,
            "lastError": self.last_error,
        }


def decide_match(
    scores: Sequence[PersonScore],
    det: FaceDetection,
    *,
    min_similarity: float,
    min_margin: float,
    frame_ts: int | None = None,
) -> FaceMatch | None:
    """Accept the top identity only if it clears both the absolute and the margin threshold."""
    if not scores:
        return None
    best = scores[0]
    runner = scores[1] if len(scores) > 1 else None
    margin = best.score - (runner.score if runner else 0.0)
    if best.score < min_similarity or margin < min_margin:
        return None
    return FaceMatch(
        name=best.name,
        similarity=best.score,
        margin=margin,
        detection=det,
        best_template=best.best_template,
        centroid=best.centroid,
        runner_up=runner.name if runner else "",
        frame_ts=frame_ts,
    )


def summarize_matches(matches: Sequence[FaceMatch]) -> list[Identity]:
    """Collapse per-frame matches into one Identity per name (best similarity wins)."""
    by_name: dict[str, Identity] = {}
    for m in matches:
        cur = by_name.get(m.name)
        if cur is None:
            by_name[m.name] = Identity(m.name, "face", m.similarity, m.margin, 1)
        else:
            cur.faces += 1
            if m.similarity > cur.similarity:
                cur.similarity = m.similarity
                cur.margin = m.margin
    return sorted(by_name.values(), key=lambda i: -i.similarity)


# --------------------------------------------------------------------------------------
# Protect-native identity extraction (forward compatible)
# --------------------------------------------------------------------------------------

_NATIVE_NAME_KEYS = ("matchedName", "faceName", "groupName", "licensePlateName", "plateName")
_NATIVE_META_KEYS = ("faceMeta", "personMeta", "vehicleMeta", "roiMeta", "thumbnailMeta")


def normalize_plate(raw: str) -> str:
    """Normalize a license plate string for lookup (uppercase alphanumeric only)."""
    return "".join(ch for ch in raw.upper() if ch.isalnum())


def extract_native_identities(
    payload: dict[str, Any],
    *,
    known_vehicles: dict[str, str] | None = None,
) -> list[Identity]:
    """Carry through any identity names Protect attaches to recognizeKeyFrames metadata.

    Maps recognized vehicle license plates through ``known_vehicles`` when configured
    (e.g. ``{"ABC1234": "Alice's white sedan"}``) because Protect 7.3 forwards raw plate
    strings without the console's friendly vehicle label.
    """
    seen: dict[str, Identity] = {}
    for key in _NATIVE_META_KEYS:
        meta = payload.get(key)
        if not isinstance(meta, list):
            continue
        for item in meta[:256]:
            if not isinstance(item, dict):
                continue
            rois = item.get("roi")
            for roi in (rois if isinstance(rois, list) else [rois])[:64]:
                if not isinstance(roi, dict):
                    continue
                attrs = roi.get("attributes") if isinstance(roi.get("attributes"), dict) else {}
                obj = str(roi.get("objectType") or attrs.get("objectType") or "").lower()
                for src in (roi, attrs):
                    for nk in _NATIVE_NAME_KEYS:
                        val = src.get(nk)
                        if isinstance(val, str):
                            name = " ".join(val.split())[:64]
                            if name and name.lower() not in {"unknown", "person", "face", "vehicle"}:
                                is_vehicle = (
                                    key == "vehicleMeta" or "plate" in nk.lower() or obj == "vehicle"
                                )
                                if is_vehicle and known_vehicles:
                                    mapped = known_vehicles.get(normalize_plate(name))
                                    if mapped:
                                        name = mapped
                                seen.setdefault(
                                    name,
                                    Identity(name, "protect", kind="vehicle" if is_vehicle else "person"),
                                )
    return list(seen.values())


# --------------------------------------------------------------------------------------
# Service facade used by the worker
# --------------------------------------------------------------------------------------


class FaceRecognizer:
    """Thread-safe facade combining FaceAnalyzer + FaceGallery for event processing."""

    def __init__(
        self,
        config: FacesConfig,
        *,
        acceleration: AccelerationConfig | None = None,
    ) -> None:
        self.config = config
        self.acceleration = acceleration
        self.analyzer = FaceAnalyzer(config, acceleration=acceleration)
        self.gallery = FaceGallery(config, self.analyzer)
        self.ready = False
        self.last_error: str | None = None
        self.events_scanned = 0
        self.faces_matched = 0
        self.rejected_reasons: Counter[str] = Counter()

    async def prepare(self) -> None:
        await asyncio.to_thread(self._prepare_sync)

    def _prepare_sync(self) -> None:
        self.analyzer.prepare_sync()
        self.gallery.sync()
        self.ready = True

    @property
    def native_protect(self) -> bool:
        return bool(self.config.native_protect)

    def _scan_image(
        self,
        img: Image.Image,
        data: bytes,
        ts: int | None,
        regions: Sequence[tuple[float, float, float, float]],
        *,
        rotations: Sequence[int | float] = (),
    ) -> tuple[list[FaceDetection], list[DetectedFace]]:
        """Detect + embed one frame; returns (all detections, quality faces with gallery matches)."""
        dets = self.analyzer.detect(img, regions=regions, full_frame=True, rotations=rotations)
        self.analyzer.embed_detections(img, dets, quality_only=True)
        faces = [
            DetectedFace(det, data, ts, self.gallery.match(det, frame_ts=ts))
            for det in dets
            if det.quality_ok and det.embedding is not None
        ]
        return dets, faces

    def detect_faces_in_frame(
        self,
        image_bytes: bytes,
        regions: Sequence[tuple[float, float, float, float]] = (),
        *,
        frame_ts: int | None = None,
        rotations: Sequence[int | float] = (),
    ) -> list[DetectedFace]:
        """Quality faces (with 512-dim embeddings) in one frame; works with an empty gallery."""
        if not self.ready:
            return []
        self.gallery.maybe_refresh()
        _dets, faces = self._scan_image(
            load_image(image_bytes), image_bytes, frame_ts, regions, rotations=rotations
        )
        return faces

    # Name used by the AI Port pipeline (kept as an alias for readability at call sites).
    detect_and_embed_frame = detect_faces_in_frame

    def analyze_frames_sync(
        self,
        frames: Sequence[tuple[int | None, bytes, Sequence[tuple[float, float, float, float]]]],
        *,
        rotations: Sequence[int | float] = (),
    ) -> FaceEventResult:
        """Scan (timestamp, jpeg, person_regions) frames and match quality faces."""
        started = time.monotonic()
        self.gallery.maybe_refresh()
        result = FaceEventResult()
        for ts, data, regions in frames:
            try:
                img = load_image(data)
            except Exception as exc:
                LOG.debug("Face scan skipped undecodable frame: %s", exc)
                continue
            dets, faces = self._scan_image(img, data, ts, regions, rotations=rotations)
            result.frames_scanned += 1
            result.detections += len(dets)
            for det in dets:
                if not det.quality_ok:
                    for reason in (r for r in det.reject_reason.split(",") if r):
                        result.rejected_reasons[reason] = result.rejected_reasons.get(reason, 0) + 1
            for face in faces:
                result.quality_faces += 1
                result.faces.append(face)
                if face.match is None:
                    result.unknown_quality_faces += 1
                else:
                    result.matches.append(face.match)
        result.elapsed_ms = round((time.monotonic() - started) * 1000)
        # A completed scan means the models work again; callers set last_error on failure.
        self.last_error = None
        self.events_scanned += 1
        self.faces_matched += len(result.matches)
        if result.rejected_reasons:
            self.rejected_reasons.update(result.rejected_reasons)
        return result

    async def analyze_frames(
        self,
        frames: Sequence[tuple[int | None, bytes, Sequence[tuple[float, float, float, float]]]],
        *,
        rotations: Sequence[int | float] = (),
    ) -> FaceEventResult:
        return await asyncio.to_thread(self.analyze_frames_sync, frames, rotations=rotations)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "ready": self.ready,
            "detector": self.config.detector,
            "recognizer": self.config.recognizer,
            "detectorProvider": self.analyzer.detector_provider,
            "recognizerProvider": self.analyzer.recognizer_provider,
            "minSimilarity": self.config.min_similarity,
            "minMargin": self.config.min_margin,
            "nativeProtect": self.native_protect,
            "eventsScanned": self.events_scanned,
            "facesMatched": self.faces_matched,
            "rejectedReasons": dict(sorted(self.rejected_reasons.items())),
            "lastError": self.last_error,
            **({"gallery": self.gallery.stats()} if self.ready else {}),
        }
