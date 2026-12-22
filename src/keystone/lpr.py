"""Local license plate recognition (plate detector + plate OCR) for native UniFi Protect LPR.

Pure ONNX pipeline (``onnxruntime`` + ``numpy`` + ``Pillow``), shared by the AI Key worker
(``supportLicensePlateRecognition`` / ``recognize-anything`` ``lpr`` multipart part) and the
virtual AI Port (``EventSmartDetect`` vehicle ``matchedName``).

Models (both permissively licensed, downloaded at runtime, SHA-256 pinned, never in git):

* Plate detector: YOLOX (Megvii-BaseDetection/YOLOX, Apache-2.0) single-class plate detectors.
  ``yolox_tiny`` = open-lpr ``plate_yolox_tiny_640.onnx`` (faisalthaheem/open-lpr-models,
  Apache-2.0, trained with the YOLOX codebase; Ultralytics/GPL YOLO code is not used).
  ``yolox_s`` = Autolane ``yolox_plates_s.onnx`` (autolane/yolox-s-alpr, Apache-2.0, YOLOX-S
  fine-tuned on ~20k US plates).
* Plate OCR: fast-plate-ocr ``cct-*-v2-global`` (ankandrew/fast-plate-ocr, MIT): fixed 10-slot
  classifier over ``0-9A-Z_``; input uint8 RGB NHWC ``[N, 64, 128, 3]``; outputs ``plate``
  ``[N, 10, 37]`` softmax probabilities and ``region`` ``[N, 66]``.

The YOLOv9 plate detectors from ankandrew/open-image-models are intentionally NOT used: their
maintainer confirmed they were trained/exported with a fork of the GPL-3.0 WongKinYiu/yolov9 code.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import threading
import time
import urllib.request
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .config import AccelerationConfig, LprConfig

from .config import normalize_camera_id
from .enhancer import enhance_plate_crop, laplacian_variance
from .npu_runtime import NpuGraph
from .ort_runtime import create_onnx_session, session_provider_label

LOG = logging.getLogger(__name__)

USER_AGENT = "keystone-lpr/1.0"

# Plate snapshot tracker IDs uploaded in the ``lpr`` multipart part. Kept far away from Protect's
# own tracker IDs, the ``ram`` searchSnapshots keys, and face snapshots (910_000+).
LPR_TRACKER_ID_BASE = 920_000
# AI Port stops re-scanning a vehicle track once a read at least this confident is locked in.
LPR_LOCK_CONFIDENCE = 0.88
LPR_TOP_K = 3
STATIONARY_PLATE_IOU = 0.45
STATIONARY_PLATE_MAX_SHIFT = 0.05
STATIONARY_PLATE_MAX_EDITS = 2
STATIONARY_PLATE_CHARS_PER_EDIT = 3
STATIONARY_PLATE_MAX_TEXTS = 8
STATIONARY_PLATE_MAX_ENTRIES = 512


@dataclass(frozen=True)
class LprModelSpec:
    key: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str
    source: str
    input_size: int = 640
    decoded: bool = True  # YOLOX export already applied grid/stride decoding


# --------------------------------------------------------------------------------------------
# Pinned plate detectors. Hugging Face ``resolve/<commit>`` URLs are immutable.
# --------------------------------------------------------------------------------------------
_OPEN_LPR_COMMIT = "aed0df35ec2891c5a90437041ebeadb592cc516b"
_AUTOLANE_COMMIT = "72332940134a1afd244576e09f84dc8fe94414a2"

PLATE_DETECTORS: dict[str, LprModelSpec] = {
    "yolox_tiny": LprModelSpec(
        key="yolox_tiny",
        filename="plate_yolox_tiny_640.onnx",
        url=(
            "https://huggingface.co/faisalthaheem/open-lpr-models/resolve/"
            f"{_OPEN_LPR_COMMIT}/onnx/plate_yolox_tiny_640.onnx"
        ),
        sha256="e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9",
        size=20_183_226,
        license="Apache-2.0",
        source=f"faisalthaheem/open-lpr-models@{_OPEN_LPR_COMMIT[:12]}",
        decoded=True,
    ),
    "yolox_s": LprModelSpec(
        key="yolox_s",
        filename="yolox_plates_s.onnx",
        url=(
            "https://huggingface.co/autolane/yolox-s-alpr/resolve/"
            f"{_AUTOLANE_COMMIT}/yolox_plates_s.onnx"
        ),
        sha256="f9302f8c9a951861cf5e1266951d3962ce299b6636e73fa32032ffe38fe90ee7",
        size=35_753_707,
        license="Apache-2.0",
        source=f"autolane/yolox-s-alpr@{_AUTOLANE_COMMIT[:12]}",
        decoded=False,
    ),
}

# --------------------------------------------------------------------------------------------
# Pinned plate OCR models (GitHub release assets, immutability enforced by SHA-256; the digests
# match the release's published asset digests).
# --------------------------------------------------------------------------------------------
_FPO_RELEASE = "https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates"

PLATE_OCR_MODELS: dict[str, LprModelSpec] = {
    "cct_s_v2": LprModelSpec(
        key="cct_s_v2",
        filename="cct_s_v2_global.onnx",
        url=f"{_FPO_RELEASE}/cct_s_v2_global.onnx",
        sha256="384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b",
        size=5_262_230,
        license="MIT",
        source="ankandrew/fast-plate-ocr@arg-plates",
    ),
    "cct_xs_v2": LprModelSpec(
        key="cct_xs_v2",
        filename="cct_xs_v2_global.onnx",
        url=f"{_FPO_RELEASE}/cct_xs_v2_global.onnx",
        sha256="8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44",
        size=3_344_292,
        license="MIT",
        source="ankandrew/fast-plate-ocr@arg-plates",
    ),
}

# cct_*_v2_global_plate_config.yaml (identical for s/xs)
OCR_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
OCR_PAD_CHAR = "_"
OCR_MAX_SLOTS = 10
OCR_IMG_H = 64
OCR_IMG_W = 128
# ``plate_regions`` of cct_*_v2_global_plate_config.yaml, in region head order
OCR_REGIONS = (
    "Albania", "Andorra", "Argentina", "Armenia", "Australia", "Austria", "Azerbaijan", "Bahrain",
    "Belarus", "Belgium", "Bosnia and Herzegovina", "Brazil", "Bulgaria", "Cambodia", "Canada",
    "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia", "Finland", "France", "Georgia",
    "Germany", "Gibraltar", "Greece", "Guernsey", "Hungary", "Iceland", "Indonesia", "Ireland",
    "Israel", "Italy", "Latvia", "Liechtenstein", "Lithuania", "Luxembourg", "Malaysia", "Malta",
    "Mexico", "Moldova", "Monaco", "Montenegro", "Netherlands", "New Zealand", "North Macedonia",
    "Norway", "Poland", "Portugal", "Qatar", "Romania", "San Marino", "Serbia", "Singapore",
    "Slovakia", "Slovenia", "Spain", "Sweden", "Switzerland", "Thailand", "Turkey",
    "United States", "Ukraine", "United Kingdom", "Vietnam", "Unknown",
)

DEFAULT_DETECTOR = "yolox_tiny"
DEFAULT_OCR_MODEL = "cct_s_v2"


def normalize_detector(name: str) -> str:
    key = (name or DEFAULT_DETECTOR).strip().lower().replace("-", "_")
    if key not in PLATE_DETECTORS:
        raise ValueError(f"lpr.detector must be one of {sorted(PLATE_DETECTORS)} (got {name!r})")
    return key


def normalize_ocr_model(name: str) -> str:
    key = (name or DEFAULT_OCR_MODEL).strip().lower().replace("-", "_")
    if key not in PLATE_OCR_MODELS:
        raise ValueError(f"lpr.ocr_model must be one of {sorted(PLATE_OCR_MODELS)} (got {name!r})")
    return key


# --------------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------------


def normalize_plate_text(raw: str, *, min_chars: int = 3, max_chars: int = 10) -> str:
    """Uppercase alphanumerics only; ``""`` for too-short/too-long or single-repeated-char noise."""
    text = "".join(ch for ch in str(raw or "").upper() if ch.isascii() and ch.isalnum())
    if not min_chars <= len(text) <= max_chars:
        return ""
    if len(set(text)) == 1:
        return ""
    return text


def plate_names_top_k(candidates: Sequence[tuple[str, float]]) -> list[str]:
    """Protect ``namesTopK``: flat ``[plate1, "0.920000", plate2, "0.051000", ...]`` (strings only)."""
    out: list[str] = []
    for name, conf in candidates:
        out.append(str(name))
        out.append(f"{float(conf):.6f}")
    return out


def plate_top_k_candidates(candidates: Sequence[tuple[str, float]]) -> list[dict[str, Any]]:
    """Protect ``topKCandidate``: ``[{"name": plate, "confidence": 0..1 float}, ...]``."""
    return [
        {"name": str(name), "confidence": round(float(conf), 6)} for name, conf in candidates
    ]


def plate_recognition_attrs(
    object_type: str,
    text: str,
    candidates: Sequence[tuple[str, float]],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attribute block understood by Protect's ``VehicleRecognizer`` (``matchedName`` etc.)."""
    attrs: dict[str, Any] = {
        "matchedName": text,
        "namesTopK": plate_names_top_k(candidates),
        "objectType": object_type,
        "topKCandidate": plate_top_k_candidates(candidates),
    }
    if extra:
        attrs.update(extra)
    return attrs


def decode_plate_slots(
    probs: np.ndarray,
    *,
    top_k: int = LPR_TOP_K,
    beam_width: int = 8,
    min_chars: int = 3,
    max_chars: int = 10,
) -> list[tuple[str, float]]:
    """Beam-search the per-slot softmax ``[slots, len(alphabet)]`` into top-K plate strings.

    Confidence is the geometric mean of the chosen slot probabilities (pad slots included,
    so the predicted *length* is part of the confidence). Candidates that normalize to the
    same text are merged (highest confidence wins); invalid strings are dropped.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != len(OCR_ALPHABET):
        raise ValueError(f"unexpected OCR output shape {p.shape}")
    logp = np.log(np.clip(p, 1e-9, 1.0))
    beams: list[tuple[float, str]] = [(0.0, "")]
    per_slot = min(len(OCR_ALPHABET), max(2, beam_width))
    for slot in range(p.shape[0]):
        top = np.argsort(-logp[slot])[:per_slot]
        grown = [(score + float(logp[slot, ci]), seq + OCR_ALPHABET[ci]) for score, seq in beams for ci in top]
        grown.sort(key=lambda b: -b[0])
        beams = grown[:beam_width]
    n_slots = max(1, p.shape[0])
    merged: dict[str, float] = {}
    for score, seq in beams:
        text = normalize_plate_text(seq.replace(OCR_PAD_CHAR, ""), min_chars=min_chars, max_chars=max_chars)
        if not text:
            continue
        conf = math.exp(score / n_slots)
        if conf > merged.get(text, -1.0):
            merged[text] = conf
    ranked = sorted(merged.items(), key=lambda kv: -kv[1])
    return [(t, float(c)) for t, c in ranked[: max(1, top_k)]]


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


@dataclass
class PlateDetection:
    text: str
    confidence: float  # OCR confidence 0..1
    det_score: float  # plate detector score 0..1
    box_norm: tuple[float, float, float, float]  # x1, y1, x2, y2 in 0..1 of the full frame
    box_1000: tuple[int, int, int, int]  # x, y, w, h in Protect 0..1000 coords
    candidates: list[tuple[str, float]] = field(default_factory=list)
    crop_jpeg: bytes = b""
    timestamp_ms: int | None = None
    vehicle_tracker_id: int | None = None
    crop_quality: float | None = None  # measured before thumbnail compression or enhancement
    observed_boxes: tuple[tuple[float, float, float, float], ...] = ()
    # OCR softmax rows ``[len(text), len(OCR_ALPHABET)]`` behind each character of ``text``
    char_probs: np.ndarray | None = field(default=None, repr=False, compare=False)
    region: str = ""  # OCR region head label (OCR_REGIONS), "" when unavailable
    region_confidence: float = 0.0
    vote_crops: tuple[bytes, ...] = field(default=(), repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plate": self.text,
            "confidence": round(self.confidence, 4),
            "detScore": round(self.det_score, 4),
            "coord": list(self.box_1000),
            "candidates": [[t, round(c, 4)] for t, c in self.candidates],
            "timestamp": self.timestamp_ms,
            "vehicleTrackerId": self.vehicle_tracker_id,
        }


# --------------------------------------------------------------------------------------------
# Plate formats
# --------------------------------------------------------------------------------------------

# Look-alike characters the OCR confuses. A character can have several look-alikes (6 can be
# a misread G or B); slot evidence decides between them.
_CONFUSABLE: dict[str, str] = {
    "0": "OD", "O": "0", "D": "0", "1": "I", "I": "1", "8": "B", "B": "86",
    "5": "S", "S": "5", "2": "Z", "Z": "2", "6": "GB", "G": "6",
}  # fmt: skip
# The region head must agree on one region for most of the vote before a format trusts it.
_REGION_MIN_SHARE = 0.6
# A swap made only because the read is impossible in its region must be the OCR's own runner-up:
# the swapped-in character has to be the most likely letter (or digit) at that position, with at
# least this probability averaged over the reads. On consistent reads the OCR is very sure, so
# the look-alike's share is small (median 0.06% for a correctly read O vs 0) but almost always
# the most likely of its kind; this floor only rules out a slot that gives it nothing at all.
_IMPLIED_MIN_PROB = 1e-4
# That swap also needs a confident region: the reads' region confidence, averaged by vote weight
# with reads of any other region counting as zero. The share above only picks the formats.
_IMPLIED_MIN_REGION = 0.9
_LETTER_SLOTS = np.array([i for i, c in enumerate(OCR_ALPHABET) if c.isalpha()])
_DIGIT_SLOTS = np.array([i for i, c in enumerate(OCR_ALPHABET) if c.isdigit()])
_REGION_UNKNOWN = "Unknown"


@dataclass(frozen=True)
class PlateFormat:
    """Plate layouts one country issues, used to correct look-alike characters.

    ``complete`` means the patterns cover every plate the country issues. A read that matches
    none of them is then a misread, and when the OCR region head agrees on the country, it is
    corrected without needing other frames to have read the right character.
    """

    key: str
    regions: frozenset[str]
    patterns: tuple[re.Pattern[str], ...]
    max_chars: int = OCR_MAX_SLOTS
    complete: bool = False

    def matches(self, text: str) -> bool:
        return len(text) <= self.max_chars and any(p.fullmatch(text) for p in self.patterns)


PLATE_FORMATS: dict[str, PlateFormat] = {
    # Common US serial layouts. Vanity and many state plates fall outside them, so a correction
    # still needs evidence from the reads.
    "us": PlateFormat(
        key="us",
        regions=frozenset({"United States"}),
        patterns=(
            re.compile(
                r"[0-9][A-Z]{3}[0-9]{3}|[0-9][A-Z]{2}[0-9]{4}|[0-9][A-Z][0-9]{5}|[A-Z]{3}[0-9]{4}"
            ),
        ),
    ),
    # Germany, Fahrzeug-Zulassungsverordnung (FZV):
    # https://www.gesetze-im-internet.de/fzv_2023/
    "de": PlateFormat(
        key="de",
        regions=frozenset({"Germany"}),
        patterns=(
            # 1-3 letter district, 1-2 letter group, number 1-9999 (Anlage 1), optional E/H
            re.compile(r"[A-Z]{2,5}[1-9][0-9]{0,3}[EH]?"),
            # Authority, federal and Bundeswehr plates: district and up to six digits (§ 9 (1))
            re.compile(r"[A-Z]{1,3}[1-9][0-9]{0,5}"),
            # Short-term 03/04, red 05/06 and red classic 07 plates: digits only
            re.compile(r"[A-Z]{1,3}0[3-7][0-9]{1,5}"),
            # Export plates: number 1-9999 followed by one letter
            re.compile(r"[A-Z]{1,3}[1-9][0-9]{0,3}[A-Z]"),
            # Diplomatic corps
            re.compile(r"0[0-9]{1,7}"),
        ),
        max_chars=8,  # Anlage 4: at most eight characters, E/H included
        complete=True,
    ),
}
DEFAULT_PLATE_FORMATS = ("us",)
DEFAULT_FORMATS = tuple(PLATE_FORMATS[key] for key in DEFAULT_PLATE_FORMATS)


def normalize_plate_formats(value: str | Iterable[str] | None) -> list[str]:
    """Accept ``"us,de"`` or ``["us", "de"]``; raise ValueError for an unknown format."""
    items = value.split(",") if isinstance(value, str) else list(value or [])
    keys = list(dict.fromkeys(str(item).strip().lower() for item in items if str(item).strip()))
    unknown = [key for key in keys if key not in PLATE_FORMATS]
    if unknown:
        raise ValueError(f"lpr.plate_formats must be among {sorted(PLATE_FORMATS)} (got {unknown})")
    return keys


def resolve_plate_formats(keys: Iterable[str] | None) -> tuple[PlateFormat, ...]:
    return tuple(PLATE_FORMATS[key] for key in normalize_plate_formats(keys))


def _plate_region(votes: Sequence[tuple[PlateDetection, float]]) -> tuple[str, float]:
    """Region the OCR region head agrees on across the weighted reads, or ``""``.

    Also return its averaged confidence: the vote-weighted region confidence, with reads that
    name another region counting as zero.
    """
    support: Counter[str] = Counter()
    for read, weight in votes:
        if read.region:
            support[read.region] += weight * read.region_confidence
    total = sum(weight for _, weight in votes)
    if not support or total <= 0:
        return "", 0.0
    region, share = support.most_common(1)[0]
    if region == _REGION_UNKNOWN or share < _REGION_MIN_SHARE * total:
        return "", 0.0
    return region, share / total


def _likeliest_of_kind(row: np.ndarray, char: str) -> bool:
    """Whether ``char`` is the most likely letter (or digit) in a slot, above the floor."""
    kind = _LETTER_SLOTS if char.isalpha() else _DIGIT_SLOTS
    best = kind[int(np.argmax(row[kind]))]
    return OCR_ALPHABET[best] == char and row[best] >= _IMPLIED_MIN_PROB


def _disambiguate(
    text: str,
    slots: list[Counter[str]],
    probs: np.ndarray | None,
    formats: Sequence[PlateFormat],
    region: str,
    region_confidence: float = 0.0,
) -> tuple[str, bool]:
    """Swap one look-alike character so the text fits a configured plate format.

    A format whose region the OCR named is used alone. Without a region, every configured
    format applies, but only with evidence. A swap needs other reads or beam alternatives
    close to the voted character, unless the format is complete and its region was named with
    an averaged confidence of at least ``_IMPLIED_MIN_REGION``; then the swapped-in character
    must be the OCR's most likely letter (or digit) at that position, with at least
    ``_IMPLIED_MIN_PROB``. When several swaps qualify, the OCR probability (or vote share) must
    favour one twofold.

    Return the text and whether the swap came from that no-evidence path.
    """
    in_region = [f for f in formats if region in f.regions]
    active = in_region if region else list(formats)
    if not active or any(f.matches(text) for f in active):
        return text, False
    readings: dict[str, float] = {}
    implied_readings: set[str] = set()
    for i, char in enumerate(text):
        top = max(slots[i].values())
        for alt in _CONFUSABLE.get(char, ""):
            corrected = text[:i] + alt + text[i + 1:]
            fits = [f for f in active if f.matches(corrected)]
            voted = slots[i][alt] >= 0.8 * top
            if not fits:
                continue
            if not voted:
                implied = (
                    region
                    and region_confidence >= _IMPLIED_MIN_REGION
                    and any(f.complete for f in fits)
                )
                if not implied or probs is None:
                    continue
                if not _likeliest_of_kind(probs[i], alt):
                    continue
                implied_readings.add(corrected)
            share = slots[i][alt] / top
            evidence = float(probs[i, OCR_ALPHABET.index(alt)]) if probs is not None else share
            readings[corrected] = max(evidence, readings.get(corrected, 0.0))
    ranked = sorted(readings.values(), reverse=True)
    if len(ranked) == 1 or (len(ranked) > 1 and ranked[0] > 0 and ranked[0] >= 2 * ranked[1]):
        best = max(readings, key=readings.__getitem__)
        return best, best in implied_readings
    return text, False


_SMALL_PLATE_SIZE = (140, 36)


def is_small_plate_crop(crop: Image.Image) -> bool:
    """Plate crops too small to read reliably as-is; readers also get them upscaled."""
    return crop.width < _SMALL_PLATE_SIZE[0] or crop.height < _SMALL_PLATE_SIZE[1]


def _crop_quality(crop: Image.Image) -> float:
    # Saturating factors keep very large crops or compression noise from dominating.
    sharpness = min(1.0, math.sqrt(laplacian_variance(crop) / 400))
    area = min(1.0, math.sqrt(crop.width * crop.height / math.prod(_SMALL_PLATE_SIZE)))
    return (0.25 + 0.75 * sharpness) * (0.25 + 0.75 * area)


def _vote_weight(read: PlateDetection) -> float:
    quality = read.crop_quality
    if quality is None and read.crop_jpeg:
        try:
            with Image.open(BytesIO(read.crop_jpeg)) as crop:
                quality = _crop_quality(crop)
        except OSError:
            pass
    return read.det_score * read.confidence * (quality if quality is not None else 0.25)


def _consensus(
    votes: Sequence[tuple[PlateDetection, float]],
    formats: Sequence[PlateFormat] | None = None,
) -> PlateDetection | None:
    if not votes:
        return None
    lengths = Counter()
    for read, weight in votes:
        lengths[len(read.text)] += weight
    length = max(lengths, key=lengths.get)
    group = [(read, w) for read, w in votes if len(read.text) == length]
    totals: Counter[str] = Counter()
    slots: list[Counter[str]] = [Counter() for _ in range(length)]
    # Keep beam alternatives out of the independent frame count and the majority vote.
    alternatives: list[Counter[str]] = [Counter() for _ in range(length)]
    probs = np.zeros((length, len(OCR_ALPHABET)))
    probs_weight = 0.0
    for read, weight in group:
        totals[read.text] += weight
        for i, char in enumerate(read.text):
            slots[i][char] += weight
        if read.char_probs is not None and read.char_probs.shape == probs.shape:
            probs += weight * read.char_probs
            probs_weight += weight
        for alt, confidence in read.candidates:
            if len(alt) != length or alt == read.text:
                continue
            diff = [i for i in range(length) if read.text[i] != alt[i]]
            if len(diff) == 1 and alt[diff[0]] in _CONFUSABLE.get(read.text[diff[0]], ""):
                # Beam scores are geometric means over ten slots. Undo the root so
                # a very unlikely slot can't masquerade as a close whole-string score.
                ratio = min(1.0, confidence / read.confidence) ** OCR_MAX_SLOTS
                alternatives[diff[0]][alt[diff[0]]] += weight * ratio

    whole = max(totals, key=totals.get)
    chars = list(whole)
    for i, slot in enumerate(slots):
        char, support = slot.most_common(1)[0]
        if support > lengths[length] / 2:
            chars[i] = char
        slot.update(alternatives[i])
    voted = "".join(chars)
    text, implied = _disambiguate(
        voted,
        slots,
        probs / probs_weight if probs_weight > 0 else None,
        DEFAULT_FORMATS if formats is None else formats,
        *_plate_region(votes),
    )
    # A no-evidence swap is an inference that every read disagrees with equally, so agreement is
    # measured against the voted text and the swap can't cost the read its AI Port lock. A swap
    # backed by other reads or beams is measured against the corrected text, as before.
    reference = voted if implied else text

    # Keep a real observation's crop, timestamp and geometry together. Prefer an
    # exact read, or the closest supporting frame for a reconstructed string.
    def matches(read: PlateDetection) -> int:
        return sum(a == b for a, b in zip(read.text, reference, strict=True))

    best, _ = max(group, key=lambda pair: (matches(pair[0]), pair[1]))
    agreement = sum(w * matches(read) / length for read, w in group) / sum(lengths.values())
    confidence = best.confidence * agreement
    # Modest, bounded corroboration bonus for repeated independent whole-string reads.
    exact = sum(read.text == reference for read, _ in group)
    share = totals[reference] / sum(lengths.values())
    if exact >= 2 and share > 0.5:
        confidence = best.confidence + (1 - best.confidence) * share * min(0.45, (exact - 1) * 0.20)
    confidence = min(1.0, confidence)
    candidates: dict[str, float] = {}
    for read, _ in votes:
        for name, score in [(read.text, read.confidence), *read.candidates]:
            candidates[name] = max(score, candidates.get(name, 0.0))
    ranked = sorted(candidates.items(), key=lambda item: -item[1])
    top = [(text, confidence)] + [(alt, c) for alt, c in ranked if alt != text][:LPR_TOP_K - 1]
    observed = tuple(read.box_norm for read, _ in group if matches(read) >= max(1, length - 1))
    return replace(best, text=text, confidence=confidence, candidates=top, observed_boxes=observed or (best.box_norm,))


def aggregate_plate_reads(
    reads: Iterable[PlateDetection], formats: Sequence[PlateFormat] | None = None
) -> PlateDetection | None:
    """Vote observations of one vehicle, one read per frame. Return None without evidence."""
    votes = [(read, _vote_weight(read)) for read in reads if read.text]
    return _consensus([(read, w) for read, w in votes if w > 0], formats)


class PlateVoteTracker:
    """Rolling window for one tracked vehicle. Call add once per frame."""

    def __init__(self, max_reads: int = 16, formats: Sequence[PlateFormat] | None = None) -> None:
        if max_reads < 1:
            raise ValueError("max_reads must be positive")
        self._votes: deque[tuple[PlateDetection, float]] = deque(maxlen=max_reads)
        self._formats = formats

    def add(self, read: PlateDetection) -> None:
        weight = _vote_weight(read)
        if read.text and weight > 0:
            self._votes.append((read, weight))

    def consensus(self) -> PlateDetection | None:
        return _consensus(list(self._votes), self._formats)


@dataclass
class PlateEventResult:
    plates: list[PlateDetection] = field(default_factory=list)
    suppressed_plates: list[PlateDetection] = field(default_factory=list)
    frames_scanned: int = 0
    detections: int = 0
    infer_ms: int = 0
    pre_process_ms: int = 0
    elapsed_ms: int = 0

    @property
    def best(self) -> PlateDetection | None:
        return max(self.plates, key=lambda p: p.confidence, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "framesScanned": self.frames_scanned,
            "detections": self.detections,
            "plates": [p.to_dict() for p in self.plates],
            "elapsedMs": self.elapsed_ms,
        }


# --------------------------------------------------------------------------------------------
# Model download / verification
# --------------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def ensure_lpr_model(
    spec: LprModelSpec,
    model_dir: Path,
    *,
    auto_download: bool,
    downloader: Callable[[str, Path], None] | None = None,
) -> Path:
    """Return a SHA-256-verified model path, downloading atomically (``.part`` -> rename)."""
    target = Path(model_dir) / spec.filename
    if target.is_file():
        digest = _sha256_file(target)
        if digest == spec.sha256:
            return target
        LOG.warning("LPR model %s has unexpected SHA-256 %s; re-fetching", target, digest)
        target.unlink()
    if not auto_download:
        raise FileNotFoundError(f"Missing LPR model {target} (lpr.auto_download is false)")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    LOG.info("Downloading LPR model %s -> %s", spec.url, target)
    try:
        (downloader or _download)(spec.url, part)
        digest = _sha256_file(part)
        if digest != spec.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {spec.filename}: got {digest}, expected {spec.sha256}"
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------


def _norm_box(box: Sequence[float]) -> tuple[float, float, float, float] | None:
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
    if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
        return None
    return x1, y1, x2, y2


def _pad_box(box: tuple[float, float, float, float], pad_x: float, pad_y: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * pad_x
    dy = (y2 - y1) * pad_y
    return max(0.0, x1 - dx), max(0.0, y1 - dy), min(1.0, x2 + dx), min(1.0, y2 + dy)


def _box_to_1000(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x = min(999, max(0, int(round(x1 * 1000.0))))
    y = min(999, max(0, int(round(y1 * 1000.0))))
    w = max(1, min(1000 - x, int(round((x2 - x1) * 1000.0))))
    h = max(1, min(1000 - y, int(round((y2 - y1) * 1000.0))))
    return x, y, w, h


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _px_box(box: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    x1 = int(math.floor(box[0] * w))
    y1 = int(math.floor(box[1] * h))
    x2 = max(x1 + 1, int(math.ceil(box[2] * w)))
    y2 = max(y1 + 1, int(math.ceil(box[3] * h)))
    return x1, y1, min(w, x2), min(h, y2)


def _box_center_shift(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)


def _is_stationary_plate_box(
    prev_box: tuple[float, float, float, float], cur_box: tuple[float, float, float, float]
) -> bool:
    return (
        _iou(prev_box, cur_box) >= STATIONARY_PLATE_IOU
        and _box_center_shift(prev_box, cur_box) <= STATIONARY_PLATE_MAX_SHIFT
    )


def _plate_boxes(plate: PlateDetection) -> tuple[tuple[float, float, float, float], ...]:
    return plate.observed_boxes or (plate.box_norm,)


def _plate_matches_anchor(anchor: tuple[float, float, float, float], plate: PlateDetection) -> bool:
    return all(_is_stationary_plate_box(anchor, box) for box in _plate_boxes(plate))


def _reads_at(anchor: tuple[float, float, float, float], reads: dict[int, PlateDetection]) -> bool:
    return all(_is_stationary_plate_box(anchor, read.box_norm) for read in reads.values())


def same_plate_text(first: str, second: str) -> bool:
    """Test whether two OCR reads are within the shorter plate's Levenshtein limit."""
    if first == second:
        return True
    limit = min(STATIONARY_PLATE_MAX_EDITS, min(len(first), len(second)) // STATIONARY_PLATE_CHARS_PER_EDIT)
    if not limit or abs(len(first) - len(second)) > limit:
        return False

    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        if min(current) > limit:
            return False
        previous = current
    return previous[-1] <= limit


def _tracker_moves_later(
    frames: Sequence[FrameInput],
    start_idx: int,
    tid: int,
    cur_box: tuple[float, float, float, float],
) -> bool:
    for _ts, _data, later_regions in frames[start_idx + 1 :]:
        for later_tid, later_box in later_regions:
            if later_tid == tid and (
                _iou(cur_box, later_box) < 0.80 or _box_center_shift(cur_box, later_box) >= 0.035
            ):
                return True
    return False


@dataclass
class _StationaryPlateSighting:
    box_norm: tuple[float, float, float, float]
    last_seen: float
    texts: OrderedDict[str, None] = field(default_factory=OrderedDict)


class StationaryPlateFilter:
    """Suppress recently seen plates at the same position on each camera."""

    def __init__(self, cooldown_seconds: int, max_entries: int = STATIONARY_PLATE_MAX_ENTRIES) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._sightings: OrderedDict[tuple[str, int], _StationaryPlateSighting] = OrderedDict()
        self._sighting_ids = count()

    @staticmethod
    def _camera_key(camera_id: str) -> str:
        return normalize_camera_id(camera_id) or str(camera_id).strip()

    def _prune_locked(self, ts: float) -> None:
        expired = [key for key, sighting in self._sightings.items() if ts - sighting.last_seen > self.cooldown_seconds]
        for key in expired:
            del self._sightings[key]

    def _find_sighting_locked(self, cam_key: str, plate: PlateDetection, ts: float) -> tuple[str, int] | None:
        if not plate.text:
            return None
        for key, sighting in reversed(self._sightings.items()):
            if (
                key[0] == cam_key
                and ts - sighting.last_seen <= self.cooldown_seconds
                and _plate_matches_anchor(sighting.box_norm, plate)
                and any(same_plate_text(plate.text, text) for text in sighting.texts)
            ):
                return key
        return None

    def _record_locked(self, cam_key: str, plates: Sequence[PlateDetection], ts: float) -> None:
        for plate in plates:
            if not plate.text:
                continue
            key = self._find_sighting_locked(cam_key, plate, ts)
            if key is None:
                # The plate moved, so drop its old sightings on this camera. A sighting this batch
                # already refreshed is a neighbouring car with a similar plate, so it stays.
                old_keys = [
                    old_key for old_key, sighting in self._sightings.items()
                    if old_key[0] == cam_key
                    and sighting.last_seen < ts
                    and any(same_plate_text(plate.text, text) for text in sighting.texts)
                ]
                for old_key in old_keys:
                    del self._sightings[old_key]
                key = (cam_key, next(self._sighting_ids))
                self._sightings[key] = _StationaryPlateSighting(_plate_boxes(plate)[-1], ts)
            sighting = self._sightings[key]
            # Keep the original box so gradual movement breaks out.
            sighting.last_seen = ts
            sighting.texts[plate.text] = None
            sighting.texts.move_to_end(plate.text)
            if len(sighting.texts) > STATIONARY_PLATE_MAX_TEXTS:
                sighting.texts.popitem(last=False)
            self._sightings.move_to_end(key)
            if len(self._sightings) > self.max_entries:
                self._sightings.popitem(last=False)

    def is_stationary(self, camera_id: str, plate: PlateDetection, *, now: float | None = None) -> bool:
        cam_key = self._camera_key(camera_id)
        if self.cooldown_seconds <= 0 or not cam_key:
            return False
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            return self._find_sighting_locked(cam_key, plate, ts) is not None

    def record_plates(
        self, camera_id: str, plates: Sequence[PlateDetection], *, now: float | None = None
    ) -> None:
        cam_key = self._camera_key(camera_id)
        if self.cooldown_seconds <= 0 or not plates or not cam_key:
            return
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune_locked(ts)
            self._record_locked(cam_key, plates, ts)

    def filter_plates(
        self,
        camera_id: str,
        plates: Sequence[PlateDetection],
        *,
        now: float | None = None,
        record: bool = True,
    ) -> tuple[list[PlateDetection], list[PlateDetection]]:
        cam_key = self._camera_key(camera_id)
        if self.cooldown_seconds <= 0 or not plates or not cam_key:
            return list(plates), []

        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune_locked(ts)
            kept: list[PlateDetection] = []
            suppressed: list[PlateDetection] = []
            for plate in plates:
                if self._find_sighting_locked(cam_key, plate, ts) is not None:
                    suppressed.append(plate)
                else:
                    kept.append(plate)
            if record:
                self._record_locked(cam_key, [*kept, *suppressed], ts)
        return kept, suppressed


# --------------------------------------------------------------------------------------------
# Recognizer
# --------------------------------------------------------------------------------------------

_VEHICLE_PAD = 0.06
_PLATE_PAD_X = 0.06
_PLATE_PAD_Y = 0.10
_PLATE_NMS_IOU = 0.4
_MAX_PLATES_PER_REGION = 3
_MIN_ASPECT = 0.8  # w/h; motorcycle plates are close to square
_MAX_ASPECT = 6.5
# Protect burns the camera name and date into a strip 2-3% of the frame high at the top or
# bottom edge (#419). A real plate sits low on a much taller vehicle, so a plate box that lies
# entirely within this margin is the overlay text.
_OVERLAY_BAND = 0.04
_CROP_JPEG_MAX_SIDE = 320

FrameInput = tuple[int | None, bytes, Sequence[tuple[int, tuple[float, float, float, float]]]]


@dataclass
class OcrRead:
    """One crop's OCR output: beam candidates plus the signals format correction uses."""

    candidates: list[tuple[str, float]]
    char_probs: np.ndarray | None = None
    region: str = ""
    region_confidence: float = 0.0


def _char_probs(probs: np.ndarray, text: str) -> np.ndarray | None:
    """Softmax rows behind ``text`` when it is the per-slot argmax reading, else None."""
    slots = [i for i, ci in enumerate(probs.argmax(axis=1)) if OCR_ALPHABET[ci] != OCR_PAD_CHAR]
    if "".join(OCR_ALPHABET[probs[i].argmax()] for i in slots) != text:
        return None
    return np.asarray(probs[slots], dtype=np.float32)


def _region_label(scores: np.ndarray) -> tuple[str, float]:
    """Top region head label and its probability (softmaxed if the export returns logits)."""
    scores = np.asarray(scores, dtype=np.float64)
    if not (np.all(scores >= 0) and abs(float(scores.sum()) - 1.0) < 1e-3):
        scores = np.exp(scores - scores.max())
        scores /= scores.sum()
    top = int(scores.argmax())
    return OCR_REGIONS[top], float(scores[top])


def _aggregate_event_plates(
    votes: Iterable[dict[int, PlateDetection]], formats: Sequence[PlateFormat]
) -> Iterable[PlateDetection]:
    winners: list[tuple[PlateDetection, dict[int, PlateDetection]]] = []
    by_text: dict[str, int] = {}
    for reads in votes:
        winner = aggregate_plate_reads(reads.values(), formats)
        if winner is None:
            continue
        if winner.vehicle_tracker_id is None:
            # Different tracker-less groups can converge on the same format-corrected text.
            if winner.text in by_text:
                i = by_text[winner.text]
                if winner.confidence > winners[i][0].confidence:
                    winners[i] = (winner, reads)
                continue
            by_text[winner.text] = len(winners)
        winners.append((winner, reads))

    groups: list[list[tuple[PlateDetection, dict[int, PlateDetection]]]] = []
    for winner, reads in winners:
        for group in groups:
            # Check every member so a middle spelling or position cannot bridge two plates, and
            # every read rather than observed_boxes, which drops reads the vote disagreed with.
            if all(
                same_plate_text(member.text, winner.text)
                and _reads_at(member.box_norm, member_reads)
                and _reads_at(member.box_norm, reads)
                for member, member_reads in group
            ):
                group.append((winner, reads))
                break
        else:
            groups.append([(winner, reads)])

    for group in groups:
        winner, best_by_frame = group[0]
        if len(group) > 1:
            # Use frame indices because timestamps may be missing or repeated.
            best_by_frame = {}
            for _, reads in group:
                for frame, read in reads.items():
                    best = best_by_frame.get(frame)
                    if best is None or _vote_weight(read) > _vote_weight(best):
                        best_by_frame[frame] = read
            merged = aggregate_plate_reads(
                (best_by_frame[frame] for frame in sorted(best_by_frame)), formats
            )
            assert merged is not None  # every group voted, so each frame keeps a weighted read
            # Keep every merged read's position, so a spelling the vote outweighed still shows movement.
            boxes = tuple(read.box_norm for _, reads in group for read in reads.values())
            winner = replace(merged, observed_boxes=boxes)
        vote_crops = tuple(
            read.crop_jpeg for read in sorted(best_by_frame.values(), key=_vote_weight, reverse=True)
            if read.crop_jpeg
        )
        yield replace(winner, vote_crops=vote_crops)


class LicensePlateRecognizer:
    """Shared plate detector + OCR. One instance serves both the AI Key worker and the AI Port."""

    def __init__(
        self,
        config: LprConfig,
        *,
        acceleration: AccelerationConfig | None = None,
        session_factory: Callable[[Path, int], Any] | None = None,
        downloader: Callable[[str, Path], None] | None = None,
    ) -> None:
        self.config = config
        self.acceleration = acceleration
        self.detector_spec = PLATE_DETECTORS[normalize_detector(getattr(config, "detector", DEFAULT_DETECTOR))]
        self.ocr_spec = PLATE_OCR_MODELS[normalize_ocr_model(getattr(config, "ocr_model", DEFAULT_OCR_MODEL))]
        self.model_dir = Path(config.model_dir) if config.model_dir else Path("./state/models/lpr")
        self.plate_formats = resolve_plate_formats(
            getattr(config, "plate_formats", DEFAULT_PLATE_FORMATS)
        )
        self._session_factory = session_factory
        self._downloader = downloader
        self._det_session: Any = None
        self._ocr_session: Any = None
        self._det_input = "images"
        self._ocr_input = "input"
        self._grids: np.ndarray | None = None
        self._strides: np.ndarray | None = None
        self._prepare_lock = asyncio.Lock()
        self._infer_sem = asyncio.Semaphore(1)  # bound CPU: one LPR inference at a time
        self.last_error: str | None = None
        self.frames_scanned = 0
        self.plates_detected = 0
        self.plates_recognized = 0
        self.events_analyzed = 0
        self.last_infer_ms = 0

    # ---------------------------------------------------------------- lifecycle

    @property
    def ready(self) -> bool:
        return self._det_session is not None and self._ocr_session is not None

    @property
    def detector_provider(self) -> str:
        return session_provider_label(self._det_session) if self._det_session is not None else "unloaded"

    @property
    def ocr_provider(self) -> str:
        return session_provider_label(self._ocr_session) if self._ocr_session is not None else "unloaded"

    def _load_verified(
        self,
        spec: LprModelSpec,
        *,
        label: str,
        allow_coreml: bool = False,
        allow_migraphx: bool = False,
        npu_graph: NpuGraph | None = None,
    ) -> Any:
        path = ensure_lpr_model(
            spec, self.model_dir, auto_download=bool(self.config.auto_download), downloader=self._downloader
        )

        def verify() -> None:
            digest = _sha256_file(path)
            if digest != spec.sha256:
                raise RuntimeError(f"SHA-256 mismatch for {path}: got {digest}, expected {spec.sha256}")

        # Re-verify immediately before every load, including a GPU rebuild after a fallback,
        # so a file swapped after the check is never trusted.
        verify()
        threads = max(1, int(self.config.threads))
        if self._session_factory is not None:
            return self._session_factory(path, threads)
        sess, _ = create_onnx_session(
            path,
            threads=threads,
            acceleration=self.acceleration,
            allow_openvino=True,
            allow_cuda=True,
            allow_migraphx=allow_migraphx,
            allow_coreml=allow_coreml,
            label=label,
            verify=verify,
            npu_graph=npu_graph,
        )
        return sess

    def _load_sync(self) -> None:
        det = self._load_verified(
            self.detector_spec,
            label=f"lpr:det:{self.detector_spec.key}",
            # OCR batches a varying number of plates, and MIGraphX recompiles for each shape
            allow_migraphx=True,
            allow_coreml=self.acceleration is not None and self.acceleration.coreml_compute_units == "ALL",
            npu_graph=NpuGraph("yolox", self.detector_spec.input_size, decoded=self.detector_spec.decoded),
        )
        ocr = self._load_verified(
            self.ocr_spec, label=f"lpr:ocr:{self.ocr_spec.key}"
        )
        det_inputs = det.get_inputs()
        ocr_inputs = ocr.get_inputs()
        if len(det_inputs) != 1 or len(ocr_inputs) != 1:
            raise RuntimeError("Unexpected LPR model inputs")
        self._det_input = det_inputs[0].name
        self._ocr_input = ocr_inputs[0].name
        if not self.detector_spec.decoded:
            from .aiport_detector import _build_yolox_grids

            self._grids, self._strides = _build_yolox_grids(self.detector_spec.input_size)
        self._det_session = det
        self._ocr_session = ocr

    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self.ready:
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self.last_error = None
                LOG.info(
                    "License plate recognition ready (detector=%s [%s], ocr=%s [%s], %d threads)",
                    self.detector_spec.key,
                    self.detector_provider,
                    self.ocr_spec.key,
                    self.ocr_provider,
                    max(1, int(self.config.threads)),
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise

    # ---------------------------------------------------------------- inference

    def _detect_plates_raw(self, rgb: Image.Image) -> list[tuple[tuple[float, float, float, float], float]]:
        """Run the plate detector on an RGB crop; return ((x1,y1,x2,y2) in crop px, score)."""
        size = self.detector_spec.input_size
        w, h = rgb.size
        ratio = min(size / w, size / h)
        nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
        resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        # Official YOLOX preprocessing: BGR, 0..255 float32, top-left letterbox padded with 114
        canvas = np.full((size, size, 3), 114.0, dtype=np.float32)
        canvas[:nh, :nw, :] = np.asarray(resized, dtype=np.float32)[:, :, ::-1]
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...])
        raw = np.asarray(self._det_session.run(None, {self._det_input: blob})[0], dtype=np.float32)
        if raw.ndim != 3 or raw.shape[-1] < 6:
            raise RuntimeError(f"Unexpected plate detector output shape {raw.shape}")
        pred = raw[0].copy()
        if not self.detector_spec.decoded:
            assert self._grids is not None and self._strides is not None
            pred[:, :2] = (pred[:, :2] + self._grids[0]) * self._strides[0]
            pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -10.0, 10.0)) * self._strides[0]
        scores = pred[:, 4] * pred[:, 5:].max(axis=1)
        keep = np.nonzero(scores >= float(self.config.min_det_score))[0]
        if keep.size == 0:
            return []
        order = keep[np.argsort(-scores[keep])]
        out: list[tuple[tuple[float, float, float, float], float]] = []
        for i in order:
            cx, cy, bw, bh = (float(v) for v in pred[i, :4])
            box = (
                max(0.0, (cx - bw / 2) / ratio),
                max(0.0, (cy - bh / 2) / ratio),
                min(float(w), (cx + bw / 2) / ratio),
                min(float(h), (cy + bh / 2) / ratio),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if any(_iou(box, kept) > _PLATE_NMS_IOU for kept, _ in out):
                continue
            out.append((box, float(scores[i])))
            if len(out) >= _MAX_PLATES_PER_REGION:
                break
        return out

    def _ocr(self, crops: list[Image.Image]) -> list[OcrRead]:
        batch = np.stack(
            [
                np.asarray(c.resize((OCR_IMG_W, OCR_IMG_H), Image.Resampling.BILINEAR), dtype=np.uint8)
                for c in crops
            ]
        )
        outputs = self._ocr_session.run(None, {self._ocr_input: batch})
        probs = np.asarray(outputs[0], dtype=np.float32)
        if probs.ndim != 3 or probs.shape[1:] != (OCR_MAX_SLOTS, len(OCR_ALPHABET)):
            raise RuntimeError(f"Unexpected plate OCR output shape {probs.shape}")
        regions = np.asarray(outputs[1], dtype=np.float32) if len(outputs) > 1 else None
        if regions is not None and regions.shape != (len(crops), len(OCR_REGIONS)):
            regions = None
        reads = []
        for i, p in enumerate(probs):
            candidates = decode_plate_slots(
                p,
                min_chars=int(self.config.min_plate_chars),
                max_chars=int(self.config.max_plate_chars),
            )
            region, region_confidence = _region_label(regions[i]) if regions is not None else ("", 0.0)
            reads.append(
                OcrRead(
                    candidates,
                    _char_probs(p, candidates[0][0]) if candidates else None,
                    region,
                    region_confidence,
                )
            )
        return reads

    def detect_plates_in_frame_sync(
        self,
        image_bytes: bytes,
        vehicle_regions: Sequence[tuple[float, float, float, float]] | None = None,
        *,
        timestamp_ms: int | None = None,
        vehicle_tracker_ids: Sequence[int | None] | None = None,
    ) -> list[PlateDetection]:
        """Detect + read plates inside each vehicle region (or the full frame when none)."""
        if not self.ready:
            raise RuntimeError("License plate recognizer is not prepared")
        with Image.open(BytesIO(image_bytes)) as img:
            frame = img.convert("RGB")
        fw, fh = frame.size
        if fw <= 1 or fh <= 1:
            return []
        regions: list[tuple[tuple[float, float, float, float], int | None]] = []
        if vehicle_regions:
            tids = list(vehicle_tracker_ids or [])
            for idx, raw in enumerate(vehicle_regions):
                box = _norm_box(raw)
                if box is not None:
                    regions.append((_pad_box(box, _VEHICLE_PAD, _VEHICLE_PAD), tids[idx] if idx < len(tids) else None))
        else:
            regions.append(((0.0, 0.0, 1.0, 1.0), None))

        found: list[tuple[tuple[float, float, float, float], float, int | None]] = []
        for region, tid in regions:
            rx1, ry1, rx2, ry2 = _px_box(region, fw, fh)
            if rx2 - rx1 < 16 or ry2 - ry1 < 16:
                continue
            crop = frame.crop((rx1, ry1, rx2, ry2))
            for (bx1, by1, bx2, by2), score in self._detect_plates_raw(crop):
                box_px = (rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2)
                pw, ph = box_px[2] - box_px[0], box_px[3] - box_px[1]
                if min(pw, ph) < int(self.config.min_plate_px) or not _MIN_ASPECT <= pw / ph <= _MAX_ASPECT:
                    continue
                norm = (box_px[0] / fw, box_px[1] / fh, box_px[2] / fw, box_px[3] / fh)
                if norm[3] <= _OVERLAY_BAND or norm[1] >= 1.0 - _OVERLAY_BAND:
                    continue
                dup = next((i for i, f in enumerate(found) if _iou(f[0], norm) > _PLATE_NMS_IOU), None)
                if dup is not None:
                    if score > found[dup][1]:
                        found[dup] = (norm, score, found[dup][2] if found[dup][2] is not None else tid)
                    continue
                found.append((norm, score, tid))
        self.frames_scanned += 1
        if not found:
            return []
        self.plates_detected += len(found)

        crops: list[Image.Image] = []
        for norm, _score, _tid in found:
            padded = _pad_box(norm, _PLATE_PAD_X, _PLATE_PAD_Y)
            crops.append(frame.crop(_px_box(padded, fw, fh)))
        small = [i for i, crop in enumerate(crops) if is_small_plate_crop(crop)]
        enhanced = [enhance_plate_crop(crops[i]) for i in small]
        batch_reads = self._ocr(crops + enhanced)
        reads = batch_reads[:len(crops)]
        for i, alt in zip(small, batch_reads[len(crops):], strict=True):
            if alt.candidates and (
                not reads[i].candidates or alt.candidates[0][1] > reads[i].candidates[0][1]
            ):
                reads[i] = alt

        out: list[PlateDetection] = []
        for (norm, score, tid), crop, read in zip(found, crops, reads, strict=True):
            cands = read.candidates
            if not cands or cands[0][1] < float(self.config.min_ocr_confidence):
                continue
            thumb = crop.copy()
            thumb.thumbnail((_CROP_JPEG_MAX_SIDE, _CROP_JPEG_MAX_SIDE))
            buf = BytesIO()
            thumb.save(buf, format="JPEG", quality=90)
            out.append(
                PlateDetection(
                    text=cands[0][0],
                    confidence=cands[0][1],
                    det_score=score,
                    box_norm=norm,
                    box_1000=_box_to_1000(norm),
                    candidates=cands,
                    crop_jpeg=buf.getvalue(),
                    crop_quality=_crop_quality(crop),
                    timestamp_ms=timestamp_ms,
                    vehicle_tracker_id=tid,
                    char_probs=read.char_probs,
                    region=read.region,
                    region_confidence=read.region_confidence,
                )
            )
        self.plates_recognized += len(out)
        return out

    async def _ensure_ready(self) -> None:
        if not self.ready:
            await self.prepare()

    async def detect_plates_in_frame(
        self,
        image_bytes: bytes,
        vehicle_regions: Sequence[tuple[float, float, float, float]] | None = None,
        *,
        timestamp_ms: int | None = None,
        vehicle_tracker_ids: Sequence[int | None] | None = None,
    ) -> list[PlateDetection]:
        await self._ensure_ready()
        async with self._infer_sem:
            started = time.monotonic()
            try:
                return await asyncio.to_thread(
                    self.detect_plates_in_frame_sync,
                    image_bytes,
                    vehicle_regions,
                    timestamp_ms=timestamp_ms,
                    vehicle_tracker_ids=vehicle_tracker_ids,
                )
            finally:
                self.last_infer_ms = round((time.monotonic() - started) * 1000)

    def analyze_frames_sync(
        self,
        frames: Sequence[FrameInput],
        *,
        is_stationary: Callable[[PlateDetection], bool] | None = None,
    ) -> PlateEventResult:
        """Scan ``(ts, jpeg, [(vehicle_tracker_id, (x1,y1,x2,y2)), ...])`` frames; vote per vehicle.

        Vote by detector, OCR and crop quality in groups by tracker or raw text. Groups with
        similar winning text at the same position vote together. Later frames skip vehicles
        with a locked read (>= ``LPR_LOCK_CONFIDENCE``), unless the read matches a stationary
        plate and that vehicle tracker moves in a later frame.
        """
        started = time.monotonic()
        result = PlateEventResult()
        votes: dict[int | str, dict[int, PlateDetection]] = {}
        locked: set[int] = set()
        scan_frames = list(frames)[: max(1, int(self.config.max_frames))]
        for idx, (ts, data, regions) in enumerate(scan_frames):
            todo = [(tid, box) for tid, box in regions if tid not in locked]
            if regions and not todo:
                continue
            try:
                dets = self.detect_plates_in_frame_sync(
                    data,
                    [box for _tid, box in todo] or None,
                    timestamp_ms=ts,
                    vehicle_tracker_ids=[tid for tid, _box in todo],
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                LOG.debug("LPR frame failed: %s", exc)
                continue
            result.frames_scanned += 1
            result.detections += len(dets)
            # Nearby vehicles can yield multiple boxes inside the same padded ROI.
            # Each frame may contribute at most one observation per group.
            frame_best: dict[int | str, PlateDetection] = {}
            for det in dets:
                group = det.vehicle_tracker_id if det.vehicle_tracker_id is not None else f"text:{det.text}"
                if group not in frame_best or _vote_weight(det) > _vote_weight(frame_best[group]):
                    frame_best[group] = det
            region_by_tid = dict(todo)
            for group, det in frame_best.items():
                votes.setdefault(group, {})[idx] = det
                tid = det.vehicle_tracker_id
                if tid is not None and det.confidence >= LPR_LOCK_CONFIDENCE:
                    cur_box = region_by_tid.get(tid)
                    if (
                        is_stationary is not None
                        and cur_box is not None
                        # Sightings are recorded under the format-corrected text.
                        and is_stationary(aggregate_plate_reads([det], self.plate_formats) or det)
                        and _tracker_moves_later(scan_frames, idx, tid, cur_box)
                    ):
                        continue
                    locked.add(tid)

        result.plates = sorted(_aggregate_event_plates(votes.values(), self.plate_formats), key=lambda d: -d.confidence)
        result.elapsed_ms = round((time.monotonic() - started) * 1000)
        result.infer_ms = result.elapsed_ms
        self.events_analyzed += 1
        return result

    async def analyze_frames(
        self,
        frames: Sequence[FrameInput],
        *,
        is_stationary: Callable[[PlateDetection], bool] | None = None,
    ) -> PlateEventResult:
        await self._ensure_ready()
        async with self._infer_sem:
            return await asyncio.to_thread(
                self.analyze_frames_sync, frames, is_stationary=is_stationary
            )

    async def recognize_frames_voted(
        self, frames: Iterable[bytes], *, vehicle_region: tuple[float, float, float, float] | None = None,
    ) -> PlateDetection | None:
        """Vote JPEG frames of the same vehicle, optionally within a normalized ROI.

        Frames containing multiple detections in the selected region are ambiguous and skipped.
        For multiple tracked vehicles with moving regions use analyze_frames instead.
        """
        reads = []
        for frame in frames:
            detections = await self.detect_plates_in_frame(frame, [vehicle_region] if vehicle_region else None)
            if len(detections) == 1:
                reads.append(detections[0])
        return aggregate_plate_reads(reads, self.plate_formats)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "ready": self.ready,
            "nativeProtect": bool(self.config.native_protect),
            "detector": f"{self.detector_spec.key} ({self.detector_spec.source}, {self.detector_spec.license})",
            "ocr": f"{self.ocr_spec.key} ({self.ocr_spec.source}, {self.ocr_spec.license})",
            "detectorProvider": self.detector_provider,
            "ocrProvider": self.ocr_provider,
            "framesScanned": self.frames_scanned,
            "platesDetected": self.plates_detected,
            "platesRecognized": self.plates_recognized,
            "eventsAnalyzed": self.events_analyzed,
            "lastInferMs": self.last_infer_ms,
            "lastError": self.last_error,
        }


# --------------------------------------------------------------------------------------------
# Protect 7.4.112 ``lpr`` multipart part (lprInferenceSchema / saveLicensePlateRecognition)
# --------------------------------------------------------------------------------------------

_PROTECT_COLORS = {
    "black": "black", "white": "white", "gray": "gray", "grey": "gray", "silver": "gray",
    "red": "red", "maroon": "red", "blue": "blue", "navy": "blue", "green": "green",
    "yellow": "yellow", "gold": "yellow", "orange": "orange", "brown": "brown", "beige": "brown",
    "tan": "brown", "purple": "purple", "pink": "pink",
}  # fmt: skip
PROTECT_VEHICLE_TYPES = {
    "car": "car", "sedan": "car", "suv": "car", "coupe": "car", "hatchback": "car",
    "wagon": "car", "convertible": "car", "crossover": "car", "truck": "truck",
    "pickup": "truck", "pickup truck": "truck", "van": "van", "minivan": "van",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle", "bus": "bus",
}  # fmt: skip


def vehicle_attrs_from_vlm(attributes: dict[str, Any] | None) -> dict[str, Any]:
    """Map VLM ``vehicle_color`` / ``vehicle_type`` onto Protect ``color`` / ``vehicleType``."""
    out: dict[str, Any] = {}
    if not attributes:
        return out
    color = str(attributes.get("vehicle_color") or "").strip().lower()
    if color in _PROTECT_COLORS:
        out["color"] = {"val": _PROTECT_COLORS[color], "confidence": 75}
    vtype = str(attributes.get("vehicle_type") or "").strip().lower()
    if vtype in PROTECT_VEHICLE_TYPES:
        out["vehicleType"] = {"val": PROTECT_VEHICLE_TYPES[vtype], "confidence": 75}
    return out


def build_lpr_inference_payload(
    camera_id: str,
    event_id: str,
    plates: Sequence[PlateDetection],
    *,
    infer_ms: int = 0,
    pre_process_ms: int = 0,
    elapsed_ms: int | None = None,
    vehicle_attrs: dict[int, dict[str, Any]] | None = None,
    now_ms: int | None = None,
    tracker_id_base: int = LPR_TRACKER_ID_BASE,
) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
    """Build the ``lpr`` JSON part + ``[(str(plate_tid), jpeg)]`` multipart image parts.

    ``lprAttrs`` carries both the existing vehicle tracker (``objectType: "vehicle"``, so
    Protect attaches ``matchedName`` to the vehicle smartDetectObject and ``VehicleRecognizer``
    joins the ``vehicle_LPR-<PLATE>`` group) and the 920_000+ plate snapshot tracker
    (``objectType: "licensePlate"``, which creates the licensePlate smartDetectObject).
    Protect copies the plate entry's integer ``confidence`` to the plate tile.
    """
    wall_now = int(now_ms if now_ms is not None else time.time() * 1000)
    event_tracks: list[dict[str, Any]] = []
    lpr_attrs: dict[str, dict[str, Any]] = {}
    snapshots: list[dict[str, Any]] = []
    images: list[tuple[str, bytes]] = []
    for idx, plate in enumerate(p for p in plates if p.text and p.crop_jpeg):
        tid = tracker_id_base + idx + 1
        ts = int(plate.timestamp_ms) if plate.timestamp_ms is not None else wall_now
        candidates = plate.candidates or [(plate.text, plate.confidence)]
        confidence_pct = max(0, min(100, int(round(plate.confidence * 100))))
        event_tracks.append(
            {
                "timestamp": ts,
                "descriptors": [
                    {
                        "attributes": {},
                        "boxColor": "#ffffff",
                        "confidenceLevel": confidence_pct,
                        "coord": [int(v) for v in plate.box_1000],
                        "coord3d": [0, 0, 0],
                        "lines": [],
                        "name": plate.text,
                        "objectType": "licensePlate",
                        "stationary": False,
                        "tag": "",
                        "trackerID": tid,
                        "zones": [],
                    }
                ],
            }
        )
        if plate.vehicle_tracker_id is not None:
            vid = str(int(plate.vehicle_tracker_id))
            prev = lpr_attrs.get(vid)
            if prev is None or float(prev["topKCandidate"][0]["confidence"]) < plate.confidence:
                lpr_attrs[vid] = plate_recognition_attrs(
                    "vehicle",
                    plate.text,
                    candidates,
                    extra=(vehicle_attrs or {}).get(int(plate.vehicle_tracker_id)),
                )
        lpr_attrs[str(tid)] = plate_recognition_attrs(
            "licensePlate", plate.text, candidates, extra={"confidence": confidence_pct}
        )
        snapshots.append(
            {
                "clockBestMonotonic": ts,
                "clockBestWall": ts,
                "smartDetectHeatmap": "",
                "smartDetectSnapshot": f"{tid}.jpg",
                "smartDetectSnapshotName": plate.text,
                "smartDetectSnapshotType": "licensePlate",
                "trackerID": tid,
            }
        )
        images.append((str(tid), plate.crop_jpeg))
    total = int(elapsed_ms if elapsed_ms is not None else infer_ms + pre_process_ms)
    payload: dict[str, Any] = {
        "cameraId": str(camera_id),
        "eventId": str(event_id),
        "eventTracks": event_tracks,
        "lprAttrs": lpr_attrs,
        "lprSnapshots": snapshots,
        "inferMs": int(infer_ms),
        "preProcessMs": int(pre_process_ms),
        "status": "ok",
        "timeElapsedMs": total,
    }
    return payload, images
