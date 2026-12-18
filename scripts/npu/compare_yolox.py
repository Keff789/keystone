#!/usr/bin/env python3
"""Compare a YOLOX ONNX model against an NPU-compiled copy on the same images.

Runs Keystone's YOLOX preprocessing and decoding (BGR, 0..255, letterbox padded
with 114, grid/stride decode, objectness x class score, NMS) on both backends and
reports raw-output similarity, detection agreement and latency.

Backends:
  onnx    ONNX Runtime (reference, fp32)
  deepx   DEEPX DX-RT (``dx_engine``), model compiled with DX-COM to .dxnn

Example:
  python scripts/npu/compare_yolox.py --onnx yolox_tiny.onnx --dxnn yolox_tiny.dxnn \
      --images ./eval_images --size 416
"""

from __future__ import annotations

import argparse
import resource
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image


def build_grids(size: int) -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


def letterbox_bgr(img: Image.Image, size: int) -> np.ndarray:
    """Keystone's YOLOX input as HWC float32 BGR 0..255, padded bottom/right with 114."""
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = np.full((size, size, 3), 114.0, dtype=np.float32)
    canvas[:nh, :nw, :] = np.asarray(resized, dtype=np.float32)[:, :, ::-1]
    return canvas


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep


def decode(raw: np.ndarray, grids: np.ndarray, strides: np.ndarray, conf: float, nms_thr: float):
    p = raw.reshape(-1, raw.shape[-1]).astype(np.float32).copy()
    p[:, :2] = (p[:, :2] + grids) * strides
    p[:, 2:4] = np.exp(np.clip(p[:, 2:4], -10, 10)) * strides
    scores_mat = p[:, 4:5] * p[:, 5:]
    cls = scores_mat.argmax(1)
    score = scores_mat[np.arange(len(cls)), cls]
    m = score >= conf
    xywh, cls, score = p[m, :4], cls[m], score[m]
    boxes = np.stack(
        [
            xywh[:, 0] - xywh[:, 2] / 2,
            xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 0] + xywh[:, 2] / 2,
            xywh[:, 1] + xywh[:, 3] / 2,
        ],
        1,
    )
    out = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        out += [
            (boxes[idx[k]], int(c), float(score[idx[k]]))
            for k in nms(boxes[idx], score[idx], nms_thr)
        ]
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(ref, test, thr: float = 0.5) -> tuple[int, int, int]:
    """(matched, only_in_ref, only_in_test) with same class and IoU >= thr."""
    used, hit = set(), 0
    for rb, rc, _ in ref:
        best, best_j = 0.0, -1
        for j, (tb, tc, _) in enumerate(test):
            if j in used or tc != rc:
                continue
            v = iou(rb, tb)
            if v > best:
                best, best_j = v, j
        if best >= thr:
            used.add(best_j)
            hit += 1
    return hit, len(ref) - hit, len(test) - hit


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--dxnn", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--size", type=int, default=416)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    import onnxruntime as ort
    from dx_engine import InferenceEngine

    rss0 = rss_mb()
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    rss_onnx = rss_mb() - rss0
    in_name = sess.get_inputs()[0].name
    rss1 = rss_mb()
    ie = InferenceEngine(a.dxnn)
    rss_dx = rss_mb() - rss1
    grids, strides = build_grids(a.size)

    files = sorted(
        p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[: a.limit]
    cos, t_onnx, t_dx = [], [], []
    tot = np.zeros(3, dtype=int)
    for f in files:
        with Image.open(f) as im:
            hwc = letterbox_bgr(im.convert("RGB"), a.size)
        blob = np.ascontiguousarray(hwc.transpose(2, 0, 1)[None])
        t = time.perf_counter()
        ref = sess.run(None, {in_name: blob})[0]
        t_onnx.append(time.perf_counter() - t)
        nhwc = np.ascontiguousarray(hwc.astype(np.uint8)[None])
        t = time.perf_counter()
        got = ie.run([nhwc])[0]
        t_dx.append(time.perf_counter() - t)
        r, g = ref.ravel().astype(np.float64), np.asarray(got).ravel().astype(np.float64)
        cos.append(float(r @ g / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-12)))
        tot += np.array(
            match(
                decode(ref, grids, strides, a.conf, a.nms),
                decode(np.asarray(got), grids, strides, a.conf, a.nms),
            )
        )

    hit, only_ref, only_test = (int(x) for x in tot)

    def ms(xs: list[float]) -> str:
        p90 = sorted(xs)[int(len(xs) * 0.9)]
        return f"{statistics.median(xs) * 1000:.2f} ms (p90 {p90 * 1000:.2f})"

    print(f"images                : {len(files)}")
    print(f"raw output cosine     : median {statistics.median(cos):.5f}, min {min(cos):.5f}")
    print(
        f"detections (conf {a.conf}): reference {hit + only_ref}, NPU {hit + only_test}, matched {hit}"
    )
    print(f"  recall vs reference : {hit / max(1, hit + only_ref):.3f}")
    print(f"  precision vs ref    : {hit / max(1, hit + only_test):.3f}")
    print(f"latency ONNX CPU x{a.threads}: {ms(t_onnx)}")
    print(f"latency DEEPX         : {ms(t_dx)}")
    print(
        f"host RAM on load      : ONNX +{rss_onnx:.0f} MB, DEEPX +{rss_dx:.0f} MB (peak RSS delta)"
    )


if __name__ == "__main__":
    main()
