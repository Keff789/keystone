#!/usr/bin/env python3
"""Benchmark Keystone's vision models on ONNX Runtime (CPU/GPU) and NPUs.

Each (model, backend) pair runs in its own process so host-memory figures are
not polluted by other sessions:

  bench.py run --model yolox --backend deepx --artifact yolox.dxnn --images DIR --out r.pkl
  bench.py report r_onnx.pkl r_trt.pkl r_deepx.pkl r_hailo.pkl

Backends:
  cpu    ONNX Runtime CPUExecutionProvider, fp32 (accuracy reference)
  cuda   ONNX Runtime CUDAExecutionProvider, fp32
  trt    ONNX Runtime TensorrtExecutionProvider, fp16 (engine cache in --cache)
  deepx  DEEPX DX-RT (``dx_engine``), .dxnn compiled with DX-COM
  hailo  HailoRT (``hailo_platform``), .hef compiled with the Dataflow Compiler
         (4.x: Hailo-8, 5.x: Hailo-10H)

Preprocessing mirrors Keystone (aiport_detector.py, face.py, lpr.py, embedder.py).
NPU artifacts take raw uint8 HWC pixels in the model's colour order; the
normalisation is compiled into the artifact.
"""

from __future__ import annotations

import argparse
import os
import pickle
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CLIP_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
CLIP_STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)


def letterbox(img: Image.Image, size: int, pad: float) -> np.ndarray:
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    canvas = np.full((size, size, 3), pad, dtype=np.float32)
    canvas[:nh, :nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR), np.float32)
    return canvas


def clip_crop(img: Image.Image, size: int = 224) -> np.ndarray:
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    left, top = (img.width - size) // 2, (img.height - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), np.float32)


def chw(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


@dataclass
class Spec:
    """``raw`` gives uint8-range HWC pixels; ``onnx`` turns them into the ONNX input."""

    raw: Callable[[Image.Image], np.ndarray]
    onnx: Callable[[np.ndarray], np.ndarray]
    kind: str


SPECS: dict[str, Spec] = {
    # YOLOX: BGR 0..255, letterbox padded with 114
    "yolox": Spec(lambda im: letterbox(im, 416, 114)[:, :, ::-1], chw, "det"),
    "plate_yolox": Spec(lambda im: letterbox(im, 640, 114)[:, :, ::-1], chw, "det"),
    # SCRFD: RGB, zero padded, (x - 127.5) / 128
    "scrfd": Spec(lambda im: letterbox(im, 640, 0), lambda x: chw((x - 127.5) / 128.0), "scrfd"),
    # ArcFace: aligned RGB 112x112, (x - 127.5) / 127.5
    "arcface": Spec(
        lambda im: np.asarray(im.resize((112, 112)), np.float32),
        lambda x: chw((x - 127.5) / 127.5),
        "embed",
    ),
    # CCT plate OCR: uint8 RGB NHWC 64x128
    "cct": Spec(
        lambda im: np.asarray(im.resize((128, 64), Image.BILINEAR), np.float32),
        lambda x: x.astype(np.uint8)[None],
        "ocr",
    ),
    # CLIP ViT-L/14 image tower
    "clip": Spec(clip_crop, lambda x: chw((x / 255.0 - CLIP_MEAN) / CLIP_STD), "embed"),
}


# --------------------------------------------------------------------------- backends


class OrtBackend:
    def __init__(self, path: str, backend: str, cache: str) -> None:
        import onnxruntime as ort

        providers: list = {
            "cpu": ["CPUExecutionProvider"],
            "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "trt": [
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": cache,
                    },
                ),
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
        }[backend]
        self.sess = ort.InferenceSession(path, providers=providers)
        self.inp = self.sess.get_inputs()[0].name

    def run(self, raw: np.ndarray, spec: Spec) -> list[np.ndarray]:
        x = spec.onnx(raw)
        if x.dtype != np.uint8:
            x = x.astype(np.float32)
        return self.sess.run(None, {self.inp: x})


class DeepxBackend:
    def __init__(self, path: str) -> None:
        from dx_engine import InferenceEngine

        self.ie = InferenceEngine(path)
        info = self.ie.get_input_tensors_info()[0]
        self.shape, self.dtype = info["shape"], np.dtype(info["dtype"])

    def run(self, raw: np.ndarray, spec: Spec) -> list[np.ndarray]:
        if self.dtype == np.uint8:
            x = np.clip(np.rint(raw), 0, 255).astype(np.uint8)
            x = x.reshape(self.shape) if x.size == int(np.prod(self.shape)) else x[None]
        else:
            x = spec.onnx(raw).astype(np.float32)
            if self.shape[-1] == 3 and x.shape[1] == 3:
                x = x.transpose(0, 2, 3, 1)
        return [np.asarray(o) for o in self.ie.run([np.ascontiguousarray(x)])]


class HailoBackend:
    """HailoRT 4.x (Hailo-8) via vstreams; HailoRT 5.x (Hailo-10H) via InferModel."""

    def __init__(self, path: str) -> None:
        import hailo_platform as hp

        self.v5 = not hp.__version__.startswith("4.")
        if self.v5:
            self.vdev = hp.VDevice()
            im = self.vdev.create_infer_model(path)
            im.input().set_format_type(hp.FormatType.UINT8)
            for o in im.outputs:
                o.set_format_type(hp.FormatType.FLOAT32)
            self.cfg = im.configure().__enter__()
            self.bind = self.cfg.create_bindings()
            self.bufs = {o.name: np.empty(o.shape, np.float32) for o in im.outputs}
            for n, b in self.bufs.items():
                self.bind.output(n).set_buffer(b)
            return
        self.hef = hp.HEF(path)
        params = hp.VDevice.create_params()
        params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.NONE
        self.vdev = hp.VDevice(params)
        cfg = hp.ConfigureParams.create_from_hef(self.hef, interface=hp.HailoStreamInterface.PCIe)
        self.ng = self.vdev.configure(self.hef, cfg)[0]
        ip = hp.InputVStreamParams.make(self.ng, format_type=hp.FormatType.UINT8)
        op = hp.OutputVStreamParams.make(self.ng, format_type=hp.FormatType.FLOAT32)
        self.pipe = hp.InferVStreams(self.ng, ip, op).__enter__()
        self.act = self.ng.activate(self.ng.create_params())
        self.act.__enter__()
        self.inp = self.hef.get_input_vstream_infos()[0].name
        self.outs = [o.name for o in self.hef.get_output_vstream_infos()]

    def run(self, raw: np.ndarray, spec: Spec) -> list[np.ndarray]:
        x = np.ascontiguousarray(np.clip(np.rint(raw), 0, 255).astype(np.uint8))
        if self.v5:
            self.bind.input().set_buffer(x)
            self.cfg.run([self.bind], 10000)
            return [b[None].copy() for b in self.bufs.values()]
        res = self.pipe.infer({self.inp: x[None]})
        return [np.asarray(res[n]) for n in self.outs]


# --------------------------------------------------------------------------- adapters
# Hailo cuts the graph before reshapes / concats; rebuild the ONNX layout.


def hailo_to_onnx(model: str, outs: list[np.ndarray]) -> list[np.ndarray]:
    t = [o.reshape(o.shape[-3:]) if o.ndim >= 3 else o.reshape(1, 1, -1) for o in outs]
    if model in ("yolox", "plate_yolox"):
        by_h: dict[int, list[np.ndarray]] = {}
        for o in t:
            by_h.setdefault(o.shape[0], []).append(o)
        rows = []
        for h in sorted(by_h, reverse=True):  # stride 8, 16, 32
            # channels: obj 1, box 4, cls nc; sorting puts obj before cls
            parts = sorted(by_h[h], key=lambda o: o.shape[2])
            box = next(o for o in parts if o.shape[2] == 4)
            obj, cls = [o for o in parts if o is not box][:2]  # single class: obj*cls is symmetric
            w = box.shape[1]
            box = box.reshape(-1, 4)
            if model == "plate_yolox":  # this export decodes boxes in-graph; Hailo stops before it
                stride = 640 // h
                gy, gx = np.mgrid[:h, :w]
                grid = np.stack([gx.ravel(), gy.ravel()], -1)
                box = np.concatenate(
                    [(box[:, :2] + grid) * stride, np.exp(box[:, 2:]) * stride], -1
                )
            rows.append(
                np.concatenate([box, obj.reshape(-1, 1), cls.reshape(-1, cls.shape[2])], -1)
            )
        return [np.concatenate(rows)[None]]
    if model == "scrfd":
        ordered = {}
        for o in t:
            ordered[(o.shape[2], o.shape[0])] = o
        res = []
        for c, k in ((2, 1), (8, 4), (20, 10)):  # score, bbox, kps per 2 anchors
            for h in sorted({key[1] for key in ordered}, reverse=True):
                o = ordered[(c, h)].reshape(-1, k)
                res.append(1 / (1 + np.exp(-o)) if c == 2 else o)  # Hailo stops before Sigmoid
        return res
    return [o.reshape(1, -1) for o in t]


# --------------------------------------------------------------------------- worker


def mem_available_mb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1024
    return float("nan")


def rss_mb() -> float:
    with open(f"/proc/{os.getpid()}/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return float("nan")


def load_images(folder: str, limit: int) -> list[Path]:
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    return files[-limit:]


def cmd_run(a: argparse.Namespace) -> None:
    spec = SPECS[a.model]
    raws = []
    for f in load_images(a.images, a.limit):
        with Image.open(f) as im:
            raws.append(spec.raw(im.convert("RGB")))
    mem0, rss0, t0 = mem_available_mb(), rss_mb(), time.perf_counter()
    if a.backend in ("cpu", "cuda", "trt"):
        be = OrtBackend(a.artifact, a.backend, a.cache)
    elif a.backend == "deepx":
        be = DeepxBackend(a.artifact)
    else:
        be = HailoBackend(a.artifact)
    for _ in range(a.warmup):
        be.run(raws[0], spec)
    load_s = time.perf_counter() - t0
    mem_load, rss_load = mem0 - mem_available_mb(), rss_mb() - rss0

    outputs, lat = [], []
    for raw in raws:
        t = time.perf_counter()
        out = be.run(raw, spec)
        lat.append(time.perf_counter() - t)
        if a.backend == "hailo":
            out = hailo_to_onnx(a.model, out)
        outputs.append([np.asarray(o, np.float32) for o in out])

    sustain = None
    if a.sustain > 0:
        n, start = 0, time.time()
        while time.time() - start < a.sustain:
            be.run(raws[n % len(raws)], spec)
            n += 1
        sustain = (start, time.time(), n)

    res = {
        "model": a.model,
        "backend": a.backend,
        "outputs": outputs,
        "latency": lat,
        "mem_mb": mem_load,
        "rss_mb": rss_load,
        "load_s": load_s,
        "sustain": sustain,
    }
    with open(a.out, "wb") as f:
        pickle.dump(res, f)
    print(
        f"{a.model}/{a.backend}: {len(lat)} imgs, median {statistics.median(lat) * 1e3:.2f} ms, "
        f"mem {mem_load:+.0f} MB, load {load_s:.1f} s"
    )


# --------------------------------------------------------------------------- report


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.45) -> list[int]:
    keep: list[int] = []
    for i in scores.argsort()[::-1]:
        if all(iou(boxes[i], boxes[k]) <= thr for k in keep):
            keep.append(int(i))
    return keep


def decode_yolox(out: np.ndarray, size: int, conf: float = 0.3) -> list:
    p = out.reshape(-1, out.shape[-1]).copy()
    grids, strides = [], []
    for s in (8, 16, 32):
        n = size // s
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    g, st = np.concatenate(grids), np.concatenate(strides)
    p[:, :2] = (p[:, :2] + g) * st
    p[:, 2:4] = np.exp(np.clip(p[:, 2:4], -10, 10)) * st
    sm = p[:, 4:5] * p[:, 5:]
    cls = sm.argmax(1)
    sc = sm[np.arange(len(cls)), cls]
    m = sc >= conf
    xy, wh = p[m, :2], p[m, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    res = []
    for c in np.unique(cls[m]):
        idx = np.where(cls[m] == c)[0]
        res += [(boxes[idx[k]], int(c)) for k in nms(boxes[idx], sc[m][idx])]
    return res


def decode_scrfd(outs: list[np.ndarray], size: int = 640, conf: float = 0.5) -> list:
    boxes, scores = [], []
    for i, s in enumerate((8, 16, 32)):
        n = size // s
        cy, cx = np.mgrid[:n, :n]
        c = np.repeat(np.stack([cx.ravel(), cy.ravel()], 1) * s, 2, 0)
        sc, bb = outs[i].reshape(-1), outs[i + 3].reshape(-1, 4) * s
        m = sc >= conf
        boxes.append(np.concatenate([c[m] - bb[m, :2], c[m] + bb[m, 2:]], 1))
        scores.append(sc[m])
    b, sc = np.concatenate(boxes), np.concatenate(scores)
    return [(b[k], 0) for k in nms(b, sc, 0.4)]


def match(ref: list, test: list) -> tuple[int, int, int]:
    used, hit = set(), 0
    for rb, rc in ref:
        cands = [(iou(rb, tb), j) for j, (tb, tc) in enumerate(test) if j not in used and tc == rc]
        if cands and max(cands)[0] >= 0.5:
            used.add(max(cands)[1])
            hit += 1
    return hit, len(ref), len(test)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def quality(model: str, ref: list, test: list) -> str:
    kind = SPECS[model].kind
    if kind in ("det", "scrfd"):
        tot = np.zeros(3, int)
        for r, t in zip(ref, test, strict=True):
            if kind == "det":
                size = 416 if model == "yolox" else 640
                tot += match(decode_yolox(r[0], size), decode_yolox(t[0], size))
            else:
                tot += match(decode_scrfd(r), decode_scrfd(t))
        hit, nr, nt = tot
        return f"recall {hit / max(nr, 1):.3f}, precision {hit / max(nt, 1):.3f} ({nr} ref objects)"
    if kind == "ocr":
        same = sum(
            np.array_equal(r[0].argmax(-1), t[0].argmax(-1)) for r, t in zip(ref, test, strict=True)
        )
        chars = np.mean(
            [np.mean(r[0].argmax(-1) == t[0].argmax(-1)) for r, t in zip(ref, test, strict=True)]
        )
        return f"plates identical {same / len(ref):.3f}, characters {chars:.3f}"
    cos = [cosine(r[0], t[0]) for r, t in zip(ref, test, strict=True)]
    msg = f"cosine median {statistics.median(cos):.4f}, min {min(cos):.4f}"
    if model == "clip":
        e_r = np.stack([r[0].ravel() / np.linalg.norm(r[0]) for r in ref])
        e_t = np.stack([t[0].ravel() / np.linalg.norm(t[0]) for t in test])
        s_r, s_t = e_r @ e_r.T, e_t @ e_t.T
        np.fill_diagonal(s_r, -1)
        np.fill_diagonal(s_t, -1)
        msg += f", nearest-neighbour agreement {np.mean(s_r.argmax(1) == s_t.argmax(1)):.3f}"
    return msg


def cmd_report(a: argparse.Namespace) -> None:
    runs = []
    for p in a.results:
        with open(p, "rb") as f:
            runs.append(pickle.load(f))
    ref = {r["model"]: r for r in runs if r["backend"] == "cpu"}
    power = {}
    if a.power:
        samples = [tuple(map(float, ln.split())) for ln in open(a.power) if ln.strip()]
        for r in runs:
            if r["sustain"]:
                s0, s1, n = r["sustain"]
                w = [p for t, p in samples if s0 + 2 <= t <= s1]
                if w:
                    power[(r["model"], r["backend"])] = (statistics.mean(w), n / (s1 - s0))
    idle = statistics.median(p for _, p in samples) if a.power and a.idle is None else a.idle
    print(
        "| model | backend | latency median (p90) | host RAM | sustained FPS | power | quality vs CPU fp32 |"
    )
    print("|---|---|---|---|---|---|---|")
    for r in sorted(runs, key=lambda r: (r["model"], r["backend"])):
        lat = sorted(r["latency"])
        p90 = lat[int(len(lat) * 0.9)]
        q = (
            "reference"
            if r["backend"] == "cpu"
            else quality(r["model"], ref[r["model"]]["outputs"], r["outputs"])
        )
        pw, fps = power.get((r["model"], r["backend"]), (None, None))
        pws = "-" if pw is None else f"{pw:.1f} W" + (f" (+{pw - idle:.1f})" if idle else "")
        fpss = "-" if fps is None else f"{fps:.0f}"
        print(
            f"| {r['model']} | {r['backend']} | {statistics.median(lat) * 1e3:.2f} ms ({p90 * 1e3:.2f}) "
            f"| {r['mem_mb']:+.0f} MB | {fpss} | {pws} | {q} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=sorted(SPECS))
    r.add_argument("--backend", required=True, choices=["cpu", "cuda", "trt", "deepx", "hailo"])
    r.add_argument("--artifact", required=True, help=".onnx, .dxnn or .hef")
    r.add_argument("--images", required=True)
    r.add_argument("--limit", type=int, default=200)
    r.add_argument("--warmup", type=int, default=5)
    r.add_argument(
        "--sustain", type=float, default=0, help="seconds of back-to-back inference for power"
    )
    r.add_argument("--cache", default="trt_cache")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("results", nargs="+")
    p.add_argument("--power", help="file with '<unix time> <watts>' lines sampled during the runs")
    p.add_argument("--idle", type=float, help="idle power in W (default: median of samples)")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
