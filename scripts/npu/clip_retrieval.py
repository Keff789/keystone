"""Text-to-image retrieval agreement of CLIP image embeddings against an fp32 reference.

Uses bench.py result pickles (model clip) that were run on the same image folder. Text
queries are embedded once with the fp32 CLIP text model (Xenova/clip-vit-large-patch14).

    clip_retrieval.py --text-model text_model.onnx --tokenizer tokenizer.json \
        --ref results/clip_cpu.pkl results/clip_deepx.pkl results/clip_int8.pkl
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CLASSES = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle", "dog", "cat", "bird", "horse",
    "sheep", "cow", "boat", "airplane", "train", "traffic light", "bench", "umbrella",
    "backpack", "handbag", "suitcase", "chair", "potted plant", "bottle", "cup", "laptop",
]  # fmt: skip
QUERIES = [f"a photo of a {c}" for c in CLASSES] + [
    "a person carrying a package", "a delivery van", "a red car", "a white car",
    "a person riding a bicycle", "a child", "a person walking a dog", "a person in a dark jacket",
    "an animal in the grass", "a vehicle at night", "a group of people", "a person with an umbrella",
]  # fmt: skip
EOS = 49407


def embed_texts(model: str, tokenizer: str, texts: list[str]) -> np.ndarray:
    """Tokenize like Keystone (lower-case, EOS padding); handles Xenova and Immich exports."""
    tok = Tokenizer.from_file(tokenizer)
    tok.no_padding()
    tok.no_truncation()
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    names = [o.name for o in sess.get_outputs()]
    out_name = "text_embeds" if "text_embeds" in names else names[0]
    seqs = [tok.encode(t.lower()).ids[:77] for t in texts]
    width = inp.shape[1] if isinstance(inp.shape[1], int) else max(map(len, seqs))
    ids = np.full((len(seqs), width), EOS, np.int32 if inp.type == "tensor(int32)" else np.int64)
    for i, seq in enumerate(seqs):
        ids[i, : len(seq)] = seq
    step = 1 if inp.shape[0] == 1 else len(ids)
    out = np.concatenate(
        [sess.run([out_name], {inp.name: ids[i : i + step]})[0] for i in range(0, len(ids), step)]
    )
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def image_embeds(path: str) -> tuple[str, np.ndarray]:
    with open(path, "rb") as f:
        r = pickle.load(f)
    x = np.stack([o[0].reshape(-1) for o in r["outputs"]])
    label = r.get("label") or path.rsplit("/", 1)[-1].removesuffix(".pkl")
    return label, x / np.linalg.norm(x, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("results", nargs="+")
    a = ap.parse_args()

    t = embed_texts(a.text_model, a.tokenizer, QUERIES)
    _, ref = image_embeds(a.ref)
    s_ref = ref @ t.T  # images x queries
    top_ref = np.argsort(-s_ref, axis=0)[: a.k]
    cls_ref = s_ref[:, : len(CLASSES)].argmax(1)
    print(f"{len(ref)} images, {len(QUERIES)} queries, k={a.k}\n")
    print(
        "| backend | top-k overlap (mean / worst query) | top-1 same | zero-shot class agreement |"
    )
    print("|---|---|---|---|")
    for path in a.results:
        label, x = image_embeds(path)
        s = x @ t.T
        top = np.argsort(-s, axis=0)[: a.k]
        overlap = [len(set(top[:, q]) & set(top_ref[:, q])) / a.k for q in range(len(QUERIES))]
        top1 = float(np.mean(top[0] == top_ref[0]))
        cls = float(np.mean(s[:, : len(CLASSES)].argmax(1) == cls_ref))
        print(f"| {label} | {np.mean(overlap):.2f} / {min(overlap):.2f} | {top1:.2f} | {cls:.3f} |")


if __name__ == "__main__":
    main()
