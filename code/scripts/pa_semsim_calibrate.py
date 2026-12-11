#!/usr/bin/env python3
"""SemSim calibration: cosine similarity of predicted and gold queries under several embedding models, with a random-pair floor."""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

OUT_DIR = OUTPUT_ROOT / "proagent"


def load_pairs(run: str) -> tuple[list[str], list[str]]:
    pool = {s["sid"]: s for s in load_pool()}
    preds, refs = [], []
    for line in open(OUT_DIR / f"{run}.jsonl", encoding="utf-8"):
        rec = json.loads(line)
        s = pool.get(rec["sid"])
        if not s or s["label"] != 1 or not s["queries"]:
            continue
        q = rec["pred"].get("query")
        if q:
            preds.append(q[:1000])
            refs.append(" ".join(s["queries"])[:1000])
    return preds, refs


def cos_stats(vp: np.ndarray, vr: np.ndarray) -> tuple[float, float]:
    vp = vp / (np.linalg.norm(vp, axis=1, keepdims=True) + 1e-9)
    vr = vr / (np.linalg.norm(vr, axis=1, keepdims=True) + 1e-9)
    paired = float((vp * vr).sum(axis=1).mean())
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(vr))
    floor = float((vp * vr[perm]).sum(axis=1).mean())
    return paired, floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="qwen3-max_zeroshot_n500_seed0")
    args = ap.parse_args()

    preds, refs = load_pairs(args.run)
    print(f"配对数 {len(preds)}（来自 {args.run}）\n")
    print(f"{'embedding 模型':<42}{'配对均值':>10}{'随机floor':>10}")

    from src.qwen_embed import embed_texts
    vp = embed_texts(preds, show_progress=False)
    vr = embed_texts(refs, show_progress=False)
    m, f = cos_stats(vp, vr)
    print(f"{'text-embedding-v3 (DashScope)':<42}{m:>10.3f}{f:>10.3f}")

    from sentence_transformers import SentenceTransformer
    for name in [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ]:
        try:
            st = SentenceTransformer(name)
            vp = st.encode(preds, show_progress_bar=False, batch_size=64)
            vr = st.encode(refs, show_progress_bar=False, batch_size=64)
            m, f = cos_stats(np.asarray(vp), np.asarray(vr))
            print(f"{name.split('/')[-1] + ' (local)':<42}{m:>10.3f}{f:>10.3f}")
        except Exception as e:
            print(f"{name:<42} 加载失败: {str(e)[:80]}")

    print("\n论文锚点：Zero-shot SemSim ≈ 0.275–0.286（各模型都挤在此窄带）")


if __name__ == "__main__":
    main()
