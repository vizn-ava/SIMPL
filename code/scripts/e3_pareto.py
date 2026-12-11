#!/usr/bin/env python3
"""Exploratory: sparsity-performance curve under LLM domain labels."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e2_main_table import MIN_SEG, load_llm_labels  # noqa: E402
from eval_composition import eval_repr  # noqa: E402
from eval_compositional_sae import train_seg_sae  # noqa: E402
from run_sae_event_pipeline import l2norm_rows  # noqa: E402

L = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lambda-align", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    Y = load_llm_labels(N)
    single_mask = (Y.sum(1) == 1)
    pair_cnt = Counter()
    for i in range(N):
        for a, b in combinations(np.where(Y[i] == 1)[0].tolist(), 2):
            pair_cnt[(a, b)] += 1
    combos = pair_cnt.most_common()

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    Xn = l2norm_rows(X.reshape(N * L, 1024)).reshape(N, L, 1024)

    curve = {}
    nc = 0
    for tk in [4, 8, 16, 32, 64]:
        f1s = []
        for sd in args.seeds:
            R = train_seg_sae(Xn, Y, single_mask, args.k, args.epochs,
                              args.lambda_align, tk, dev, sparse=True, seed=sd)
            f1, nc, _ = eval_repr(f"tk{tk}", R, Y, combos, min_seg=MIN_SEG)
            f1s.append(f1)
        curve[f"topk={tk}"] = {"mean": round(float(np.mean(f1s)), 3),
                               "std": round(float(np.std(f1s)), 3)}
        print(f"[*] sparse+align topk={tk:<3} F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}",
              flush=True)

    f1s = []
    for sd in args.seeds:
        R = train_seg_sae(Xn, Y, single_mask, args.k, args.epochs,
                          args.lambda_align, 4, dev, sparse=False, seed=sd)
        f1, _, _ = eval_repr("dense", R, Y, combos, min_seg=MIN_SEG)
        f1s.append(f1)
    dense = round(float(np.mean(f1s)), 3)
    curve["dense(上限)"] = {"mean": dense, "std": round(float(np.std(f1s)), 3)}
    print(f"[*] dense+align          F1={dense:.3f}", flush=True)

    print("\n" + "=" * 56)
    print(f"E3 Pareto：稀疏度 vs 组合泛化 F1（LLM 标签，{nc} 组合）")
    print("=" * 56)
    for name, v in curve.items():
        bar = "#" * int(v["mean"] * 50)
        print(f"  {name:<12} {v['mean']:.3f}  {bar}")

    out = OUTPUT_ROOT / "eval_fair"
    (out / "e3_pareto.json").write_text(
        json.dumps({"curve": curve, "n_combos": nc, "K": args.k,
                    "seeds": args.seeds}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n[OK] -> {out / 'e3_pareto.json'}")


if __name__ == "__main__":
    main()
