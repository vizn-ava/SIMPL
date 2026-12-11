#!/usr/bin/env python3
"""Exploratory compositional-generalization experiment with LLM domain labels."""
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
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from eval_composition import DOM_LIST, eval_repr  # noqa: E402
from eval_compositional_sae import train_seg_sae  # noqa: E402
from run_sae_event_pipeline import l2norm_rows  # noqa: E402

L = 32
MIN_SEG = 15


def load_llm_labels(N):
    df = pd.read_csv(OUTPUT_ROOT / "eval_fair" / "seg_domains_llm.csv")
    Y = np.zeros((N, len(DOM_LIST)), int)
    for _, r in df.iterrows():
        sid = int(r["segment_id"])
        doms = "" if pd.isna(r["domains_llm"]) else str(r["domains_llm"])
        for d in doms.split("|"):
            if d in DOM_LIST:
                Y[sid, DOM_LIST.index(d)] = 1
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=16, help="稀疏可解释操作点")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lambda-align", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    Y = load_llm_labels(N)
    single_mask = (Y.sum(1) == 1)
    print(f"[*] LLM 标签：{N} 段，单领域 {int(single_mask.sum())}，"
          f"各领域正样本 {Y.sum(0).tolist()}", flush=True)

    pair_cnt = Counter()
    for i in range(N):
        for a, b in combinations(np.where(Y[i] == 1)[0].tolist(), 2):
            pair_cnt[(a, b)] += 1
    combos = pair_cnt.most_common()

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    Xn = l2norm_rows(X.reshape(N * L, 1024)).reshape(N, L, 1024)

    results = {}

    emb = X.mean(1)
    f1, nc, _ = eval_repr("raw_emb", emb, Y, combos, min_seg=MIN_SEG)
    results["raw_emb(1024)"] = {"mean": round(f1, 3), "std": 0.0}
    print(f"[*] raw_emb        F1={f1:.3f}  ({nc} 组合)", flush=True)

    pca = PCA(n_components=128, random_state=0).fit_transform(emb)
    f1, _, _ = eval_repr("pca", pca, Y, combos, min_seg=MIN_SEG)
    results["PCA(128)"] = {"mean": round(f1, 3), "std": 0.0}
    print(f"[*] PCA(128)       F1={f1:.3f}", flush=True)

    R32 = torch.load(DICT_OUTPUT_DIR / "R_global.pth", map_location="cpu",
                     weights_only=True).numpy().T
    f1, _, _ = eval_repr("classic", R32, Y, combos, min_seg=MIN_SEG)
    results["classic_dict(32)"] = {"mean": round(f1, 3), "std": 0.0}
    print(f"[*] classic_dict   F1={f1:.3f}", flush=True)

    configs = [
        (f"sparse(tk{args.topk})", True, 0.0),
        (f"sparse(tk{args.topk})+align", True, args.lambda_align),
        ("dense", False, 0.0),
        ("dense+align", False, args.lambda_align),
    ]
    for name, sparse, lam in configs:
        f1s = []
        for sd in args.seeds:
            R = train_seg_sae(Xn, Y, single_mask, args.k, args.epochs, lam,
                              args.topk, dev, sparse=sparse, seed=sd)
            f1, _, _ = eval_repr(name, R, Y, combos, min_seg=MIN_SEG)
            f1s.append(f1)
        results[name] = {"mean": round(float(np.mean(f1s)), 3),
                         "std": round(float(np.std(f1s)), 3)}
        print(f"[*] {name:<22} F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}", flush=True)

    print("\n" + "=" * 64)
    print(f"E2 主表：held-out 组合领域识别 macro-F1（LLM 标签，{nc} 组合，"
          f"{len(args.seeds)} seeds）")
    print("=" * 64)
    print(f"  {'配置':<26}{'F1 (mean±std)':>18}")
    for name, v in results.items():
        print(f"  {name:<26}{v['mean']:.3f}±{v['std']:.3f}")

    d_align_sparse = (results[f"sparse(tk{args.topk})+align"]["mean"]
                      - results[f"sparse(tk{args.topk})"]["mean"])
    d_align_dense = results["dense+align"]["mean"] - results["dense"]["mean"]
    best_baseline = max(results["raw_emb(1024)"]["mean"], results["PCA(128)"]["mean"],
                        results["classic_dict(32)"]["mean"])
    flip = results["dense+align"]["mean"] > best_baseline
    print(f"\n  对齐增益：稀疏 {d_align_sparse:+.3f} / 稠密 {d_align_dense:+.3f}")
    print(f"  排名翻转（对齐 > 最强无训练 baseline {best_baseline:.3f}）："
          f"{'成立 [OK]' if flip else '不成立 [!]'}")
    go = (d_align_dense >= 0.2) and flip
    print(f"  go/no-go（对齐增益>=0.2 且排名翻转）：{'GO' if go else 'NO-GO'}")

    out = OUTPUT_ROOT / "eval_fair"
    (out / "e2_main_table.json").write_text(
        json.dumps({"results": results, "n_combos": nc,
                    "delta_align_sparse": d_align_sparse,
                    "delta_align_dense": d_align_dense,
                    "ranking_flip": bool(flip), "go": bool(go),
                    "K": args.k, "topk": args.topk, "seeds": args.seeds},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out / 'e2_main_table.json'}")


if __name__ == "__main__":
    main()
