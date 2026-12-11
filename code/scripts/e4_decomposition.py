#!/usr/bin/env python3
"""Exploratory: purity of named decompositions on unseen domain combinations."""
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
from eval_composition import DOM_LIST  # noqa: E402
from eval_compositional_sae import train_seg_sae  # noqa: E402
from run_sae_event_pipeline import l2norm_rows  # noqa: E402

L = 32


def atom_domains(R, Y, single_mask, min_seg=5):
    K = R.shape[1]
    act = np.zeros((len(DOM_LIST), K))
    for d in range(len(DOM_LIST)):
        m = single_mask & (Y[:, d] == 1)
        if m.sum() >= min_seg:
            act[d] = R[m].mean(0)
    assign = act.argmax(0).astype(int)
    assign[act.max(0) <= 1e-8] = -1
    return assign


def assign_from_head(W):
    assign = W.argmax(0).astype(int)
    assign[W.max(0) <= 0] = -1
    return assign


def eval_decomp(R, Y, combos, assign, m=10):
    all_pur, all_both = [], []
    per_combo = {}
    for (a, b), _ in combos:
        mask = (Y[:, a] == 1) & (Y[:, b] == 1)
        if mask.sum() < MIN_SEG:
            continue
        purs, boths = [], []
        for s in np.where(mask)[0]:
            top = np.argsort(-R[s])[:m]
            doms = assign[top]
            purs.append(float(np.mean((doms == a) | (doms == b))))
            boths.append(1.0 if (a in doms and b in doms) else 0.0)
        per_combo[f"{DOM_LIST[a]}+{DOM_LIST[b]}"] = (
            round(float(np.mean(purs)), 3), round(float(np.mean(boths)), 3), int(mask.sum()))
        all_pur += purs
        all_both += boths
    return float(np.mean(all_pur)), float(np.mean(all_both)), per_combo


def perm_baseline(R, Y, combos, assign, m=10, B=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.where(assign >= 0)[0]
    purs, boths = [], []
    for _ in range(B):
        sh = assign.copy()
        sh[idx] = rng.permutation(assign[idx])
        p, b, _ = eval_decomp(R, Y, combos, sh, m)
        purs.append(p)
        boths.append(b)
    return float(np.mean(purs)), float(np.mean(boths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--m", type=int, default=10)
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

    res = {}
    example_shown = False
    for name, lam in [("sparse+align", 1.0), ("sparse_noalign", 0.0)]:
        purs, boths = [], []
        for sd in args.seeds:
            R, W, _ = train_seg_sae(Xn, Y, single_mask, args.k, args.epochs, lam,
                                    args.topk, dev, sparse=True, seed=sd,
                                    return_align=True)
            assign = assign_from_head(W) if lam > 0 else atom_domains(R, Y, single_mask)
            p, b, per_combo = eval_decomp(R, Y, combos, assign, args.m)
            purs.append(p)
            boths.append(b)
            if sd == args.seeds[0]:
                pn, bn = perm_baseline(R, Y, combos, assign, args.m)
                res[f"{name}_perm"] = {"purity": round(pn, 3), "both": round(bn, 3)}
                res[f"{name}_per_combo"] = per_combo
                if not example_shown and lam > 0:
                    (a, b) = combos[0][0]
                    mask = (Y[:, a] == 1) & (Y[:, b] == 1)
                    print(f"\n  案例（{DOM_LIST[a]}+{DOM_LIST[b]} 组合段的 top-5 原子领域）：")
                    for s in np.where(mask)[0][:3]:
                        top = np.argsort(-R[s])[:5]
                        names = [DOM_LIST[assign[t]] if assign[t] >= 0 else "无" for t in top]
                        print(f"    段{s}: {names}")
                    example_shown = True
        res[name] = {"purity": round(float(np.mean(purs)), 3),
                     "purity_std": round(float(np.std(purs)), 3),
                     "both": round(float(np.mean(boths)), 3),
                     "both_std": round(float(np.std(boths)), 3)}
        print(f"[*] {name:<16} purity@{args.m}={np.mean(purs):.3f}±{np.std(purs):.3f}  "
              f"both@{args.m}={np.mean(boths):.3f}±{np.std(boths):.3f}", flush=True)

    print("\n" + "=" * 64)
    print(f"E4：未见组合可命名分解（top-{args.m} 原子，{len(args.seeds)} seeds）")
    print("=" * 64)
    print(f"  {'配置':<18}{'purity':>10}{'both(成功分解)':>16}")
    print(f"  {'sparse+align':<18}{res['sparse+align']['purity']:>10.3f}"
          f"{res['sparse+align']['both']:>16.3f}")
    print(f"  {'sparse 无对齐':<18}{res['sparse_noalign']['purity']:>10.3f}"
          f"{res['sparse_noalign']['both']:>16.3f}")
    print(f"  {'置换基线(align)':<18}{res['sparse+align_perm']['purity']:>10.3f}"
          f"{res['sparse+align_perm']['both']:>16.3f}")
    print("  稠密：无原子身份，结构上无法做命名分解（论文中定性说明）")

    out = OUTPUT_ROOT / "eval_fair"
    (out / "e4_decomposition.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out / 'e4_decomposition.json'}")


if __name__ == "__main__":
    main()
