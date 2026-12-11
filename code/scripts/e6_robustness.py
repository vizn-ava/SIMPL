#!/usr/bin/env python3
"""Exploratory robustness checks for the compositional protocol."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e2_main_table import load_llm_labels  # noqa: E402
from e2b_more_baselines import eval_with_clf  # noqa: E402
from eval_composition import DOM_LIST, eval_repr  # noqa: E402
from eval_compositional_sae import train_seg_sae  # noqa: E402
from run_sae_event_pipeline import l2norm_rows  # noqa: E402

L = 32


def get_combos(Y):
    pc = Counter()
    for i in range(len(Y)):
        for a, b in combinations(np.where(Y[i] == 1)[0].tolist(), 2):
            pc[(a, b)] += 1
    return pc.most_common()


def linear_clf():
    return MultiOutputClassifier(LogisticRegression(max_iter=1000, C=0.5))


def mlp_clf(seed=0):
    return MLPClassifier(hidden_layer_sizes=(256,), max_iter=400,
                         random_state=seed, early_stopping=True)


def strict_eval(Xr, Y, combos, single_mask, clf="linear", min_seg=15, min_pos=5):
    train = np.where(single_mask)[0]
    model = linear_clf() if clf == "linear" else mlp_clf()
    model.fit(Xr[train], Y[train])
    f1s, skipped = [], 0
    for (a, b), _ in combos:
        both = (Y[:, a] == 1) & (Y[:, b] == 1)
        if both.sum() < min_seg:
            continue
        if Y[train, a].sum() < min_pos or Y[train, b].sum() < min_pos:
            skipped += 1
            continue
        test = np.where(both)[0]
        pred = np.asarray(model.predict(Xr[test]))
        f1s.append(f1_score(Y[test][:, [a, b]], pred[:, [a, b]],
                            average="macro", zero_division=0))
    return float(np.mean(f1s)), len(f1s), skipped


def triple_eval(Xr, Y, clf="linear"):
    train = np.where(Y.sum(1) <= 2)[0]
    test = np.where(Y.sum(1) >= 3)[0]
    model = linear_clf() if clf == "linear" else mlp_clf()
    model.fit(Xr[train], Y[train])
    pred = np.asarray(model.predict(Xr[test]))
    return float(f1_score(Y[test], pred, average="samples", zero_division=0)), len(test)


def head_direct_eval(R, W, b, Y, combos, min_seg=15):
    logits = R @ W.T + b
    pred = (1 / (1 + np.exp(-logits)) > 0.5).astype(int)
    f1s = []
    for (a, b_), _ in combos:
        both = (Y[:, a] == 1) & (Y[:, b_] == 1)
        if both.sum() < min_seg:
            continue
        t = np.where(both)[0]
        f1s.append(f1_score(Y[t][:, [a, b_]], pred[t][:, [a, b_]],
                            average="macro", zero_division=0))
    return float(np.mean(f1s)), len(f1s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    Y = load_llm_labels(N)
    single_mask = (Y.sum(1) == 1)
    combos = get_combos(Y)
    sing_counts = Y[single_mask].sum(0).astype(int).tolist()
    print(f"[*] singleton 段 {int(single_mask.sum())}，各领域 singleton 数 "
          f"{dict(zip(DOM_LIST, sing_counts))}", flush=True)

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    Xn = l2norm_rows(X.reshape(N * L, 1024)).reshape(N, L, 1024)
    emb = X.mean(1)

    out = {}

    print("[*] 训练基座模型（dense+align / sparse tk16+align，seeds 0,1）...", flush=True)
    dense_runs, sparse_runs = [], []
    for sd in [0, 1]:
        dense_runs.append(train_seg_sae(Xn, Y, single_mask, args.k, args.epochs, 1.0,
                                        16, dev, sparse=False, seed=sd, return_align=True))
        sparse_runs.append(train_seg_sae(Xn, Y, single_mask, args.k, args.epochs, 1.0,
                                         16, dev, sparse=True, seed=sd, return_align=True))

    print("\n[A] 严格协议：probe 只见 singleton（含三域高阶测试）", flush=True)
    a_res = {}
    for name, runs in [("dense+align", dense_runs), ("sparse_tk16+align", sparse_runs)]:
        f1s = [strict_eval(r[0], Y, combos, single_mask)[0] for r in runs]
        tri = [triple_eval(r[0], Y)[0] for r in runs]
        a_res[name] = {"strict_pair_f1": round(float(np.mean(f1s)), 3),
                       "triple_f1": round(float(np.mean(tri)), 3)}
        print(f"    {name:<20} 严格双域={np.mean(f1s):.3f}  三域={np.mean(tri):.3f}", flush=True)
    f1e, nce, sk = strict_eval(emb, Y, combos, single_mask)
    trie, ntri = triple_eval(emb, Y)
    a_res["raw_emb(linear)"] = {"strict_pair_f1": round(f1e, 3), "triple_f1": round(trie, 3)}
    print(f"    raw_emb(linear)      严格双域={f1e:.3f}  三域={trie:.3f}", flush=True)
    f1m, _, _ = strict_eval(emb, Y, combos, single_mask, clf="mlp")
    trim, _ = triple_eval(emb, Y, clf="mlp")
    a_res["raw_emb(MLP)"] = {"strict_pair_f1": round(f1m, 3), "triple_f1": round(trim, 3)}
    print(f"    raw_emb(MLP)         严格双域={f1m:.3f}  三域={trim:.3f}  "
          f"(评估组合={nce}, 跳过={sk}, 三域段={ntri})", flush=True)
    out["A_strict"] = a_res

    print("\n[B] held-out 阈值消融（标准协议）", flush=True)
    b_res = {}
    for ms in [10, 15, 20, 30]:
        f1s = [eval_repr("d", r[0], Y, combos, min_seg=ms)[0] for r in dense_runs]
        f1b, ncb, _ = eval_repr("e", emb, Y, combos, min_seg=ms)
        b_res[f"min_seg={ms}"] = {"ours": round(float(np.mean(f1s)), 3),
                                  "raw_emb": round(f1b, 3), "n_combos": ncb}
        print(f"    min_seg={ms:<3} ours={np.mean(f1s):.3f}  emb={f1b:.3f}  组合数={ncb}", flush=True)
    out["B_minseg"] = b_res

    print("\n[C] λ 消融（dense, seed0）", flush=True)
    c_res = {}
    for lam in [0.1, 0.5, 1.0, 2.0]:
        if lam == 1.0:
            R = dense_runs[0][0]
        else:
            R = train_seg_sae(Xn, Y, single_mask, args.k, args.epochs, lam,
                              16, dev, sparse=False, seed=0)
        f1, _, _ = eval_repr("c", R, Y, combos, min_seg=15)
        c_res[f"lambda={lam}"] = round(f1, 3)
        print(f"    λ={lam:<4} F1={f1:.3f}", flush=True)
    out["C_lambda"] = c_res

    print("\n[D] K 消融（dense+align λ=1, seed0）", flush=True)
    d_res = {}
    for K in [256, 512, 1024, 2048]:
        if K == args.k:
            R = dense_runs[0][0]
        else:
            R = train_seg_sae(Xn, Y, single_mask, K, args.epochs, 1.0,
                              16, dev, sparse=False, seed=0)
        f1, _, _ = eval_repr("d", R, Y, combos, min_seg=15)
        d_res[f"K={K}"] = round(f1, 3)
        print(f"    K={K:<5} F1={f1:.3f}", flush=True)
    out["D_K"] = d_res

    print("\n[E] 对齐头直接预测（评估端零监督）", flush=True)
    f1s = [head_direct_eval(r[0], r[1], r[2], Y, combos)[0] for r in dense_runs]
    out["E_head_direct"] = {"dense+align": round(float(np.mean(f1s)), 3)}
    print(f"    dense+align 头直出 F1={np.mean(f1s):.3f}", flush=True)

    print("\n[F] MLP probe 用在我们的表示上（标准协议）", flush=True)
    f1, _ = eval_with_clf(lambda: mlp_clf(0), dense_runs[0][0], Y, combos)
    out["F_mlp_probe_on_ours"] = round(f1, 3)
    print(f"    ours+MLP probe F1={f1:.3f}（vs ours+linear 0.603 / emb+MLP 0.340）", flush=True)

    (OUTPUT_ROOT / "eval_fair" / "e6_robustness.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {OUTPUT_ROOT / 'eval_fair' / 'e6_robustness.json'}")


if __name__ == "__main__":
    main()
