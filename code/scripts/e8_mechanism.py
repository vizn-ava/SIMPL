#!/usr/bin/env python3
"""Exploratory analysis of segment-level versus event-level nearest-class-mean classifiers."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import nnls
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e2_main_table import MIN_SEG, load_llm_labels  # noqa: E402
from eval_composition import DOM_LIST  # noqa: E402
from eval_compositional_sae import train_seg_sae  # noqa: E402
from run_sae_event_pipeline import l2norm_rows  # noqa: E402

L = 32
ND = len(DOM_LIST)


def get_combos(Y):
    pc = Counter()
    for i in range(len(Y)):
        for a, b in combinations(np.where(Y[i] == 1)[0].tolist(), 2):
            pc[(a, b)] += 1
    return pc.most_common()


def build_protos(emb_n, Y, single_mask):
    P = np.zeros((ND, emb_n.shape[1]), dtype=np.float32)
    for d in range(ND):
        m = single_mask & (Y[:, d] == 1)
        if m.sum() > 0:
            p = emb_n[m].mean(0)
            P[d] = p / (np.linalg.norm(p) + 1e-9)
    return P


def tune_thresholds(S, Ytr, rows):
    ths = np.zeros(ND)
    for d in range(ND):
        cand = np.quantile(S[rows, d], np.linspace(0.2, 0.97, 20))
        best_f, best_t = -1, 0.5
        for t in cand:
            f = f1_score(Ytr[rows, d], (S[rows, d] > t).astype(int), zero_division=0)
            if f > best_f:
                best_f, best_t = f, t
        ths[d] = best_t
    return ths


def combo_f1(S, Y, combos, strict_singleton=None, min_seg=MIN_SEG):
    f1s = []
    for (a, b), _ in combos:
        both = (Y[:, a] == 1) & (Y[:, b] == 1)
        if both.sum() < min_seg:
            continue
        te = np.where(both)[0]
        rows = np.where(strict_singleton)[0] if strict_singleton is not None \
            else np.where(~both)[0]
        ths = tune_thresholds(S, Y, rows)
        pred = (S[te] > ths[None, :]).astype(int)
        f1s.append(f1_score(Y[te][:, [a, b]], pred[:, [a, b]],
                            average="macro", zero_division=0))
    return float(np.mean(f1s)), len(f1s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    rng = np.random.default_rng(0)

    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    Y = load_llm_labels(N)
    single_mask = (Y.sum(1) == 1)
    combos = get_combos(Y)

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    ev = l2norm_rows(X.reshape(N * L, 1024))
    Xn = ev.reshape(N, L, 1024)
    emb = X.mean(1)
    emb_n = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    protos = build_protos(emb_n, Y, single_mask)            # (7,1024)

    S_seg_ncm = emb_n @ protos.T
    ev_sim = ev @ protos.T                                   # (N*L,7)
    S_evt_ncm = ev_sim.reshape(N, L, ND).max(1)

    print("[*] 训练 ours（dense+align, 2 seeds, 带事件 code）...", flush=True)
    S_ours_mean = np.zeros((N, ND))
    S_ours_max = np.zeros((N, ND))
    R_ours = None
    for sd in [0, 1]:
        R, W, b, Z = train_seg_sae(Xn, Y, single_mask, 1024, 300, 1.0, 16, dev,
                                   sparse=False, seed=sd, return_align=True,
                                   return_event_codes=True)
        S_ours_mean += (R @ W.T + b) / 2
        ev_logit = (Z @ W.T + b).reshape(N, L, ND)
        S_ours_max += ev_logit.max(1) / 2
        if sd == 0:
            R_ours = R
    Rn = R_ours / (np.linalg.norm(R_ours, axis=1, keepdims=True) + 1e-9)
    protos_R = build_protos(Rn, Y, single_mask)
    S_ncm_on_ours = Rn @ protos_R.T

    print("\n[A] 锚定层级（标准协议 / 严格协议）", flush=True)
    a_res = {}
    for name, S in [("seg_NCM(段级原型)", S_seg_ncm), ("event_NCM(事件级原型)", S_evt_ncm),
                    ("ours_head(段均值)", S_ours_mean), ("ours_head(事件max)", S_ours_max),
                    ("NCM_on_ours(杂交)", S_ncm_on_ours)]:
        f_std, nc = combo_f1(S, Y, combos)
        f_strict, _ = combo_f1(S, Y, combos, strict_singleton=single_mask)
        a_res[name] = {"standard": round(f_std, 3), "strict": round(f_strict, 3)}
        print(f"    {name:<22} 标准={f_std:.3f}  严格={f_strict:.3f}", flush=True)

    print("\n[B] 稀释-早期检测（合成混合段，少数域 recall）", flush=True)
    ths = {"seg_NCM": tune_thresholds(S_seg_ncm, Y, np.arange(N)),
           "event_NCM": tune_thresholds(S_evt_ncm, Y, np.arange(N)),
           "ours_mean": tune_thresholds(S_ours_mean, Y, np.arange(N)),
           "ours_max": tune_thresholds(S_ours_max, Y, np.arange(N))}
    sing_by_dom = {d: np.where(single_mask & (Y[:, d] == 1))[0] for d in range(ND)}
    ks = [2, 4, 8, 16]
    n_trial = 60
    b_res = {m: {k: [] for k in ks} for m in ths}
    lin_x, lin_y = [], []
    for (A, B) in permutations(range(ND), 2):
        if len(sing_by_dom[A]) < 3 or len(sing_by_dom[B]) < 3:
            continue
        for k in ks:
            for _ in range(n_trial // 10):
                sa = int(rng.choice(sing_by_dom[A]))
                sb = int(rng.choice(sing_by_dom[B]))
                ia = sa * L + rng.permutation(L)
                ib = sb * L + rng.permutation(L)[:k]
                idx = np.concatenate([ia[:L - k], ib])
                e_mix = ev[idx].mean(0)
                e_mix = e_mix / (np.linalg.norm(e_mix) + 1e-9)
                s_seg = float(e_mix @ protos[B])
                s_evt = float((ev[idx] @ protos[B]).max())
                b_res["seg_NCM"][k].append(1.0 if s_seg > ths["seg_NCM"][B] else 0.0)
                b_res["event_NCM"][k].append(1.0 if s_evt > ths["event_NCM"][B] else 0.0)
                w, _ = nnls(protos.T, e_mix)
                w = w / (w.sum() + 1e-9)
                lin_x.append(k / L)
                lin_y.append(float(w[B]))
    print(f"    {'k(注入B事件数)':<14}{'seg_NCM召回':>12}{'event_NCM召回':>14}")
    for k in ks:
        print(f"    {k:<14}{np.mean(b_res['seg_NCM'][k]):>12.3f}"
              f"{np.mean(b_res['event_NCM'][k]):>14.3f}", flush=True)

    lin_x, lin_y = np.array(lin_x), np.array(lin_y)
    r = float(np.corrcoef(lin_x, lin_y)[0, 1])
    print(f"\n[C] 混合线性性：NNLS 权重 vs 真实注入比例  Pearson r={r:.3f} (R^2={r*r:.3f})",
          flush=True)

    out = {"A_anchoring": a_res,
           "B_dilution_recall": {m: {str(k): round(float(np.mean(v[k])), 3) for k in ks}
                                 for m, v in b_res.items() if m in ("seg_NCM", "event_NCM")},
           "C_linearity_pearson_r": round(r, 3)}
    (OUTPUT_ROOT / "eval_fair" / "e8_mechanism.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {OUTPUT_ROOT / 'eval_fair' / 'e8_mechanism.json'}")


if __name__ == "__main__":
    main()
