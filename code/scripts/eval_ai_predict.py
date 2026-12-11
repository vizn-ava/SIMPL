#!/usr/bin/env python3
"""Exploratory: predicts whether the next segment involves heavy AI use."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from run_sae_event_pipeline import aggregate_to_segments, l2norm_rows, train_event_sae  # noqa: E402

L = 32


def person_order(parts, seg_local, N):
    persons = sorted(set(parts.tolist()))
    order = {}
    for p in persons:
        ids = [i for i in range(N) if parts[i] == p]
        ids.sort(key=lambda i: seg_local[i])
        order[p] = ids
    return persons, order


def collect(score_fn, is_high, llm_ratio, persons, order):
    sc, tr, istr = [], [], []
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        for t in range(max(1, cut), len(ids)):
            hist = ids[:t]
            cur, tgt = ids[t - 1], ids[t]
            sc.append(score_fn(cur, hist, p))
            tr.append(int(is_high[tgt]))
            istr.append(is_high[tgt] != is_high[cur])
    return np.array(sc, float), np.array(tr, int), np.array(istr, bool)


def auc_safe(y, s):
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else float("nan")


def report(name, sc, tr, istr, out_rows):
    all_auc = auc_safe(tr, sc)
    tr_auc = auc_safe(tr[istr], sc[istr])
    out_rows.append((name, all_auc, tr_auc, int(istr.sum())))


def knn_scorer(repr_ND, is_high, persons, order, topk=10):
    rn = repr_ND / (np.linalg.norm(repr_ND, axis=1, keepdims=True) + 1e-9)
    gal_idx, gal_next = [], []
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        seq = ids[:cut]
        for a, b in zip(seq[:-1], seq[1:]):
            gal_idx.append(a); gal_next.append(float(is_high[b]))
    gal = rn[gal_idx]
    gal_next = np.array(gal_next)

    def fn(cur, hist, p):
        sims = gal @ rn[cur]
        top = np.argsort(-sims)[:topk]
        return float(gal_next[top].mean())
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-k", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    N = X.shape[0]
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    parts = segs["participant"].to_numpy()
    seg_local = segs["segment_local_idx"].to_numpy()
    llm_ratio = segs["llm_ratio"].fillna(0.0).to_numpy().astype(float)
    thr = float(np.median(llm_ratio))
    is_high = (llm_ratio > thr).astype(int)
    persons, order = person_order(parts, seg_local, N)
    print(f"[*] high-AI 阈值(中位数)={thr:.3f}, high 段占比={is_high.mean():.2f}", flush=True)

    person_rate, glob_hi = {}, []
    for p in persons:
        ids = order[p]; cut = int(len(ids) * 0.8)
        tr_ids = ids[:cut]
        person_rate[p] = float(np.mean([is_high[i] for i in tr_ids])) if tr_ids else 0.0
        glob_hi += [is_high[i] for i in tr_ids]
    glob_rate = float(np.mean(glob_hi))

    rows = []
    report("persistence(当前AI率)", *collect(lambda cur, h, p: llm_ratio[cur], is_high, llm_ratio, persons, order), rows)
    report("freq_person", *collect(lambda cur, h, p: person_rate[p], is_high, llm_ratio, persons, order), rows)
    report("freq_global", *collect(lambda cur, h, p: glob_rate, is_high, llm_ratio, persons, order), rows)

    target_emb = X.mean(1)
    report("knn_raw_emb", *collect(knn_scorer(target_emb, is_high, persons, order), is_high, llm_ratio, persons, order), rows)

    R32 = torch.load(DICT_OUTPUT_DIR / "R_global.pth", map_location="cpu", weights_only=True).numpy()
    report("knn_classic_K32", *collect(knn_scorer(R32.T, is_high, persons, order), is_high, llm_ratio, persons, order), rows)

    R16384 = torch.load(OUTPUT_ROOT / "sae_event_topk_K16384" / "R_global.pth",
                        map_location="cpu", weights_only=True).numpy()
    report("knn_sae_K16384", *collect(knn_scorer(R16384.T, is_high, persons, order), is_high, llm_ratio, persons, order), rows)

    ev = l2norm_rows(X.reshape(N * L, 1024))
    _, code64, _, _ = train_event_sae(ev, args.small_k, args.epochs, 4096, 1e-3, 0.04,
                                      method="topk", topk=4, resample_every=50, device=dev)
    R64 = aggregate_to_segments(code64, N)
    report(f"knn_sae_K{args.small_k}", *collect(knn_scorer(R64.T, is_high, persons, order), is_high, llm_ratio, persons, order), rows)

    n_tr = rows[0][3]
    print("\n" + "=" * 64)
    print(f"下一段 AI 使用预测（AUC，越高越好）｜AI 状态转变段={n_tr}")
    print("=" * 64)
    print(f"  {'方法':<22}{'全体AUC':>10}{'转变段AUC':>12}")
    for name, aa, ta, _ in rows:
        print(f"  {name:<22}{aa:>10.3f}{ta:>12.3f}")
    print("\n注：转变段 = 下一段 AI 状态≠当前段；persistence 在此会失效")

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ai_predict.json").write_text(
        json.dumps({r[0]: {"all_auc": r[1], "transition_auc": r[2]} for r in rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] -> {out / 'ai_predict.json'}")


if __name__ == "__main__":
    main()
