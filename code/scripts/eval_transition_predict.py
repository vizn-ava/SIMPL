#!/usr/bin/env python3
"""Exploratory next-segment prediction evaluated only on behavior-transition segments."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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


def mode_or(counter, default=""):
    return counter.most_common(1)[0][0] if counter else default


def markov_predict_app(R, dom_app, persons, order, k_hist=1):
    dom = R.argmax(0)
    train_ids, is_train = [], np.zeros(len(dom_app), bool)
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        for i in ids[:cut]:
            train_ids.append(i); is_train[i] = True

    atom_app = defaultdict(Counter)
    for i in train_ids:
        atom_app[int(dom[i])][dom_app[i]] += 1
    atom_app = {a: mode_or(c) for a, c in atom_app.items()}

    trans = defaultdict(Counter)
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        seq = ids[:cut]
        for a, b in zip(seq[:-1], seq[1:]):
            trans[int(dom[a])][int(dom[b])] += 1

    all_hit, tr_hit, n_all, n_tr = [], [], 0, 0
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        for t in range(max(1, cut), len(ids)):
            cur, tgt = ids[t - 1], ids[t]
            cur_atom = int(dom[cur])
            nxt_atom = mode_or(trans.get(cur_atom, Counter()), cur_atom)
            pred_app = atom_app.get(nxt_atom, dom_app[cur])
            true_app = dom_app[tgt]
            hit = (pred_app == true_app)
            all_hit.append(hit); n_all += 1
            if dom_app[tgt] != dom_app[cur]:
                tr_hit.append(hit); n_tr += 1
    return float(np.mean(all_hit)), (float(np.mean(tr_hit)) if tr_hit else 0.0), n_tr


def knn_predict_app(repr_ND, dom_app, persons, order, topk=5):
    N = repr_ND.shape[0]
    rn = repr_ND / (np.linalg.norm(repr_ND, axis=1, keepdims=True) + 1e-9)

    gal_idx, gal_next_app = [], []
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        seq = ids[:cut]
        for a, b in zip(seq[:-1], seq[1:]):
            gal_idx.append(a); gal_next_app.append(dom_app[b])
    gal = rn[gal_idx]                     # (G,D)
    gal_next_app = np.array(gal_next_app, dtype=object)

    all_hit, tr_hit = [], []
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        for t in range(max(1, cut), len(ids)):
            cur, tgt = ids[t - 1], ids[t]
            sims = gal @ rn[cur]
            top = np.argsort(-sims)[:topk]
            pred = mode_or(Counter(gal_next_app[top].tolist()))
            hit = (pred == dom_app[tgt])
            all_hit.append(hit)
            if dom_app[tgt] != dom_app[cur]:
                tr_hit.append(hit)
    return float(np.mean(all_hit)), (float(np.mean(tr_hit)) if tr_hit else 0.0), len(tr_hit)


def baseline_predict(dom_app, persons, order, mode="persistence"):
    train_person_app = {}
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        train_person_app[p] = mode_or(Counter(dom_app[i] for i in ids[:cut]))
    all_hit, tr_hit = [], []
    for p in persons:
        ids = order[p]
        cut = int(len(ids) * 0.8)
        for t in range(max(1, cut), len(ids)):
            cur, tgt = ids[t - 1], ids[t]
            if mode == "persistence":
                pred = dom_app[cur]
            else:                              # freq_person
                pred = train_person_app[p]
            hit = (pred == dom_app[tgt])
            all_hit.append(hit)
            if dom_app[tgt] != dom_app[cur]:
                tr_hit.append(hit)
    return float(np.mean(all_hit)), (float(np.mean(tr_hit)) if tr_hit else 0.0), len(tr_hit)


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
    dom_app = segs["dominant_app"].fillna("").to_numpy()
    persons, order = person_order(parts, seg_local, N)

    rows = []
    rows.append(("persistence", *baseline_predict(dom_app, persons, order, "persistence")))
    rows.append(("freq_person", *baseline_predict(dom_app, persons, order, "freq_person")))
    R32 = torch.load(DICT_OUTPUT_DIR / "R_global.pth", map_location="cpu", weights_only=True).numpy()
    rows.append(("markov_classic_K32", *markov_predict_app(R32, dom_app, persons, order)))
    R16384 = torch.load(OUTPUT_ROOT / "sae_event_topk_K16384" / "R_global.pth",
                        map_location="cpu", weights_only=True).numpy()
    rows.append(("markov_sae_K16384", *markov_predict_app(R16384, dom_app, persons, order)))
    ev = l2norm_rows(X.reshape(N * L, 1024))
    _, code64, _, _ = train_event_sae(ev, args.small_k, args.epochs, 4096, 1e-3, 0.04,
                                      method="topk", topk=4, resample_every=50, device=dev)
    R64 = aggregate_to_segments(code64, N)
    rows.append((f"markov_sae_K{args.small_k}", *markov_predict_app(R64, dom_app, persons, order)))

    target_emb = X.mean(1)
    rows.append(("knn_raw_emb", *knn_predict_app(target_emb, dom_app, persons, order)))
    rows.append(("knn_classic_K32", *knn_predict_app(R32.T, dom_app, persons, order)))
    rows.append(("knn_sae_K16384", *knn_predict_app(R16384.T, dom_app, persons, order)))
    rows.append((f"knn_sae_K{args.small_k}", *knn_predict_app(R64.T, dom_app, persons, order)))

    n_tr = rows[0][3]
    print("\n" + "=" * 64)
    print(f"下一段主导 app 预测（app top-1 命中）｜转变段数={n_tr}")
    print("=" * 64)
    print(f"  {'方法':<22}{'全体命中':>10}{'转变段命中':>12}")
    for name, ah, th, _ in rows:
        print(f"  {name:<22}{ah:>10.3f}{th:>12.3f}")
    print("\n注：转变段 = 下一段主导 app ≠ 当前段（persistence 在此必然失效）")

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    (out / "transition_predict.json").write_text(
        json.dumps({r[0]: {"all": r[1], "transition": r[2]} for r in rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] -> {out / 'transition_predict.json'}")


if __name__ == "__main__":
    main()
