#!/usr/bin/env python3
"""Exploratory event-level next-event prediction with kNN retrieval."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from run_sae_event_pipeline import l2norm_rows, train_event_sae  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

L = 32


def build_event_meta():
    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    N = X.shape[0]
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    parts = segs["participant"].to_numpy()
    seg_local = segs["segment_local_idx"].to_numpy()
    events = load_all_events()
    key2 = events.set_index("event_key")[["app_name", "is_llm_event"]].to_dict("index")
    ev_app, ev_llm, ev_person, ev_key = [], [], [], []
    for sid in range(N):
        keys = json.loads(segs.iloc[sid]["event_keys"])
        for pos in range(L):
            k = keys[pos] if pos < len(keys) else None
            m = key2.get(k, {})
            ev_app.append(m.get("app_name", "") or "")
            ev_llm.append(1 if m.get("is_llm_event", False) else 0)
            ev_person.append(parts[sid])
            ev_key.append((parts[sid], seg_local[sid], pos))
    return (X.reshape(N * L, 1024), np.array(ev_app), np.array(ev_llm, int),
            np.array(ev_person), ev_key)


def build_next_and_split(ev_person, ev_key):
    n = len(ev_person)
    persons = sorted(set(ev_person.tolist()))
    nxt = -np.ones(n, int)
    is_train = np.zeros(n, bool)
    for p in persons:
        idx = [i for i in range(n) if ev_person[i] == p]
        idx.sort(key=lambda i: ev_key[i][1:])   # (seg_local, pos)
        cut = int(len(idx) * 0.8)
        for i in idx[:cut]:
            is_train[i] = True
        for k in range(len(idx) - 1):
            nxt[idx[k]] = idx[k + 1]
    return nxt, is_train


def knn_next(repr_NE, nxt, is_train, ev_app, ev_llm, device, topk=10):
    has_next = nxt >= 0
    gal = np.where(has_next & is_train)[0]
    test = np.where(has_next & ~is_train)[0]
    gal_next_app = ev_app[nxt[gal]]
    gal_next_llm = ev_llm[nxt[gal]].astype(np.float32)

    R = torch.from_numpy(repr_NE).float().to(device)
    R = R / R.norm(dim=1, keepdim=True).clamp_min(1e-9)
    Rg = R[torch.from_numpy(gal).to(device)]              # (G,E)
    gapp = np.asarray(gal_next_app)

    pred_app, score_llm = [], []
    bs = 1024
    test_t = torch.from_numpy(test).to(device)
    for i in range(0, len(test), bs):
        q = R[test_t[i:i + bs]]                           # (B,E)
        sims = q @ Rg.T                                   # (B,G)
        topi = sims.topk(topk, dim=1).indices.cpu().numpy()
        for row in topi:
            pred_app.append(Counter(gapp[row].tolist()).most_common(1)[0][0])
            score_llm.append(float(gal_next_llm[row].mean()))
    return test, np.array(pred_app, dtype=object), np.array(score_llm)


def metrics(test, pred_app, score_llm, nxt, ev_app, ev_llm):
    cur_app = ev_app[test]; nx_app = ev_app[nxt[test]]
    cur_llm = ev_llm[test]; nx_llm = ev_llm[nxt[test]]
    app_all = float(np.mean(pred_app == nx_app))
    tr = nx_app != cur_app
    app_tr = float(np.mean((pred_app == nx_app)[tr])) if tr.sum() else 0.0
    llm_all = float(roc_auc_score(nx_llm, score_llm)) if len(set(nx_llm)) > 1 else float("nan")
    trl = nx_llm != cur_llm
    llm_tr = (float(roc_auc_score(nx_llm[trl], score_llm[trl]))
              if trl.sum() and len(set(nx_llm[trl].tolist())) > 1 else float("nan"))
    return app_all, app_tr, int(tr.sum()), llm_all, llm_tr, int(trl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    ev_raw, ev_app, ev_llm, ev_person, ev_key = build_event_meta()
    n = len(ev_app)
    ev = l2norm_rows(ev_raw)
    nxt, is_train = build_next_and_split(ev_person, ev_key)
    print(f"[*] 事件 {n}, is_llm 占比 {ev_llm.mean():.2f}", flush=True)

    rows = []

    has_next = nxt >= 0
    test = np.where(has_next & ~is_train)[0]
    p_app = ev_app[test]
    p_llm = ev_llm[test].astype(float)
    rows.append(("persistence", *metrics(test, p_app, p_llm, nxt, ev_app, ev_llm)))

    t, pa, sl = knn_next(ev, nxt, is_train, ev_app, ev_llm, dev)
    rows.append(("knn_raw_emb", *metrics(t, pa, sl, nxt, ev_app, ev_llm)))

    # kNN SAE K=64
    _, code64, _, _ = train_event_sae(ev, 64, args.epochs, 4096, 1e-3, 0.04,
                                      method="topk", topk=4, resample_every=50, device=dev)
    t, pa, sl = knn_next(code64, nxt, is_train, ev_app, ev_llm, dev)
    rows.append(("knn_sae_K64", *metrics(t, pa, sl, nxt, ev_app, ev_llm)))

    # kNN SAE K=16384
    _, code16384, _, _ = train_event_sae(ev, 16384, args.epochs, 4096, 1e-3, 0.04,
                                         method="topk", topk=8, resample_every=50, device=dev)
    t, pa, sl = knn_next(code16384, nxt, is_train, ev_app, ev_llm, dev)
    rows.append(("knn_sae_K16384", *metrics(t, pa, sl, nxt, ev_app, ev_llm)))

    print("\n" + "=" * 78)
    print("事件级 next-event 预测")
    print("=" * 78)
    print(f"  {'方法':<16}{'app全体↑':>10}{'app转变↑':>10}{'llmAUC全体↑':>13}{'llmAUC转变↑':>13}")
    for name, aa, at, ntr, la, lt, ntrl in rows:
        lt_s = f"{lt:.3f}" if lt == lt else "  nan"
        print(f"  {name:<16}{aa:>10.3f}{at:>10.3f}{la:>13.3f}{lt_s:>13}")
    print(f"\n  app 转变事件≈{rows[0][3]}, AI 转变事件≈{rows[0][6]}")

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    (out / "event_predict.json").write_text(
        json.dumps({r[0]: {"app_all": r[1], "app_trans": r[2],
                           "llm_auc_all": r[4], "llm_auc_trans": r[5]} for r in rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] -> {out / 'event_predict.json'}")


if __name__ == "__main__":
    main()
