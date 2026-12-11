#!/usr/bin/env python3
"""SIMPL trained on the raw stream and evaluated by transfer to the benchmark temporal 70/30 test set."""
from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402

EMB28 = OUTPUT_ROOT / "proagent" / "emb28k_raw.parquet"
EMB6K = OUTPUT_ROOT / "proagent" / "emb6000_reduced.parquet"
OUT = OUTPUT_ROOT / "proagent" / "ga_sae_28k"
OUT.mkdir(parents=True, exist_ok=True)
N_PROTO, TOPK, EPOCHS, LAPLACE_M, SEED = 64, 6, 300, 5.0, 0


def recent_ai(s, w=5):
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = int(labels.sum()), len(labels) - int(labels.sum())
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def prf(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = float((pred == y).mean())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"acc": acc, "p": p, "r": r, "f1": f1}


@torch.no_grad()
def encode(model, X):
    model.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    ws, rs = [], []
    for i in range(0, len(Xt), 512):
        w = model.encode(Xt[i:i + 512], sparsify=True)
        rs.append(model.decode(w).numpy())
        ws.append(w.numpy())
    return np.concatenate(ws, 0), np.concatenate(rs, 0)


def soft_p_help(W, y, m=LAPLACE_M):
    supp = W.sum(0) + 1e-8
    pos = (W * y[:, None]).sum(0)
    pbar = float(y.mean())
    return (pos + m * pbar) / (supp + m)


def usage_stats(W):
    usage = W.mean(0)
    un = usage / max(usage.sum(), 1e-8)
    return {"n_alive": int((usage > 1e-3).sum()),
            "usage_entropy": float(-(un * np.log(un + 1e-12)).sum())}


def expl_var(X, Xh):
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Rh = Xh / np.maximum(np.linalg.norm(Xh, axis=1, keepdims=True), 1e-8)
    cos = (Xn * Rh).sum(1)
    mean_dir = Xn.mean(0)
    mean_dir /= max(np.linalg.norm(mean_dir), 1e-8)
    base = 1.0 - (Xn * mean_dir).sum(1)
    return float(1.0 - (1.0 - cos).mean() / max(base.mean(), 1e-8))


def eval_on_bench(name, model, p_help, Xb_te, yb_te, cold, results):
    W_te, R_te = encode(model, Xb_te)
    mix = W_te @ p_help
    a = auc(mix, yb_te)
    m = prf(yb_te, (mix >= 0.5).astype(int))
    ca = auc(mix[cold], yb_te[cold])
    cm = prf(yb_te[cold], (mix[cold] >= 0.5).astype(int))
    ev = expl_var(Xb_te, R_te)
    row = {"name": name, "auc": a, **m, "cold_auc": ca, "cold_acc": cm["acc"],
           "cold_f1": cm["f1"], "expl_bench": ev}
    print(f"[{name}] AUC={a:.3f} Acc={m['acc']:.1%} F1={m['f1']:.1%} | "
          f"cold AUC={ca:.3f} Acc={cm['acc']:.1%} F1={cm['f1']:.1%} | expl={ev:.3f}")
    results.append(row)
    return row


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    e28 = pd.read_parquet(EMB28)
    e6k = pd.read_parquet(EMB6K).set_index("sid")
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}

    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr_sids, te_sids, cutoffs = [], [], {}
    for u, ss in by.items():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        tr_sids += [x["sid"] for x in ss[:k]]
        te_sids += [x["sid"] for x in ss[k:]]
        if k < len(ss):
            cutoffs[u] = ss[k]["timestamp"]

    def keep(row):
        cut = cutoffs.get(row.user)
        return cut is None or str(row.timestamp) < str(cut)

    mask = [keep(r) for r in e28.itertuples()]
    e28f = e28.loc[mask].reset_index(drop=True)
    print(f"28k 原始事件 {len(e28)} -> 防泄漏后 {len(e28f)} "
          f"(pos {e28f['label'].mean():.1%}) | bench train {len(tr_sids)} test {len(te_sids)}")

    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    y28 = e28f["label"].to_numpy(dtype=float)

    def pack(sids):
        X = np.stack([np.asarray(e6k.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2[sid]["label"] for sid in sids], float)
        cold = np.array([not recent_ai(sid2[sid]) for sid in sids])
        return X, y, cold

    Xb_tr, yb_tr, _ = pack(tr_sids)
    Xb_te, yb_te, cold = pack(te_sids)
    print(f"bench test cold={int(cold.sum())} pos_te={yb_te.mean():.1%}")

    results = []

    print("\n=== train SIMPL @ 28k (de-overlapped) ===")
    m28, meta28 = train_gasae(X28, n_proto=N_PROTO, topk=TOPK, epochs=EPOCHS,
                              batch_size=256, lr=2e-3, seed=SEED, device=device)
    torch.save(m28.state_dict(), OUT / "gasae_28k.pt")
    W28_tr, _ = encode(m28, X28)
    st28 = usage_stats(W28_tr)
    print("28k usage:", st28)
    ph_raw = soft_p_help(W28_tr, y28)
    Wb_tr, _ = encode(m28, Xb_tr)
    ph_bench = soft_p_help(Wb_tr, yb_tr)
    r1 = eval_on_bench("28k model + raw p_help", m28, ph_raw, Xb_te, yb_te, cold, results)
    r2 = eval_on_bench("28k model + bench p_help", m28, ph_bench, Xb_te, yb_te, cold, results)
    r1.update(st28); r2.update(st28)

    print("\n=== train SIMPL @ bench-train (same reduced template) ===")
    m6, meta6 = train_gasae(Xb_tr, n_proto=N_PROTO, topk=TOPK, epochs=EPOCHS,
                            batch_size=256, lr=2e-3, seed=SEED, device=device)
    torch.save(m6.state_dict(), OUT / "gasae_6k_reduced.pt")
    W6_tr, _ = encode(m6, Xb_tr)
    st6 = usage_stats(W6_tr)
    print("6k usage:", st6)
    ph6 = soft_p_help(W6_tr, yb_tr)
    r3 = eval_on_bench("6k-reduced model + bench p_help", m6, ph6, Xb_te, yb_te, cold, results)
    r3.update(st6)

    meta28.update({"model_kind": "gasae", "n_proto": N_PROTO, "topk": TOPK,
                   "train_source": "28k_raw_leakfiltered", "n_train": len(e28f)})
    json.dump({k: v for k, v in meta28.items()},
              open(OUT / "meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)

    out = {
        "protocol": "unified reduced template (App/Window/RecentActivity); "
                    "28k de-overlapped by bench-user test-period cutoff",
        "n_28k_filtered": len(e28f), "n_bench_train": len(tr_sids), "n_bench_test": len(te_sids),
        "n_cold": int(cold.sum()),
        "results": results,
        "elapsed_sec": time.time() - t0,
    }
    json.dump(out, open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    print(f"\n写入 {OUT / 'results.json'} 耗时 {time.time()-t0:.0f}s")
    print("GA28K_DONE")


if __name__ == "__main__":
    main()
