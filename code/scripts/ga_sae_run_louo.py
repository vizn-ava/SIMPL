#!/usr/bin/env python3
"""Retrains SIMPL without the official test user for official-split evaluation."""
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

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
OUT_DIR = OUTPUT_ROOT / "proagent" / "ga_sae_louo"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_PROTO, TOPK, EPOCHS = 64, 6, 300
BURST_ALPHA, LAPLACE_M = 1.5, 5.0


def recent_ai(s, w=5):
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def burst_feats(s):
    f1 = float(np.log1p(len(s["history"])))
    try:
        cur = datetime.fromisoformat(s["timestamp"])
    except Exception:
        return f1, 0.0
    total = 0.0
    for e in s["history"]:
        try:
            t = datetime.fromisoformat(e.get("start_time", ""))
            dt = max((cur - t).total_seconds(), 1.0)
            total += dt ** (-BURST_ALPHA)
        except Exception:
            pass
    return f1, float(np.log1p(total))


def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = int(labels.sum()), len(labels) - int(labels.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    acc = (tp + tn) / n if n else 0
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    return {"acc": acc, "p": p, "r": r, "f1": f1}


def soft_p_help(W, y, m=LAPLACE_M):
    supp = W.sum(0) + 1e-8
    pos = (W * y[:, None]).sum(0)
    pbar = float(y.mean())
    return (pos + m * pbar) / (supp + m)


@torch.no_grad()
def encode_codes(model, X):
    model.eval()
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        outs.append(model.encode(X_t[i:i + 512], sparsify=True).numpy())
    return np.concatenate(outs, 0)


def main():
    t0 = time.time()
    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    split = json.load(open(OUTPUT_ROOT / "proagent" / "split_b2.json", encoding="utf-8"))
    test_user = split["test_user"]["old"]

    train_sids = [s["sid"] for s in pool if s["user"] != test_user and s["sid"] in emb.index]
    test_sids = [s["sid"] for s in pool if s["user"] == test_user and s["sid"] in emb.index]
    print(f"LOUO exclude={test_user} train={len(train_sids)} test={len(test_sids)}")

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2s[sid]["label"] for sid in sids], float)
        burst = np.array([burst_feats(sid2s[sid]) for sid in sids], float)
        cold = np.array([not recent_ai(sid2s[sid]) for sid in sids])
        return X, y, burst, cold

    X_tr, y_tr, burst_tr, _ = pack(train_sids)
    X_te, y_te, burst_te, cold = pack(test_sids)

    model, meta = train_gasae(
        X_tr, n_proto=N_PROTO, topk=TOPK, epochs=EPOCHS,
        batch_size=256, lr=2e-3, seed=0,
    )
    print("final:", meta["final"])
    torch.save(model.state_dict(), OUT_DIR / "gasae.pt")
    json.dump(meta, open(OUT_DIR / "meta.json", "w"), ensure_ascii=False, indent=2)

    W_tr = encode_codes(model, X_tr)
    W_te = encode_codes(model, X_te)
    p_help = soft_p_help(W_tr, y_tr)
    mix_te = W_te @ p_help
    pred = (mix_te >= 0.5).astype(int)
    m = metrics(y_te, pred)
    a = auc(mix_te, y_te)
    print(f"p_mix AUC={a:.3f} Acc={m['acc']:.1%} F1={m['f1']:.1%}")
    if cold.any():
        mc = metrics(y_te[cold], (mix_te[cold] >= 0.5).astype(int))
        print(f"cold Acc={mc['acc']:.1%} n={int(cold.sum())}")

    out = {
        "test_user": test_user,
        "n_train": len(train_sids), "n_test": len(test_sids),
        "p_mix_auc": float(a), "p_mix": m,
        "meta": meta, "elapsed_sec": time.time() - t0,
    }
    json.dump(out, open(OUT_DIR / "louo_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"写入 {OUT_DIR} 耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
