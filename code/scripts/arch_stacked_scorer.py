#!/usr/bin/env python3
"""Offline stacked scorer: logistic regression on logit(p_mix), the kNN prior, history length, and burst; all features come from the training fold."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from sae_baseline_zoo import auc, soft_p_help  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
OUT = PA / "arch_stacked"
OUT.mkdir(parents=True, exist_ok=True)


def burst_feats(s):
    f1 = float(np.log1p(len(s["history"])))
    try:
        cur = datetime.fromisoformat(s["timestamp"])
    except Exception:
        return f1, 0.0
    tot = 0.0
    for e in s["history"]:
        try:
            t = datetime.fromisoformat(e.get("start_time", ""))
            tot += max((cur - t).total_seconds(), 1.0) ** (-1.5)
        except Exception:
            pass
    return f1, float(np.log1p(tot))


def fit_logistic(X, y, iters=3000, lr=0.1):
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-8)
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xs @ w + b, -30, 30)))
        err = p - y
        w -= lr * (Xs.T @ err) / len(y)
        b -= lr * float(err.mean())
    return w, b, mu, sd


def main():
    t0 = time.time()
    emb = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr, te = [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr += [x["sid"] for x in ss[:cut] if x["sid"] in emb.index]
        te += [x["sid"] for x in ss[cut:] if x["sid"] in emb.index]

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
        y = np.array([sid2s[s]["label"] for s in sids], float)
        return X, y

    X_tr, y_tr = pack(tr)
    X_te, y_te = pack(te)

    g = GASAE(1024, 64, topk=6)
    g.load_state_dict(torch.load(PA / "ga_sae_official" / "gasae_official.pt",
                                 map_location="cpu", weights_only=True))
    g.eval()

    @torch.no_grad()
    def enc(X):
        Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
        return np.concatenate([g.encode(Xt[i:i + 512], sparsify=True).numpy()
                               for i in range(0, len(Xt), 512)], 0)

    W_tr, W_te = enc(X_tr), enc(X_te)
    p_help = soft_p_help(W_tr, y_tr)
    mix_tr, mix_te = W_tr @ p_help, W_te @ p_help

    Xn_tr = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    Xn_te = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)

    def knn_scores(Xn, self_exclude):
        out = np.empty(len(Xn))
        for b in range(0, len(Xn), 512):
            sims = Xn[b:b + 512] @ Xn_tr.T
            if self_exclude:
                for i in range(sims.shape[0]):
                    sims[i, b + i] = -2.0
            idx = np.argpartition(-sims, 50, axis=1)[:, :50]
            out[b:b + 512] = y_tr[idx].mean(1)
        return out

    knn_tr = knn_scores(Xn_tr, self_exclude=True)
    knn_te = knn_scores(Xn_te, self_exclude=False)

    bf_tr = np.array([burst_feats(sid2s[s]) for s in tr])
    bf_te = np.array([burst_feats(sid2s[s]) for s in te])

    eps = 1e-6
    def lg(x):
        return np.log(np.clip(x, eps, 1 - eps) / (1 - np.clip(x, eps, 1 - eps)))

    feats = {
        "p_mix + burst (主线)": (
            np.stack([lg(mix_tr), bf_tr[:, 0], bf_tr[:, 1]], 1),
            np.stack([lg(mix_te), bf_te[:, 0], bf_te[:, 1]], 1)),
        "p_mix + kNN + burst (stacked)": (
            np.stack([lg(mix_tr), lg(knn_tr), bf_tr[:, 0], bf_tr[:, 1]], 1),
            np.stack([lg(mix_te), lg(knn_te), bf_te[:, 0], bf_te[:, 1]], 1)),
    }
    results = {}
    for name, (F_tr, F_te) in feats.items():
        w, b, mu, sd = fit_logistic(F_tr, y_tr)
        p = 1 / (1 + np.exp(-(((F_te - mu) / sd) @ w + b)))
        a = float(auc(p, y_te))
        acc = float(((p >= 0.5) == y_te).mean())
        results[name] = {"auc": a, "acc": acc,
                         "weights": [float(x) for x in w]}
        print(f"[{name}] AUC={a:.3f} Acc@0.5={acc:.1%}  w={np.round(w,2)}",
              flush=True)
    print("对照: kNN 单独 0.909/82.4;GA p_mix 单独 0.853/76.2", flush=True)

    json.dump({"results": results, "elapsed": time.time() - t0},
              open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"saved -> {OUT/'results.json'}", flush=True)


if __name__ == "__main__":
    main()
