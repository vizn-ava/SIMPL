#!/usr/bin/env python3
"""GMM soft-clustering baseline (K=64, diagonal covariance) and a Platt-calibrated k-means/GMM comparison."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
LAPLACE_M, SEED, K = 5.0, 0, 64


def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = int(labels.sum()), len(labels) - int(labels.sum())
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def platt(s_tr, y_tr, s_te):
    """1-d logistic (Platt) calibration of scores."""
    x = np.asarray(s_tr, float)
    mu, sd = x.mean(), max(x.std(), 1e-8)
    xs = (x - mu) / sd
    w, b = 0.0, 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-np.clip(w * xs + b, -30, 30)))
        err = p - y_tr
        w -= 0.1 * float(xs @ err) / len(y_tr)
        b -= 0.1 * float(err.mean())
    xt = (np.asarray(s_te, float) - mu) / sd
    return 1 / (1 + np.exp(-np.clip(w * xt + b, -30, 30)))


def soft_p_help(W, y, m=LAPLACE_M):
    supp = W.sum(0) + 1e-8
    pos = (W * y[:, None]).sum(0)
    pbar = float(y.mean())
    return (pos + m * pbar) / (supp + m)


def expl_var(X, Xh):
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Rh = Xh / np.maximum(np.linalg.norm(Xh, axis=1, keepdims=True), 1e-8)
    cos = (Xn * Rh).sum(1)
    mean_dir = Xn.mean(0)
    mean_dir /= max(np.linalg.norm(mean_dir), 1e-8)
    base = 1.0 - (Xn * mean_dir).sum(1)
    return float(1.0 - (1.0 - cos).mean() / max(base.mean(), 1e-8))


def main():
    t0 = time.time()
    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr_sids, te_sids = [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr_sids += [x["sid"] for x in ss[:cut]]
        te_sids += [x["sid"] for x in ss[cut:]]

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        y = np.array([sid2[s]["label"] for s in sids], float)
        return X, y

    X_tr, y_tr = pack(tr_sids)
    X_te, y_te = pack(te_sids)
    print(f"train={len(X_tr)} test={len(X_te)} base={y_tr.mean():.3f}")

    out = {}

    # ---------- GMM (diag, K=64) ----------
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(n_components=K, covariance_type="diag",
                         random_state=SEED, max_iter=200, reg_covar=1e-5)
    gm.fit(X_tr)
    W_tr = gm.predict_proba(X_tr)
    W_te = gm.predict_proba(X_te)
    usage = W_tr.mean(0)
    n_alive = int((usage > 1e-3).sum())
    p_help = soft_p_help(W_tr, y_tr)
    mix_te = W_te @ p_help
    mix_tr = W_tr @ p_help
    Xh_te = W_te @ gm.means_
    row = {
        "auc": auc(mix_te, y_te),
        "acc@0.5": float(((mix_te >= 0.5) == y_te).mean()) * 100,
        "acc_platt": float(((platt(mix_tr, y_tr, mix_te) >= 0.5) == y_te).mean()) * 100,
        "n_alive": n_alive,
        "usage_entropy": float(-(usage / usage.sum() * np.log(usage / usage.sum() + 1e-12)).sum()),
        "expl": expl_var(X_te, Xh_te),
        "mean_top1_resp": float(W_tr.max(1).mean()),
    }
    out["gmm_diag_k64"] = row
    print(f"GMM: AUC={row['auc']:.3f} Acc@0.5={row['acc@0.5']:.1f} "
          f"AccPlatt={row['acc_platt']:.1f} alive={n_alive} expl={row['expl']:.3f} "
          f"top1resp={row['mean_top1_resp']:.2f}")

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_tr), size=K, replace=False)
    C = X_tr[idx].copy()
    for _ in range(30):
        lab = (X_tr @ C.T).argmax(1)
        for j in range(K):
            m = lab == j
            if m.any():
                v = X_tr[m].mean(0)
                C[j] = v / max(np.linalg.norm(v), 1e-8)
            else:
                C[j] = X_tr[rng.integers(0, len(X_tr))]

    def soft(X, tau=0.2):
        z = (X @ C.T) / tau
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    Wk_tr, Wk_te = soft(X_tr), soft(X_te)
    ph_k = soft_p_help(Wk_tr, y_tr)
    mk_tr, mk_te = Wk_tr @ ph_k, Wk_te @ ph_k
    out["kmeans_soft_platt"] = {
        "auc": auc(mk_te, y_te),
        "acc@0.5": float(((mk_te >= 0.5) == y_te).mean()) * 100,
        "acc_platt": float(((platt(mk_tr, y_tr, mk_te) >= 0.5) == y_te).mean()) * 100,
    }
    r = out["kmeans_soft_platt"]
    print(f"k-means: AUC={r['auc']:.3f} Acc@0.5={r['acc@0.5']:.1f} AccPlatt={r['acc_platt']:.1f}")

    json.dump(out, open(OUTPUT_ROOT / "proagent" / "gmm_baseline.json", "w",
                        encoding="utf-8"), indent=1)
    print(f"saved gmm_baseline.json  耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
