#!/usr/bin/env python3
"""Variant study of SIMPL; model selection on a temporal 80/20 validation split inside the training fold."""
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from sae_baseline_zoo import auc, soft_p_help  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
OUT = PA / "ga_sae_v2"
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 300


# ---------------- data ----------------

def load_split():
    emb = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    fit, val, te = [], [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr_u = [x["sid"] for x in ss[:cut] if x["sid"] in emb.index]
        te += [x["sid"] for x in ss[cut:] if x["sid"] in emb.index]
        c2 = int(len(tr_u) * 0.8)
        fit += tr_u[:c2]
        val += tr_u[c2:]

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
        y = np.array([sid2s[s]["label"] for s in sids], float)
        return X, y

    return pack(fit), pack(val), pack(te), (fit, val, te), sid2s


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


def fit_logistic(X, y, iters=3000, lr=0.1, l2=1e-4):
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-8)
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xs @ w + b, -30, 30)))
        err = p - y
        w -= lr * ((Xs.T @ err) / len(y) + l2 * w)
        b -= lr * float(err.mean())

    def predict(Xn):
        return 1 / (1 + np.exp(-np.clip(((Xn - mu) / sd) @ w + b, -30, 30)))
    return predict


def train_gasae_c(X, n_proto, topk, lam_cal, y, epochs=EPOCHS, seed=0,
                  divers_w=0.05, anchor_init=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8).to(DEV)
    yt = torch.tensor(y, dtype=torch.float32).to(DEV)
    m = GASAE(Xt.shape[1], n_proto, topk=topk).to(DEV)
    if anchor_init:
        m.init_from_samples(Xt)
    q = nn.Parameter(torch.zeros(n_proto, device=DEV))
    a = nn.Parameter(torch.ones(1, device=DEV))
    b = nn.Parameter(torch.zeros(1, device=DEV))
    opt = torch.optim.Adam(list(m.parameters()) + [q, a, b], lr=2e-3)
    n = len(Xt)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            xb, yb = Xt[idx], yt[idx]
            w = m.encode(xb, sparsify=False)
            recon = m.decode(w)
            l_rec = (1.0 - (recon * xb).sum(-1)).mean()
            wbar = w.mean(0)
            l_div = (wbar * (wbar + 1e-8).log()).sum()
            H = -(w * (w + 1e-12).log()).sum(-1).mean()
            l_cal = torch.zeros((), device=DEV)
            if lam_cal > 0:
                z = a * (w @ q) + b
                l_cal = F.binary_cross_entropy_with_logits(z, yb)
            loss = l_rec + 0.001 * H + divers_w * l_div + lam_cal * l_cal
            opt.zero_grad()
            loss.backward()
            m.adam_step_oblique(opt)
        if ep in (1, EPOCHS // 2, EPOCHS):
            print(f"    ep{ep} rec={l_rec.item():.4f} cal={float(l_cal):.4f}",
                  flush=True)
    return m.cpu(), q.detach().cpu().numpy(), float(a), float(b)


@torch.no_grad()
def encode(m, X, bs=512):
    m.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([m.encode(Xt[i:i + bs], sparsify=True).numpy()
                           for i in range(0, len(Xt), bs)], 0)


def recon_expl(m, X):
    W = encode(m, X)
    with torch.no_grad():
        R = torch.tensor(W, dtype=torch.float32) @ m.D.T.cpu()
    Xn = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8).numpy()
    Rn = F.normalize(R, dim=1, eps=1e-8).numpy()
    cos = (Xn * Rn).sum(1)
    md = Xn.mean(0)
    md /= max(np.linalg.norm(md), 1e-8)
    base = 1.0 - (Xn * md).sum(1)
    return float(1.0 - (1.0 - cos).mean() / max(base.mean(), 1e-8))


def main():
    t0 = time.time()
    (X_fit, y_fit), (X_val, y_val), (X_te, y_te), (fit, val, te), sid2s = load_split()
    print(f"fit={len(X_fit)} val={len(X_val)} test={len(X_te)} dev={DEV}",
          flush=True)

    g64 = GASAE(1024, 64, topk=6)
    g64.load_state_dict(torch.load(PA / "ga_sae_official" / "gasae_official.pt",
                                   map_location="cpu", weights_only=True))
    g64.eval()

    bf = {"fit": np.array([burst_feats(sid2s[s]) for s in fit]),
          "val": np.array([burst_feats(sid2s[s]) for s in val]),
          "te": np.array([burst_feats(sid2s[s]) for s in te])}
    eps = 1e-6

    def lg(x):
        return np.log(np.clip(x, eps, 1 - eps) / (1 - np.clip(x, eps, 1 - eps)))

    report = {}

    def score_row(tag, s_val, s_te, extra=None):
        row = {"val_auc": float(auc(s_val, y_val)),
               "val_acc": float(((s_val >= .5) == y_val).mean())}
        if s_te is not None:
            row["test_auc"] = float(auc(s_te, y_te))
            row["test_acc"] = float(((s_te >= .5) == y_te).mean())
        if extra:
            row.update(extra)
        report[tag] = row
        msg = f"[{tag:<28}] val {row['val_auc']:.3f}/{row['val_acc']*100:.1f}"
        if s_te is not None:
            msg += f"  TEST {row['test_auc']:.3f}/{row['test_acc']*100:.1f}"
        print(msg, flush=True)
        return row

    probe = fit_logistic(X_fit, y_fit)
    score_row("P0 probe(embedding)", probe(X_val), probe(X_te))

    variants = {}
    for K, tk in ((512, 16), (512, 8), (256, 8)):
        m, _, _, _ = train_gasae_c(X_fit, K, tk, lam_cal=0.0, y=y_fit)
        Wf = encode(m, X_fit)
        p = soft_p_help(Wf, y_fit)
        sv = encode(m, X_val) @ p
        r = score_row(f"V1 anchored K={K} tk={tk}", sv, None)
        variants[(K, tk)] = (m, p, r["val_auc"])
    bestK, besttk = max(variants, key=lambda k: variants[k][2])
    m1, p1, _ = variants[(bestK, besttk)]
    s_te = encode(m1, X_te) @ p1
    score_row(f"V1* best K={bestK} tk={besttk}", encode(m1, X_val) @ p1, s_te)

    W64 = {"fit": encode(g64, X_fit), "val": encode(g64, X_val),
           "te": encode(g64, X_te)}
    p64 = soft_p_help(W64["fit"], y_fit)

    def stack_feats(m, p, part, X):
        Wf = encode(m, X)
        return np.stack([lg(Wf @ p), lg(W64[part] @ p64),
                         bf[part][:, 0], bf[part][:, 1]], 1)

    st = fit_logistic(stack_feats(m1, p1, "fit", X_fit), y_fit)
    score_row("V2 = V1* + stack(card,burst)",
              st(stack_feats(m1, p1, "val", X_val)),
              st(stack_feats(m1, p1, "te", X_te)))

    v3 = {}
    for lam in (0.3, 1.0, 3.0):
        m, q, a, b = train_gasae_c(X_fit, 64, 6, lam_cal=lam, y=y_fit)
        s_val = 1 / (1 + np.exp(-(a * (encode(m, X_val) @ q) + b)))
        r = score_row(f"V3 cal-aware K=64 lam={lam}", s_val, None)
        v3[lam] = (m, q, a, b, r["val_auc"])
    lam3 = max(v3, key=lambda k: v3[k][4])
    m3, q3, a3, b3, _ = v3[lam3]
    s_te = 1 / (1 + np.exp(-(a3 * (encode(m3, X_te) @ q3) + b3)))
    row3 = score_row(f"V3* lam={lam3}", 1 / (1 + np.exp(-(a3 * (encode(m3, X_val) @ q3) + b3))), s_te)

    Wf3 = encode(m3, X_fit)
    alive3 = int((Wf3.mean(0) > 1e-3).sum())
    Wt3 = encode(m3, X_te)
    top3_3 = float(np.sort(Wt3, 1)[:, -3:].sum(1).mean())
    expl3 = recon_expl(m3, X_te)
    row3.update({"alive": alive3, "top3": top3_3, "expl": expl3})
    print(f"    V3* gates: alive={alive3}/64 top3={top3_3:.2f} expl={expl3:.3f}",
          flush=True)

    v4 = {}
    for lam in (0.3, 1.0):
        m, q, a, b = train_gasae_c(X_fit, 512, 16, lam_cal=lam, y=y_fit)
        s_cal_val = 1 / (1 + np.exp(-(a * (encode(m, X_val) @ q) + b)))
        r = score_row(f"V4 cal-aware K=512 lam={lam}", s_cal_val, None)
        v4[lam] = (m, q, a, b, r["val_auc"])
    lam4 = max(v4, key=lambda k: v4[k][4])
    m4, q4, a4, b4, _ = v4[lam4]

    def v4_feats(part, X):
        W = encode(m4, X)
        s_cal = a4 * (W @ q4) + b4
        p_fine = soft_p_help(encode(m4, X_fit), y_fit)
        return np.stack([s_cal, lg(W @ p_fine), lg(W64[part] @ p64),
                         bf[part][:, 0], bf[part][:, 1]], 1)

    st4 = fit_logistic(v4_feats("fit", X_fit), y_fit)
    row4 = score_row(f"V4* lam={lam4} + stack",
                     st4(v4_feats("val", X_val)), st4(v4_feats("te", X_te)))

    with torch.no_grad():
        anchors = F.normalize(m4.D.T, dim=1)
        Pmap = g64.encode(anchors, sparsify=True).numpy()   # (512, 64)
    Wt4 = encode(m4, X_te)
    Wcard = Wt4 @ Pmap
    Wcard /= np.maximum(Wcard.sum(1, keepdims=True), 1e-8)
    Wfit4 = encode(m4, X_fit) @ Pmap
    alive4 = int((Wfit4.mean(0) > 1e-3).sum())
    top3_4 = float(np.sort(Wcard, 1)[:, -3:].sum(1).mean())
    expl4 = recon_expl(m4, X_te)
    row4.update({"card_alive": alive4, "card_top3": top3_4, "expl": expl4})
    print(f"    V4* card-level gates: alive={alive4}/64 top3={top3_4:.2f} "
          f"expl={expl4:.3f}", flush=True)

    json.dump({"report": report, "elapsed": time.time() - t0},
              open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nsaved -> {OUT/'results.json'}  ({(time.time()-t0)/60:.1f} min)",
          flush=True)


if __name__ == "__main__":
    main()
