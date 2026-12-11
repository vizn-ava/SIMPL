#!/usr/bin/env python3
"""Offline evaluation of SIMPL on the official-context embeddings (p_mix and burst calibration)."""
from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402
import torch
import torch.nn.functional as F

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
OUT_DIR = OUTPUT_ROOT / "proagent" / "ga_sae_official"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PROTO, TOPK, EPOCHS = 64, 6, 300
BURST_ALPHA, LAPLACE_M = 1.5, 5.0


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def recent_ai(s, w=5) -> bool:
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def burst_feats(s):
    f1 = float(np.log1p(len(s["history"])))
    cur = parse_ts(s["timestamp"])
    total = 0.0
    for e in s["history"]:
        try:
            t = parse_ts(e.get("start_time", ""))
            dt = max((cur - t).total_seconds(), 1.0)
            total += dt ** (-BURST_ALPHA)
        except Exception:
            pass
    return f1, float(np.log1p(total))


def auc(scores, labels) -> float:
    scores = np.asarray(scores, float)
    labels = np.asarray(labels)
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
    return {"acc": acc, "p": p, "r": r, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def fit_logistic(X, y, steps=3000, lr=0.1):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        err = p - y
        w -= lr * (X.T @ err) / n
        b -= lr * float(err.mean())
    return w, b


def predict_proba(X, w, b):
    return 1 / (1 + np.exp(-np.clip(np.asarray(X, float) @ w + b, -30, 30)))


def standardize_fit(X):
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-8)
    return (X - mu) / sd, mu, sd


def standardize_apply(X, mu, sd):
    return (X - mu) / sd


@torch.no_grad()
def encode_codes(model: GASAE, X: np.ndarray) -> np.ndarray:
    model.eval()
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        outs.append(model.encode(X_t[i:i + 512], sparsify=True).numpy())
    return np.concatenate(outs, 0)


def soft_p_help(W, y, m=LAPLACE_M):
    supp = W.sum(0) + 1e-8
    pos = (W * y[:, None]).sum(0)
    pbar = float(y.mean())
    return (pos + m * pbar) / (supp + m)


def report(name, scores, y, cold):
    pred = (scores >= 0.5).astype(int)
    m = metrics(y, pred)
    a = auc(scores, y)
    print(f"  [{name}] full AUC={a:.3f} Acc={m['acc']:.1%} "
          f"P={m['p']:.1%} R={m['r']:.1%} F1={m['f1']:.1%}")
    row = {"name": name, "auc": a, **{f"full_{k}": v for k, v in m.items()}}
    if cold.any():
        sc, yc = scores[cold], y[cold]
        mc = metrics(yc, (sc >= 0.5).astype(int))
        print(f"         cold AUC={auc(sc, yc):.3f} Acc={mc['acc']:.1%} "
              f"P={mc['p']:.1%} R={mc['r']:.1%} F1={mc['f1']:.1%} "
              f"n={cold.sum()} pos={yc.mean():.1%}")
        row["cold_auc"] = float(auc(sc, yc))
        row["cold_acc"] = float(mc["acc"])
    return row


def main():
    t0 = time.time()
    if not EMB.exists():
        raise FileNotFoundError(f"缺少 {EMB}，请先跑 ga_sae_embed_official.py")

    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}

    # 70/30
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train_sids, test_sids = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        train_sids.extend(x["sid"] for x in ss[:k])
        test_sids.extend(x["sid"] for x in ss[k:])

    missing = [sid for sid in train_sids + test_sids if sid not in emb.index]
    if missing:
        raise RuntimeError(f"embedding 缺 {len(missing)} 条，例: {missing[:5]}")

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2s[sid]["label"] for sid in sids], float)
        burst = np.array([burst_feats(sid2s[sid]) for sid in sids], float)
        cold = np.array([not recent_ai(sid2s[sid]) for sid in sids])
        return X, y, burst, cold

    X_tr, y_tr, burst_tr, _ = pack(train_sids)
    X_te, y_te, burst_te, cold = pack(test_sids)
    print(f"官方 embedding: {EMB.name}  model={emb['embed_model'].iloc[0] if 'embed_model' in emb.columns else '?'}")
    print(f"train={len(train_sids)} pos={y_tr.mean():.1%} | test={len(test_sids)} "
          f"pos={y_te.mean():.1%} cold={cold.sum()}")

    results = []
    # baselines
    r0 = np.array([float(recent_ai(sid2s[sid])) for sid in test_sids])
    results.append(report("R0 recent_ai", r0, y_te, cold))
    Xs, mu, sd = standardize_fit(burst_tr)
    w, b = fit_logistic(Xs, y_tr)
    results.append(report("burst f1+f2", predict_proba(standardize_apply(burst_te, mu, sd), w, b), y_te, cold))

    print("\n训练 SIMPL @ 官方6000上下文 ...")
    model, meta = train_gasae(
        X_tr, n_proto=N_PROTO, topk=TOPK, epochs=EPOCHS,
        batch_size=256, lr=2e-3, seed=0,
    )
    print("final:", meta["final"])
    torch.save(model.state_dict(), OUT_DIR / "gasae_official.pt")
    json.dump(meta, open(OUT_DIR / "meta.json", "w"), ensure_ascii=False, indent=2)

    W_tr = encode_codes(model, X_tr)
    W_te = encode_codes(model, X_te)
    p_help = soft_p_help(W_tr, y_tr)
    mix_tr = W_tr @ p_help
    mix_te = W_te @ p_help
    results.append(report("M2-official p_mix", mix_te, y_te, cold))

    eps = 1e-6
    logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    Xtr = np.stack([logit(mix_tr), burst_tr[:, 0], burst_tr[:, 1]], 1)
    Xte = np.stack([logit(mix_te), burst_te[:, 0], burst_te[:, 1]], 1)
    Xs, mu, sd = standardize_fit(Xtr)
    w, b = fit_logistic(Xs, y_tr)
    cal = predict_proba(standardize_apply(Xte, mu, sd), w, b)
    results.append(report("M2-official p_mix+burst", cal, y_te, cold))

    usage = W_tr.mean(0)
    n_alive = int((usage > 1e-3).sum())
    print(f"\n原型使用: alive(>1e-3)={n_alive}/{N_PROTO}  "
          f"eff_mean={float(np.exp(-(W_tr * np.log(W_tr + 1e-8)).sum(1)).mean()):.2f}")

    print("\n" + "=" * 64)
    print(f"{'方法':<28} {'AUC':>7} {'Acc':>8} {'coldAUC':>8} {'coldAcc':>8}")
    for r in results:
        print(f"{r['name']:<28} {r['auc']:7.3f} {r['full_acc']:8.1%} "
              f"{r.get('cold_auc', float('nan')):8.3f} {r.get('cold_acc', float('nan')):8.1%}")

    out = {
        "emb_file": str(EMB),
        "n_train": len(train_sids), "n_test": len(test_sids),
        "n_cold": int(cold.sum()),
        "meta": meta, "results": results,
        "elapsed_sec": time.time() - t0,
    }
    json.dump(out, open(OUT_DIR / "official_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n写入 {OUT_DIR / 'official_results.json'}  耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    # fix import: encode_gasae_codes may not exist at module level
    main()
