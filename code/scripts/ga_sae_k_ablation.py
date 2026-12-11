#!/usr/bin/env python3
"""Offline K ablation for SIMPL: K in {16, 32, 64, 128}, top-k fixed at 6."""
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
from src.models.ga_sae import train_gasae  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
OUT = OUTPUT_ROOT / "proagent" / "ga_sae_k_ablation"
OUT.mkdir(parents=True, exist_ok=True)

GRID = [
    {"n_proto": 16, "topk": 6},
    {"n_proto": 32, "topk": 6},
    {"n_proto": 64, "topk": 6},
    {"n_proto": 128, "topk": 6},
]
EPOCHS = 300
LAPLACE_M = 5.0
BURST_ALPHA = 1.5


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
    acc = (tp + tn) / n if n else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"acc": acc, "p": p, "r": r, "f1": f1}


def soft_p_help(W, y, m=LAPLACE_M):
    supp = W.sum(0) + 1e-8
    pos = (W * y[:, None]).sum(0)
    pbar = float(y.mean())
    return (pos + m * pbar) / (supp + m), supp


@torch.no_grad()
def encode_codes(model, X):
    model.eval()
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        outs.append(model.encode(X_t[i:i + 512], sparsify=True).numpy())
    return np.concatenate(outs, 0)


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


def run_one(K, topk, X_tr, y_tr, burst_tr, X_te, y_te, burst_te, cold):
    ckpt_dir = OUT / f"k{K}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n===== K={K} topk={topk} =====", flush=True)
    t0 = time.time()
    model, meta = train_gasae(
        X_tr, n_proto=K, topk=topk, epochs=EPOCHS,
        batch_size=256, lr=2e-3, seed=0,
    )
    torch.save(model.state_dict(), ckpt_dir / "gasae.pt")
    json.dump(meta, open(ckpt_dir / "meta.json", "w"), ensure_ascii=False, indent=2)

    W_tr = encode_codes(model, X_tr)
    W_te = encode_codes(model, X_te)
    p_help, supp = soft_p_help(W_tr, y_tr)
    mix_tr = W_tr @ p_help
    mix_te = W_te @ p_help

    m_mix = metrics(y_te, (mix_te >= 0.5).astype(int))
    a_mix = auc(mix_te, y_te)

    eps = 1e-6
    logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    Xtr = np.stack([logit(mix_tr), burst_tr[:, 0], burst_tr[:, 1]], 1)
    Xte = np.stack([logit(mix_te), burst_te[:, 0], burst_te[:, 1]], 1)
    Xs, mu, sd = standardize_fit(Xtr)
    w, b = fit_logistic(Xs, y_tr)
    cal = predict_proba(standardize_apply(Xte, mu, sd), w, b)
    m_cal = metrics(y_te, (cal >= 0.5).astype(int))
    a_cal = auc(cal, y_te)

    usage = W_tr.mean(0)
    n_alive = int((usage > 1e-3).sum())
    n_alive_supp = int((supp > 10).sum())
    lift = p_help / max(float(y_tr.mean()), 1e-6)
    n_hi = int((lift >= 1.5).sum())
    n_lo = int((lift <= 0.67).sum())

    cold_row = {}
    if cold.any():
        mc = metrics(y_te[cold], (mix_te[cold] >= 0.5).astype(int))
        cold_row = {
            "cold_auc": float(auc(mix_te[cold], y_te[cold])),
            "cold_acc": float(mc["acc"]),
            "cold_f1": float(mc["f1"]),
            "n_cold": int(cold.sum()),
        }

    row = {
        "n_proto": K,
        "topk": topk,
        "p_mix_auc": float(a_mix),
        "p_mix_acc": float(m_mix["acc"]),
        "p_mix_f1": float(m_mix["f1"]),
        "p_mix_p": float(m_mix["p"]),
        "p_mix_r": float(m_mix["r"]),
        "cal_auc": float(a_cal),
        "cal_acc": float(m_cal["acc"]),
        "cal_f1": float(m_cal["f1"]),
        "n_alive_usage": n_alive,
        "n_alive_supp10": n_alive_supp,
        "supp_min": float(supp.min()),
        "supp_med": float(np.median(supp)),
        "n_lift_hi": n_hi,
        "n_lift_lo": n_lo,
        "eff_proto": float(meta["final"].get("eff_proto", float("nan"))),
        "explained_var": float(meta["final"].get("explained_var", float("nan"))),
        "recon": float(meta["final"].get("recon", float("nan"))),
        "elapsed_sec": time.time() - t0,
        **cold_row,
    }
    print(
        f"  p_mix AUC={a_mix:.3f} Acc={m_mix['acc']:.1%} | "
        f"cal AUC={a_cal:.3f} Acc={m_cal['acc']:.1%} | "
        f"alive={n_alive}/{K} hi/lo lift={n_hi}/{n_lo} "
        f"eff={row['eff_proto']:.2f} expl={row['explained_var']:.3f}",
        flush=True,
    )
    json.dump(row, open(ckpt_dir / "offline_metrics.json", "w"), indent=2)
    return row


def write_summary(rows):
    lines = [
        "# SIMPL K 消融（离线）",
        "",
        f"> 固定 topk=6，epochs={EPOCHS}，切分 time7030。",
        "",
        "| K | p_mix AUC | Acc | F1 | cold AUC | cold Acc | cal AUC | alive | hi/lo lift | eff_proto | expl_var |",
        "|---|-----------|-----|-----|----------|----------|---------|-------|------------|-----------|----------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['n_proto']} | {r['p_mix_auc']:.3f} | {r['p_mix_acc']:.1%} | "
            f"{r['p_mix_f1']:.1%} | {r.get('cold_auc', float('nan')):.3f} | "
            f"{r.get('cold_acc', float('nan')):.1%} | {r['cal_auc']:.3f} | "
            f"{r['n_alive_usage']}/{r['n_proto']} | {r['n_lift_hi']}/{r['n_lift_lo']} | "
            f"{r['eff_proto']:.2f} | {r['explained_var']:.3f} |"
        )
    # pick best by p_mix_auc
    best = max(rows, key=lambda x: x["p_mix_auc"])
    base = next(r for r in rows if r["n_proto"] == 64)
    lines += [
        "",
        f"- 最高 p_mix AUC：K={best['n_proto']}（{best['p_mix_auc']:.3f}）",
        f"- 相对 K=64：ΔAUC={best['p_mix_auc'] - base['p_mix_auc']:+.3f}（若 best≠64）",
        "",
        "## 读法",
        "- 若 K=16→128 AUC 变化 <0.02：正文可称对 K 不敏感，主表保留 64。",
        "- 若某档明显更优：再对该档挖模式卡 + 跑 Arch When（LLM）。",
        "- eff_proto 持续偏低说明单样本有效复杂度有限，增大 K 未必转化为注入收益。",
        "",
    ]
    text = "\n".join(lines)
    (OUT / "ablation_summary.md").write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)


def main():
    t0 = time.time()
    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train_sids, test_sids = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        train_sids.extend(x["sid"] for x in ss[:k] if x["sid"] in emb.index)
        test_sids.extend(x["sid"] for x in ss[k:] if x["sid"] in emb.index)

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2s[sid]["label"] for sid in sids], float)
        burst = np.array([burst_feats(sid2s[sid]) for sid in sids], float)
        cold = np.array([not recent_ai(sid2s[sid]) for sid in sids])
        return X, y, burst, cold

    X_tr, y_tr, burst_tr, _ = pack(train_sids)
    X_te, y_te, burst_te, cold = pack(test_sids)
    print(f"train={len(train_sids)} test={len(test_sids)} cold={int(cold.sum())}")

    rows = []
    for cfg in GRID:
        rows.append(run_one(
            cfg["n_proto"], cfg["topk"],
            X_tr, y_tr, burst_tr, X_te, y_te, burst_te, cold,
        ))

    payload = {
        "grid": GRID,
        "epochs": EPOCHS,
        "n_train": len(train_sids),
        "n_test": len(test_sids),
        "results": rows,
        "elapsed_sec": time.time() - t0,
    }
    json.dump(payload, open(OUT / "ablation_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    write_summary(rows)
    print(f"\n写入 {OUT} 总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
