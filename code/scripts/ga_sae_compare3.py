#!/usr/bin/env python3
"""Offline prior comparison (no LLM): event-level TopK SAE, SIMPL, and recency/burst baselines."""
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

from config import DATA_ROOT, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402
from src.models.gated_sae import TopKSAE  # noqa: E402

OUT_DIR = OUTPUT_ROOT / "proagent" / "ga_sae_compare"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PROTO = 64
TOPK = 6
GA_EPOCHS = 300
GA_BATCH = 256
GA_LR = 2e-3
M1_K = 64
M1_EPOCHS = 200
POOL_TAU = 1.0
BURST_ALPHA = 1.5
LAPLACE_M = 5.0


def load_name_map() -> dict[str, str]:
    p = DATA_ROOT / "volunteer_id_map.csv"
    m = {}
    for line in open(p, encoding="utf-8-sig").read().splitlines()[1:]:
        _, old, new = line.split(",")
        m[old.strip()] = new.strip()
    return m


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def auc(scores, labels) -> float:
    scores = np.asarray(scores, float)
    labels = np.asarray(labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(labels.sum())
    n0 = len(labels) - n1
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
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        z = X @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        err = p - y
        w -= lr * (X.T @ err) / n
        b -= lr * float(err.mean())
    return w, b


def predict_proba(X, w, b):
    z = np.asarray(X, float) @ w + b
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def standardize_fit(X):
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 1e-8)
    return (X - mu) / sd, mu, sd


def standardize_apply(X, mu, sd):
    return (X - mu) / sd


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
    f2 = float(np.log1p(total))
    return f1, f2


def split_70_30(pool):
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train, test = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        train.extend(ss[:k])
        test.extend(ss[k:])
    return train, test


def build_sample_vectors(samples, emb_index, name_map, tau=POOL_TAU):
    vecs = []
    ok_mask = []
    for s in samples:
        vol = name_map.get(s["user"])
        evs = list(s["history"]) + [s["current"]]
        parts, weights = [], []
        n = len(evs)
        for i, e in enumerate(evs):
            if vol is None:
                continue
            key = f"{vol}:{e['event_id']}"
            if key not in emb_index:
                continue
            age = n - 1 - i
            parts.append(emb_index[key])
            weights.append(np.exp(-age / max(tau, 1e-6)))
        if not parts:
            vecs.append(np.zeros(1024, np.float32))
            ok_mask.append(False)
            continue
        W = np.asarray(weights, np.float32)
        W = W / W.sum()
        v = (np.stack(parts) * W[:, None]).sum(0)
        nrm = np.linalg.norm(v) + 1e-8
        vecs.append((v / nrm).astype(np.float32))
        ok_mask.append(True)
    return np.stack(vecs), np.array(ok_mask)


def train_topk_sae_on_events(X, k=M1_K, topk=TOPK, epochs=M1_EPOCHS, batch=512, lr=1e-3, seed=0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    X = F.normalize(X, dim=1, eps=1e-8).to(device)
    model = TopKSAE(X.shape[1], k, topk=topk).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X.shape[0]
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        nb = 0
        for i in range(0, n, batch):
            xb = X[perm[i:i + batch]]
            opt.zero_grad()
            recon, code = model(xb)
            loss = F.mse_loss(recon, xb)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        if ep % 50 == 0 or ep == 1 or ep == epochs:
            with torch.no_grad():
                recon, _ = model(X[: min(2048, n)])
                mse = F.mse_loss(recon, X[: min(2048, n)]).item()
            print(f"  [TopK-SAE] ep {ep}/{epochs} loss={tot/max(nb,1):.4f} mse_sub={mse:.4f}", flush=True)
    return model.cpu()


@torch.no_grad()
def encode_topk_codes(model: TopKSAE, X: np.ndarray, act_topk: int | None = None) -> np.ndarray:
    device = "cpu"
    model = model.to(device).eval()
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        xb = X_t[i:i + 512]
        _, code, _ = model.sae.encode(xb)
        code = code.numpy()
        k = act_topk or model.topk
        idx = np.argsort(-code, axis=1)[:, :k]
        mask = np.zeros_like(code)
        np.put_along_axis(mask, idx, 1.0, axis=1)
        code = code * mask
        code = np.maximum(code, 0)
        code = code / np.maximum(code.sum(1, keepdims=True), 1e-8)
        outs.append(code)
    return np.concatenate(outs, 0)


@torch.no_grad()
def encode_gasae_codes(model: GASAE, X: np.ndarray) -> np.ndarray:
    model = model.eval()
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        w = model.encode(X_t[i:i + 512], sparsify=True)
        outs.append(w.numpy())
    return np.concatenate(outs, 0)


def soft_p_help(W_train, y_train, m=LAPLACE_M):
    supp = W_train.sum(0) + 1e-8
    pos = (W_train * y_train[:, None]).sum(0)
    pbar = float(y_train.mean())
    return (pos + m * pbar) / (supp + m)


def p_mix_from_codes(W, p_help):
    return W @ p_help


def eval_scores(name, scores_te, y_te, cold_mask):
    pred = (scores_te >= 0.5).astype(int)
    m = metrics(y_te, pred)
    a = auc(scores_te, y_te)
    print(f"  [{name}] full: AUC={a:.3f} Acc={m['acc']:.1%} "
          f"P={m['p']:.1%} R={m['r']:.1%} F1={m['f1']:.1%}")
    if cold_mask.any():
        sc = scores_te[cold_mask]
        yc = y_te[cold_mask]
        mc = metrics(yc, (sc >= 0.5).astype(int))
        print(f"         cold: AUC={auc(sc, yc):.3f} Acc={mc['acc']:.1%} "
              f"P={mc['p']:.1%} R={mc['r']:.1%} F1={mc['f1']:.1%} "
              f"n={cold_mask.sum()} pos={yc.mean():.1%}")
    return {
        "name": name,
        "auc": a, **{f"full_{k}": v for k, v in m.items()},
        "cold_auc": float(auc(scores_te[cold_mask], y_te[cold_mask])) if cold_mask.any() else None,
        "cold_acc": float(metrics(y_te[cold_mask], (scores_te[cold_mask] >= 0.5).astype(int))["acc"])
        if cold_mask.any() else None,
    }


def calibrate(p_mix_tr, burst_tr, y_tr, p_mix_te, burst_te):
    eps = 1e-6
    logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    Xtr = np.stack([logit(p_mix_tr), burst_tr[:, 0], burst_tr[:, 1]], 1)
    Xte = np.stack([logit(p_mix_te), burst_te[:, 0], burst_te[:, 1]], 1)
    Xs, mu, sd = standardize_fit(Xtr)
    w, b = fit_logistic(Xs, y_tr)
    return predict_proba(standardize_apply(Xte, mu, sd), w, b), predict_proba(Xs, w, b)


def main():
    t0 = time.time()
    print("=" * 72)
    print("三方对比：M1 一代事件TopK-SAE | M2 二代SIMPL@6000 | M3 二代SIMPL@28k事件")
    print("=" * 72)

    name_map = load_name_map()
    pool = load_pool()
    train_s, test_s = split_70_30(pool)
    y_tr = np.array([s["label"] for s in train_s], float)
    y_te = np.array([s["label"] for s in test_s], float)
    cold_mask = np.array([not recent_ai(s) for s in test_s])
    print(f"切分: train={len(train_s)} (pos={y_tr.mean():.1%}) "
          f"test={len(test_s)} (pos={y_te.mean():.1%}) cold={cold_mask.sum()}")

    emb_df = pd.read_parquet(
        OUTPUT_ROOT / "event_embeddings_v2.parquet",
        columns=["event_key", "participant", "embedding", "is_llm_event", "start_time"],
    )
    emb_index = {
        k: np.asarray(v, np.float32)
        for k, v in zip(emb_df["event_key"], emb_df["embedding"])
    }
    print(f"事件嵌入: {len(emb_index)} 条")

    print("构建样本上下文向量（近因加权池化）...")
    X_tr, ok_tr = build_sample_vectors(train_s, emb_index, name_map)
    X_te, ok_te = build_sample_vectors(test_s, emb_index, name_map)
    print(f"  训练覆盖 {ok_tr.mean():.1%}  测试覆盖 {ok_te.mean():.1%}")

    burst_tr = np.array([burst_feats(s) for s in train_s], float)
    burst_te = np.array([burst_feats(s) for s in test_s], float)

    print("构建事件级训练集（因果：每用户 ≤ 训练段最大时间）...")
    user_cut = {}
    for s in train_s:
        user_cut[s["user"]] = max(user_cut.get(s["user"], ""), s["timestamp"])
    train_event_mask = []
    keys = emb_df["event_key"].tolist()
    parts = emb_df["participant"].tolist()
    times = emb_df["start_time"].astype(str).tolist()
    vol2old = {v: k for k, v in name_map.items()}
    for key, part, t in zip(keys, parts, times):
        old = vol2old.get(part)
        if old is None or old not in user_cut:
            train_event_mask.append(False)
            continue
        cut = user_cut[old].replace("T", " ")
        tt = t.replace("T", " ")
        train_event_mask.append(tt <= cut)
    train_event_mask = np.array(train_event_mask)
    X_ev = np.stack([np.asarray(e, np.float32) for e in emb_df.loc[train_event_mask, "embedding"]])
    print(f"  事件级训练样本: {len(X_ev)} / {len(emb_df)}")

    results = []

    # -------- baseline: R0 / burst only --------
    print("\n" + "-" * 72)
    print("Baseline")
    print("-" * 72)
    r0 = np.array([float(recent_ai(s)) for s in test_s])
    results.append(eval_scores("R0 recent_ai", r0, y_te, cold_mask))
    # burst-only calibrate
    Xb_tr = burst_tr.copy()
    Xs, mu, sd = standardize_fit(Xb_tr)
    w, b = fit_logistic(Xs, y_tr)
    burst_only = predict_proba(standardize_apply(burst_te, mu, sd), w, b)
    results.append(eval_scores("burst f1+f2 only", burst_only, y_te, cold_mask))

    print("\n" + "-" * 72)
    print(f"M1 一代 TopK-SAE @ 事件级 (K={M1_K}, topk={TOPK})")
    print("-" * 72)
    m1 = train_topk_sae_on_events(X_ev, k=M1_K, topk=TOPK, epochs=M1_EPOCHS)
    W1_tr = encode_topk_codes(m1, X_tr)
    W1_te = encode_topk_codes(m1, X_te)
    p1 = soft_p_help(W1_tr, y_tr)
    mix1_tr = p_mix_from_codes(W1_tr, p1)
    mix1_te = p_mix_from_codes(W1_te, p1)
    results.append(eval_scores("M1 p_mix", mix1_te, y_te, cold_mask))
    cal1_te, _ = calibrate(mix1_tr, burst_tr, y_tr, mix1_te, burst_te)
    results.append(eval_scores("M1 p_mix+burst", cal1_te, y_te, cold_mask))
    torch.save(m1.state_dict(), OUT_DIR / "m1_topk_sae.pt")

    print("\n" + "-" * 72)
    print(f"M2 二代 GA-SAE @ 6000样本 (M={N_PROTO}, topk={TOPK})")
    print("-" * 72)
    m2, meta2 = train_gasae(
        X_tr, n_proto=N_PROTO, topk=TOPK, epochs=GA_EPOCHS,
        batch_size=GA_BATCH, lr=GA_LR, seed=0,
    )
    print(f"  final: {meta2['final']}")
    W2_tr = encode_gasae_codes(m2, X_tr)
    W2_te = encode_gasae_codes(m2, X_te)
    p2 = soft_p_help(W2_tr, y_tr)
    mix2_tr = p_mix_from_codes(W2_tr, p2)
    mix2_te = p_mix_from_codes(W2_te, p2)
    results.append(eval_scores("M2 p_mix", mix2_te, y_te, cold_mask))
    cal2_te, _ = calibrate(mix2_tr, burst_tr, y_tr, mix2_te, burst_te)
    results.append(eval_scores("M2 p_mix+burst", cal2_te, y_te, cold_mask))
    torch.save(m2.state_dict(), OUT_DIR / "m2_gasae_6000.pt")
    json.dump(meta2, open(OUT_DIR / "m2_meta.json", "w"), ensure_ascii=False, indent=2)

    print("\n" + "-" * 72)
    print(f"M3 二代 GA-SAE @ 全量事件级 (M={N_PROTO}, topk={TOPK}, n_ev={len(X_ev)})")
    print("-" * 72)
    m3, meta3 = train_gasae(
        X_ev, n_proto=N_PROTO, topk=TOPK, epochs=GA_EPOCHS,
        batch_size=GA_BATCH, lr=GA_LR, seed=0,
    )
    print(f"  final: {meta3['final']}")
    W3_tr = encode_gasae_codes(m3, X_tr)
    W3_te = encode_gasae_codes(m3, X_te)
    p3 = soft_p_help(W3_tr, y_tr)
    mix3_tr = p_mix_from_codes(W3_tr, p3)
    mix3_te = p_mix_from_codes(W3_te, p3)
    results.append(eval_scores("M3 p_mix", mix3_te, y_te, cold_mask))
    cal3_te, _ = calibrate(mix3_tr, burst_tr, y_tr, mix3_te, burst_te)
    results.append(eval_scores("M3 p_mix+burst", cal3_te, y_te, cold_mask))
    torch.save(m3.state_dict(), OUT_DIR / "m3_gasae_events.pt")
    json.dump(meta3, open(OUT_DIR / "m3_meta.json", "w"), ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("汇总表")
    print("=" * 72)
    print(f"{'方法':<22} {'AUC':>7} {'Acc':>8} {'F1':>8} {'coldAUC':>8} {'coldAcc':>8}")
    for r in results:
        print(f"{r['name']:<22} {r['auc']:7.3f} {r['full_acc']:8.1%} {r['full_f1']:8.1%} "
              f"{(r['cold_auc'] or float('nan')):8.3f} {(r['cold_acc'] or float('nan')):8.1%}")

    out = {
        "split": {"n_train": len(train_s), "n_test": len(test_s), "n_cold": int(cold_mask.sum())},
        "hyper": {"n_proto": N_PROTO, "topk": TOPK, "ga_epochs": GA_EPOCHS, "m1_k": M1_K},
        "n_event_train": int(len(X_ev)),
        "results": results,
        "elapsed_sec": time.time() - t0,
    }
    json.dump(out, open(OUT_DIR / "compare_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n结果写入 {OUT_DIR / 'compare_results.json'}  耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
