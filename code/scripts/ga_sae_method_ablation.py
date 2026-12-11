#!/usr/bin/env python3
"""GA-SAE method ablations on the SAME official embeddings (time7030).

Controlled offline eval (no LLM):
  - GA-SAE default (entropy + diversity)
  - GA-SAE w/o diversity
  - GA-SAE w/o entropy
  - GA-SAE w/o both regs
  - TopK-SAE (gated SAE + top-k) on same X
  - k-means soft assignment (K=64)

Metrics: recon cosine explained, usage entropy / n_alive, p_mix AUC/Acc, cold AUC/Acc.

Outputs:
  outputs/proagent/ga_sae_method_ablation/
    results.json, summary.md, ckpts/*.pt
"""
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
import torch.nn as nn
import torch.nn.functional as F

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402
from src.models.gated_sae import TopKSAE  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
OUT = OUTPUT_ROOT / "proagent" / "ga_sae_method_ablation"
CKPT = OUT / "ckpts"
OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

N_PROTO, TOPK, EPOCHS = 64, 6, 300
LAPLACE_M = 5.0
SEED = 0


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def recent_ai(s, w=5) -> bool:
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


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
    return {"acc": acc, "p": p, "r": r, "f1": f1}


def soft_p_help(W, y, m=LAPLACE_M):
    supp = W.sum(0) + 1e-8
    pos = (W * y[:, None]).sum(0)
    pbar = float(y.mean())
    return (pos + m * pbar) / (supp + m)


def usage_stats(W: np.ndarray) -> dict:
    usage = W.mean(0)
    usage_n = usage / max(usage.sum(), 1e-8)
    H = float(-(usage_n * np.log(usage_n + 1e-12)).sum())
    n_alive = int((usage > 1e-3).sum())
    eff = float(np.exp(-(W * np.log(W + 1e-8)).sum(1)).mean())
    return {
        "n_alive": n_alive,
        "usage_entropy": H,
        "eff_proto": eff,
        "max_usage": float(usage.max()),
        "usage_gini": float(1.0 - (usage_n ** 2).sum()),  # higher = more spread
    }


def recon_explained(X: np.ndarray, Xh: np.ndarray) -> dict:
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Rh = Xh / np.maximum(np.linalg.norm(Xh, axis=1, keepdims=True), 1e-8)
    cos = (Xn * Rh).sum(1)
    mean_dir = Xn.mean(0)
    mean_dir = mean_dir / max(np.linalg.norm(mean_dir), 1e-8)
    base = 1.0 - (Xn * mean_dir).sum(1)
    recon = 1.0 - cos
    expl = float(1.0 - recon.mean() / max(base.mean(), 1e-8))
    return {"mean_cos": float(cos.mean()), "explained_vs_mean": expl}


def report_row(name, scores, y, cold, extra=None):
    pred = (scores >= 0.5).astype(int)
    m = metrics(y, pred)
    a = auc(scores, y)
    row = {"name": name, "auc": a, "acc": m["acc"], "f1": m["f1"], **(extra or {})}
    print(f"  [{name}] AUC={a:.3f} Acc={m['acc']:.1%} F1={m['f1']:.1%}", end="")
    if cold.any():
        sc, yc = scores[cold], y[cold]
        mc = metrics(yc, (sc >= 0.5).astype(int))
        ca = auc(sc, yc)
        row["cold_auc"] = float(ca)
        row["cold_acc"] = float(mc["acc"])
        print(f" | cold AUC={ca:.3f} Acc={mc['acc']:.1%}", end="")
    print()
    return row


@torch.no_grad()
def encode_gasae(model: GASAE, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    ws, rs = [], []
    for i in range(0, len(Xt), 512):
        w = model.encode(Xt[i : i + 512], sparsify=True)
        r = model.decode(w)
        ws.append(w.numpy())
        rs.append(r.numpy())
    return np.concatenate(ws, 0), np.concatenate(rs, 0)


def train_topk_sae(
    X: np.ndarray,
    *,
    n_proto=64,
    topk=6,
    epochs=300,
    batch_size=256,
    lr=2e-3,
    l1_gate=0.05,
    seed=0,
    device=None,
):
    """Train TopKSAE on L2-normalized embeddings (MSE + gate sparsity)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8).to(device)
    model = TopKSAE(Xt.shape[1], n_proto, topk=topk).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = Xt.shape[0]
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        nb = 0
        for i in range(0, n, batch_size):
            xb = Xt[perm[i : i + batch_size]]
            opt.zero_grad()
            # train with top-k path
            code = model.encode_topk(xb)
            recon = model.sae.decode(code)
            l_recon = F.mse_loss(recon, xb)
            _, gate, _ = model.sae.encode(xb)
            loss = l_recon + l1_gate * gate.mean()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        if ep % 50 == 0 or ep == 1 or ep == epochs:
            print(f"  [TopK-SAE] ep {ep}/{epochs} loss={tot/max(nb,1):.4f}", flush=True)
    return model.cpu()


@torch.no_grad()
def encode_topk_simplex(model: TopKSAE, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    ws, rs = [], []
    for i in range(0, len(Xt), 512):
        xb = Xt[i : i + 512]
        code = model.encode_topk(xb).clamp_min(0)
        w = code / code.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        r = model.sae.decode(code)
        ws.append(w.numpy())
        rs.append(r.numpy())
    return np.concatenate(ws, 0), np.concatenate(rs, 0)


def fit_kmeans_soft(X_tr: np.ndarray, X_te: np.ndarray, k=64, tau=0.2, seed=0, n_iter=30):
    """Simple spherical k-means + soft assignment on unit sphere."""
    rng = np.random.default_rng(seed)
    Xn = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    idx = rng.choice(len(Xn), size=k, replace=False)
    C = Xn[idx].copy()
    for _ in range(n_iter):
        # assign
        sim = Xn @ C.T  # cosine
        lab = sim.argmax(1)
        for j in range(k):
            m = lab == j
            if m.any():
                v = Xn[m].mean(0)
                C[j] = v / max(np.linalg.norm(v), 1e-8)
            else:
                C[j] = Xn[rng.integers(0, len(Xn))]
    def soft(X):
        Xn2 = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        sim = Xn2 @ C.T
        z = sim / tau
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        W = e / e.sum(1, keepdims=True)
        R = W @ C
        return W.astype(np.float32), R.astype(np.float32)
    return soft(X_tr), soft(X_te), C


def eval_codes(name, W_tr, W_te, R_te, X_te, y_tr, y_te, cold):
    p_help = soft_p_help(W_tr, y_tr)
    mix = W_te @ p_help
    us = usage_stats(W_tr)
    rc = recon_explained(X_te, R_te)
    extra = {**us, **rc}
    return report_row(name, mix, y_te, cold, extra=extra)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} emb={EMB}")

    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}

    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train_sids, test_sids = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        train_sids.extend(x["sid"] for x in ss[:cut])
        test_sids.extend(x["sid"] for x in ss[cut:])

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2s[sid]["label"] for sid in sids], float)
        cold = np.array([not recent_ai(sid2s[sid]) for sid in sids])
        return X, y, cold

    X_tr, y_tr, _ = pack(train_sids)
    X_te, y_te, cold = pack(test_sids)
    print(f"train={len(train_sids)} test={len(test_sids)} cold={int(cold.sum())} pos_te={y_te.mean():.1%}")

    results = []
    metas = {}

    gasae_cfgs = [
        ("GA-SAE (default)", dict(entropy_w=0.001, divers_w=0.05)),
        ("GA-SAE w/o divers", dict(entropy_w=0.001, divers_w=0.0)),
        ("GA-SAE w/o entropy", dict(entropy_w=0.0, divers_w=0.05)),
        ("GA-SAE w/o both regs", dict(entropy_w=0.0, divers_w=0.0)),
    ]

    for name, kw in gasae_cfgs:
        print(f"\n=== train {name} ===")
        model, meta = train_gasae(
            X_tr,
            n_proto=N_PROTO,
            topk=TOPK,
            epochs=EPOCHS,
            batch_size=256,
            lr=2e-3,
            seed=SEED,
            device=device,
            **kw,
        )
        tag = name.replace(" ", "_").replace("/", "").replace("(", "").replace(")", "")
        torch.save(model.state_dict(), CKPT / f"{tag}.pt")
        metas[name] = meta
        W_tr, _ = encode_gasae(model, X_tr)
        W_te, R_te = encode_gasae(model, X_te)
        results.append(eval_codes(name, W_tr, W_te, R_te, X_te, y_tr, y_te, cold))

    print("\n=== train TopK-SAE (same embeddings) ===")
    topk_model = train_topk_sae(
        X_tr, n_proto=N_PROTO, topk=TOPK, epochs=EPOCHS, seed=SEED, device=device
    )
    torch.save(topk_model.state_dict(), CKPT / "TopK_SAE.pt")
    W_tr, _ = encode_topk_simplex(topk_model, X_tr)
    W_te, R_te = encode_topk_simplex(topk_model, X_te)
    results.append(eval_codes("TopK-SAE (same emb)", W_tr, W_te, R_te, X_te, y_tr, y_te, cold))

    print("\n=== k-means soft (K=64) ===")
    (W_tr, R_tr), (W_te, R_te), _ = fit_kmeans_soft(X_tr, X_te, k=N_PROTO, seed=SEED)
    results.append(eval_codes("k-means soft", W_tr, W_te, R_te, X_te, y_tr, y_te, cold))

    # table
    print("\n" + "=" * 88)
    hdr = f"{'method':<28} {'AUC':>6} {'Acc':>7} {'coldA':>6} {'alive':>5} {'H_use':>6} {'cos':>6} {'expl':>6}"
    print(hdr)
    lines = [hdr, "-" * 88]
    for r in results:
        line = (
            f"{r['name']:<28} {r['auc']:6.3f} {r['acc']:7.1%} "
            f"{r.get('cold_auc', float('nan')):6.3f} {r.get('n_alive', -1):5d} "
            f"{r.get('usage_entropy', float('nan')):6.3f} "
            f"{r.get('mean_cos', float('nan')):6.3f} "
            f"{r.get('explained_vs_mean', float('nan')):6.3f}"
        )
        print(line)
        lines.append(line)

    out = {
        "protocol": "official embeddings + time7030 + p_mix offline (no LLM)",
        "n_train": len(train_sids),
        "n_test": len(test_sids),
        "n_cold": int(cold.sum()),
        "hyper": {"K": N_PROTO, "topk": TOPK, "epochs": EPOCHS, "seed": SEED},
        "results": results,
        "metas": {k: {kk: vv for kk, vv in v.items() if kk != "final" or True} for k, v in metas.items()},
        "elapsed_sec": time.time() - t0,
    }
    # make metas JSON-safe
    def scrub(o):
        if isinstance(o, dict):
            return {k: scrub(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [scrub(x) for x in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o

    json.dump(scrub(out), open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    md = [
        "# SIMPL 方法消融（同官方 embedding，离线 p_mix）",
        "",
        f"- 切分 time7030：train={len(train_sids)} / test={len(test_sids)} / cold={int(cold.sum())}",
        f"- K={N_PROTO}, topk={TOPK}, epochs={EPOCHS}, seed={SEED}",
        f"- 耗时 {time.time()-t0:.0f}s",
        "",
        "## 结果表",
        "",
        "| method | AUC | Acc | coldAUC | n_alive | usageH | mean_cos | expl |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"| {r['name']} | {r['auc']:.3f} | {r['acc']:.1%} | "
            f"{r.get('cold_auc', float('nan')):.3f} | {r.get('n_alive', -1)} | "
            f"{r.get('usage_entropy', float('nan')):.3f} | "
            f"{r.get('mean_cos', float('nan')):.3f} | "
            f"{r.get('explained_vs_mean', float('nan')):.3f} |"
        )
    md += [
        "",
        "## 解读要点（自动占位，跑完后人工核对）",
        "",
        "- **vs TopK-SAE / k-means**：看 p_mix AUC 与 usage 多样性，是否体现单纯形 SIMPL 优势。",
        "- **w/o divers**：看 n_alive / usageH 是否塌缩，以及 AUC 是否掉。",
        "- **w/o entropy**：看稀疏度与 Acc 折中。",
        "",
        f"原始 JSON：`{OUT / 'results.json'}`",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n写入 {OUT / 'results.json'} 与 summary.md  耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
