#!/usr/bin/env python3
"""SAE baseline zoo on the SAME official embeddings (time7030).

Adds standard SAE families missing from ga_sae_method_ablation:
  - ReLU-SAE (L1)      : vanilla Anthropic-style SAE, z = ReLU(W(x-b_dec)+b), MSE + l1*|z|
  - Gated-SAE          : sigma(gate) * ReLU(mag), MSE + l1*gate.mean()
  - JumpReLU-SAE       : z = pre * H(pre - theta), straight-through estimator, MSE + l0
  - BatchTopK-SAE      : batch-level top-(B*k) mask during training, per-sample topk at eval

Each family sweeps its sparsity knob; we report every point plus the best-AUC one.
Protocol identical to ga_sae_method_ablation.py: per-user 70/30 chronological split,
codes renormalized onto the simplex, Laplace-smoothed p_help from train, p_mix on test.

Outputs: outputs/proagent/sae_baseline_zoo/{results.json, summary.md}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
OUT = OUTPUT_ROOT / "proagent" / "sae_baseline_zoo"
OUT.mkdir(parents=True, exist_ok=True)

N_PROTO, TOPK, EPOCHS, BATCH, LR = 64, 6, 300, 256, 2e-3
LAPLACE_M = 5.0
SEED = 0


# ---------------- shared eval (mirrors ga_sae_method_ablation) ----------------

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
    return {"n_alive": n_alive, "usage_entropy": H}


def recon_explained(X: np.ndarray, Xh: np.ndarray) -> float:
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Rh = Xh / np.maximum(np.linalg.norm(Xh, axis=1, keepdims=True), 1e-8)
    cos = (Xn * Rh).sum(1)
    mean_dir = Xn.mean(0)
    mean_dir = mean_dir / max(np.linalg.norm(mean_dir), 1e-8)
    base = 1.0 - (Xn * mean_dir).sum(1)
    recon = 1.0 - cos
    return float(1.0 - recon.mean() / max(base.mean(), 1e-8))


def simplexify(Z: np.ndarray) -> np.ndarray:
    Z = np.clip(Z, 0, None)
    s = Z.sum(1, keepdims=True)
    return Z / np.maximum(s, 1e-8)


def platt_acc(mix_tr, y_tr, mix_te, y_te):
    """Fit 1-d logistic on z-scored train scores, report test Acc at 0.5."""
    x = np.asarray(mix_tr, float)
    y = np.asarray(y_tr, float)
    mu, sd = x.mean(), max(x.std(), 1e-8)
    xz = (x - mu) / sd
    a, b = 1.0, 0.0
    for _ in range(500):
        p = 1.0 / (1.0 + np.exp(-(a * xz + b)))
        a -= 2.0 * ((p - y) * xz).mean()
        b -= 2.0 * (p - y).mean()
    xt = (np.asarray(mix_te, float) - mu) / sd
    pt = 1.0 / (1.0 + np.exp(-(a * xt + b)))
    return float(((pt >= 0.5).astype(int) == y_te).mean())


def eval_run(name, Z_tr, Z_te, R_te, X_te, y_tr, y_te, extra=None):
    W_tr, W_te = simplexify(Z_tr), simplexify(Z_te)
    p_help = soft_p_help(W_tr, y_tr)
    mix_tr = W_tr @ p_help
    mix = W_te @ p_help
    pred = (mix >= 0.5).astype(int)
    acc = float((pred == y_te).mean())
    a = auc(mix, y_te)
    pacc = platt_acc(mix_tr, y_tr, mix, y_te)
    us = usage_stats(W_tr)
    ex = recon_explained(X_te, R_te)
    l0 = float((Z_tr > 1e-6).sum(1).mean())
    top3 = float(np.sort(W_te, axis=1)[:, -3:].sum(1).mean())
    row = {"name": name, "auc": a, "acc": acc, "platt_acc": pacc, "expl": ex,
           "l0_train": l0, "top3_mass": top3, **us, **(extra or {})}
    print(f"  [{name}] AUC={a:.3f} Acc={acc:.1%} Platt={pacc:.1%} "
          f"alive={us['n_alive']} expl={ex:.3f} L0={l0:.1f} top3={top3:.2f}",
          flush=True)
    return row


# ---------------- models ----------------

class ReluSAE(nn.Module):
    """Vanilla SAE: z = ReLU(W_e(x - b_dec) + b_e), xh = D z + b_dec."""

    def __init__(self, d, k):
        super().__init__()
        self.enc = nn.Linear(d, k)
        self.D = nn.Parameter(torch.randn(d, k) * (1.0 / d ** 0.5))
        self.b_dec = nn.Parameter(torch.zeros(d))

    @torch.no_grad()
    def renorm(self):
        self.D.copy_(F.normalize(self.D, dim=0, eps=1e-8))

    def encode(self, x):
        return F.relu(self.enc(x - self.b_dec))

    def decode(self, z):
        return z @ self.D.T + self.b_dec


class JumpStep(torch.autograd.Function):
    """H(pre - theta) with rectangle-kernel straight-through gradients."""

    @staticmethod
    def forward(ctx, pre, theta, eps):
        ctx.save_for_backward(pre, theta)
        ctx.eps = eps
        return (pre > theta).float()

    @staticmethod
    def backward(ctx, g):
        pre, theta = ctx.saved_tensors
        eps = ctx.eps
        near = (((pre - theta).abs() < eps / 2).float() / eps)
        return g * near, -(g * near).sum(0), None


class JumpReluSAE(nn.Module):
    def __init__(self, d, k, eps=0.05):
        super().__init__()
        self.enc = nn.Linear(d, k)
        self.log_theta = nn.Parameter(torch.full((k,), float(np.log(0.1))))
        self.D = nn.Parameter(torch.randn(d, k) * (1.0 / d ** 0.5))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.eps = eps

    @torch.no_grad()
    def renorm(self):
        self.D.copy_(F.normalize(self.D, dim=0, eps=1e-8))

    def encode(self, x):
        pre = self.enc(x - self.b_dec)
        theta = self.log_theta.exp()
        gate = JumpStep.apply(pre, theta, self.eps)
        return pre * gate, gate

    def decode(self, z):
        return z @ self.D.T + self.b_dec


def train_relu_sae(X, l1, epochs=EPOCHS, seed=SEED, scale=32.0):
    """Standard convention: inputs at ~sqrt(d) norm so MSE/L1 scales match."""
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8) * scale
    m = ReluSAE(Xt.shape[1], N_PROTO)
    m.renorm()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            z = m.encode(xb)
            loss = F.mse_loss(m.decode(z), xb) + l1 * z.abs().sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); m.renorm()
    m.in_scale = scale
    return m


def train_gated_sae(X, l1_gate, epochs=EPOCHS, seed=SEED):
    from src.models.gated_sae import GatedSAE
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    m = GatedSAE(Xt.shape[1], N_PROTO, bias=True)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            loss, _ = m.loss(xb, l1_gate=l1_gate)
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def train_jump_sae(X, l0, epochs=EPOCHS, seed=SEED, scale=32.0):
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8) * scale
    m = JumpReluSAE(Xt.shape[1], N_PROTO)
    m.renorm()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            z, gate = m.encode(xb)
            loss = F.mse_loss(m.decode(z), xb) + l0 * gate.sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); m.renorm()
    m.in_scale = scale
    return m


def train_batchtopk_sae(X, k_per_sample=TOPK, epochs=EPOCHS, seed=SEED):
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    m = ReluSAE(Xt.shape[1], N_PROTO)
    m.renorm()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            z = m.encode(xb)
            flat = z.flatten()
            k_tot = min(k_per_sample * xb.shape[0], flat.numel())
            thresh = torch.topk(flat, k_tot).values[-1]
            z = z * (z >= thresh).float()
            loss = F.mse_loss(m.decode(z), xb)
            opt.zero_grad(); loss.backward(); opt.step(); m.renorm()
    return m


@torch.no_grad()
def encode_dense(m, X, topk=None, jump=False):
    scale = getattr(m, "in_scale", 1.0)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8) * scale
    zs, rs = [], []
    for i in range(0, len(Xt), 512):
        xb = Xt[i:i + 512]
        if jump:
            z, _ = m.encode(xb)
        else:
            z = m.encode(xb)
        if topk is not None and topk < z.shape[1]:
            vals, idx = torch.topk(z, topk, dim=-1)
            mask = torch.zeros_like(z)
            mask.scatter_(-1, idx, 1.0)
            z = z * mask
        zs.append(z.clamp_min(0).numpy())
        rs.append(m.decode(z).numpy())
    return np.concatenate(zs), np.concatenate(rs)


@torch.no_grad()
def encode_gated(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    zs, rs = [], []
    for i in range(0, len(Xt), 512):
        xb = Xt[i:i + 512]
        code, gate, _ = m.encode(xb)
        zs.append(code.clamp_min(0).numpy())
        rs.append(m.decode(code).numpy())
    return np.concatenate(zs), np.concatenate(rs)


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
        cut = int(len(ss) * 0.7)
        train_sids.extend(x["sid"] for x in ss[:cut])
        test_sids.extend(x["sid"] for x in ss[cut:])

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2s[sid]["label"] for sid in sids], float)
        return X, y

    X_tr, y_tr = pack(train_sids)
    X_te, y_te = pack(test_sids)
    print(f"train={len(train_sids)} test={len(test_sids)} pos_te={y_te.mean():.1%}",
          flush=True)

    results = []

    print("\n=== ReLU-SAE (L1) sweep ===", flush=True)
    for l1 in (1e-3, 3e-3, 1e-2, 3e-2):
        m = train_relu_sae(X_tr, l1)
        Z_tr, _ = encode_dense(m, X_tr)
        Z_te, R_te = encode_dense(m, X_te)
        results.append(eval_run(f"ReLU-SAE l1={l1:g}", Z_tr, Z_te, R_te, X_te,
                                y_tr, y_te, {"family": "relu", "knob": l1}))

    print("\n=== Gated-SAE sweep ===", flush=True)
    for l1 in (0.01, 0.05, 0.2):
        m = train_gated_sae(X_tr, l1)
        Z_tr, _ = encode_gated(m, X_tr)
        Z_te, R_te = encode_gated(m, X_te)
        results.append(eval_run(f"Gated-SAE l1={l1:g}", Z_tr, Z_te, R_te, X_te,
                                y_tr, y_te, {"family": "gated", "knob": l1}))

    print("\n=== JumpReLU-SAE sweep ===", flush=True)
    for l0 in (3e-3, 1e-2, 3e-2):
        m = train_jump_sae(X_tr, l0)
        Z_tr, _ = encode_dense(m, X_tr, jump=True)
        Z_te, R_te = encode_dense(m, X_te, jump=True)
        results.append(eval_run(f"JumpReLU-SAE l0={l0:g}", Z_tr, Z_te, R_te, X_te,
                                y_tr, y_te, {"family": "jump", "knob": l0}))

    print("\n=== BatchTopK-SAE ===", flush=True)
    m = train_batchtopk_sae(X_tr)
    Z_tr, _ = encode_dense(m, X_tr, topk=TOPK)
    Z_te, R_te = encode_dense(m, X_te, topk=TOPK)
    results.append(eval_run("BatchTopK-SAE k=6", Z_tr, Z_te, R_te, X_te,
                            y_tr, y_te, {"family": "batchtopk", "knob": TOPK}))

    # best per family
    best = {}
    for r in results:
        f = r["family"]
        if f not in best or (r["auc"] == r["auc"] and r["auc"] > best[f]["auc"]):
            best[f] = r
    print("\n=== best per family ===")
    for f, r in best.items():
        print(f"  {f:<10} {r['name']:<24} AUC={r['auc']:.3f} Acc={r['acc']:.1%} "
              f"alive={r['n_alive']} expl={r['expl']:.3f}")

    out = {
        "protocol": "official embeddings + time7030 + p_mix offline (no LLM), "
                    "codes renormalized to simplex",
        "n_train": len(train_sids), "n_test": len(test_sids),
        "hyper": {"K": N_PROTO, "epochs": EPOCHS, "seed": SEED, "lr": LR},
        "results": results,
        "best_per_family": {k: v["name"] for k, v in best.items()},
        "elapsed_sec": time.time() - t0,
    }
    json.dump(out, open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    md = ["# SAE baseline zoo (same official embeddings, offline p_mix)", "",
          f"- split time7030: train={len(train_sids)} / test={len(test_sids)}",
          f"- K={N_PROTO}, epochs={EPOCHS}, seed={SEED}", "",
          "| method | AUC | Acc@0.5 | alive | expl | L0(train) |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in results:
        md.append(f"| {r['name']} | {r['auc']:.3f} | {r['acc']:.1%} | "
                  f"{r['n_alive']} | {r['expl']:.3f} | {r['l0_train']:.1f} |")
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nsaved to {OUT}  elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
