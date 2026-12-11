#!/usr/bin/env python3
"""Offline encoder comparison under the strict-masked protocol (paper Table 3)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ga_sae_method_ablation import fit_kmeans_soft, train_topk_sae, encode_topk_simplex  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402
from sae_baseline_zoo import (  # noqa: E402
    auc, eval_run, encode_dense, encode_gated, train_batchtopk_sae,
    train_gated_sae, train_jump_sae, train_relu_sae,
)
from ga_sae_v2_lab import train_gasae_c, encode as encode_gac, fit_logistic  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_strict.parquet"
OUT = OUTPUT_ROOT / "proagent" / "sae_zoo_v2"
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K, TOPK, EPOCHS, BATCH, LR, SEED = 64, 6, 300, 256, 2e-3, 0


class DictSAE(nn.Module):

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


def batch_topk(z, k_per_sample):
    flat = z.flatten()
    k_tot = min(k_per_sample * z.shape[0], flat.numel())
    thresh = torch.topk(flat, k_tot).values[-1]
    return z * (z >= thresh).float()


def train_matryoshka(X, groups=(16, 32, 64), k=TOPK, epochs=EPOCHS, seed=SEED):
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8).to(DEV)
    m = DictSAE(Xt.shape[1], K).to(DEV)
    m.renorm()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            z = batch_topk(m.encode(xb), k)
            loss = 0.0
            for g in groups:
                loss = loss + F.mse_loss(
                    z[:, :g] @ m.D[:, :g].T + m.b_dec, xb)
            opt.zero_grad(); loss.backward(); opt.step(); m.renorm()
    return m.cpu()


class SwitchSAE(nn.Module):

    def __init__(self, d, k_total=K, n_expert=4):
        super().__init__()
        self.n_expert = n_expert
        self.k_e = k_total // n_expert
        self.router = nn.Linear(d, n_expert)
        self.enc = nn.Linear(d, k_total)
        self.D = nn.Parameter(torch.randn(d, k_total) * (1.0 / d ** 0.5))
        self.b_dec = nn.Parameter(torch.zeros(d))

    @torch.no_grad()
    def renorm(self):
        self.D.copy_(F.normalize(self.D, dim=0, eps=1e-8))

    def forward(self, x, topk=TOPK):
        gate = F.softmax(self.router(x - self.b_dec), dim=-1)       # (B,E)
        eid = gate.argmax(-1)
        z_full = F.relu(self.enc(x - self.b_dec))
        mask = torch.zeros_like(z_full)
        for e in range(self.n_expert):
            sel = eid == e
            if sel.any():
                mask[sel, e * self.k_e:(e + 1) * self.k_e] = 1.0
        z = z_full * mask
        if topk and topk < z.shape[1]:
            vals, idx = torch.topk(z, topk, dim=-1)
            m2 = torch.zeros_like(z)
            m2.scatter_(-1, idx, 1.0)
            z = z * m2
        scale = gate.gather(-1, eid[:, None])
        recon = (z @ self.D.T) * (scale / scale.detach()) + self.b_dec
        return z, recon, gate, eid


def train_switch(X, epochs=EPOCHS, seed=SEED, alpha=0.01):
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8).to(DEV)
    m = SwitchSAE(Xt.shape[1]).to(DEV)
    m.renorm()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            z, recon, gate, eid = m(xb)
            f = torch.zeros(m.n_expert, device=DEV)
            for e in range(m.n_expert):
                f[e] = (eid == e).float().mean()
            P = gate.mean(0)
            loss = F.mse_loss(recon, xb) + alpha * m.n_expert * (f * P).sum()
            opt.zero_grad(); loss.backward(); opt.step(); m.renorm()
    return m.cpu()


@torch.no_grad()
def encode_switch(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    zs, rs = [], []
    for i in range(0, len(Xt), 512):
        z, recon, _, _ = m(Xt[i:i + 512])
        zs.append(z.clamp_min(0).numpy())
        rs.append(recon.numpy())
    return np.concatenate(zs), np.concatenate(rs)


class RASAE(nn.Module):

    def __init__(self, d, k, C, delta=0.1):
        super().__init__()
        self.register_buffer("C", torch.tensor(C, dtype=torch.float32))  # (M,d)
        self.logitA = nn.Parameter(torch.randn(k, C.shape[0]) * 0.1)
        self.Lam = nn.Parameter(torch.zeros(d, k))
        self.enc = nn.Linear(d, k)
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.delta = delta

    def dict(self):
        A = F.softmax(self.logitA, dim=-1)
        D = (A @ self.C).T                              # (d,k)
        lam = self.Lam
        norm = lam.norm(dim=0, keepdim=True).clamp_min(1e-8)
        lam = lam * (norm.clamp(max=self.delta) / norm)
        return D + lam

    def encode(self, x):
        return F.relu(self.enc(x - self.b_dec))

    def decode(self, z):
        return z @ self.dict().T + self.b_dec


def train_rasae(X, epochs=EPOCHS, seed=SEED, n_cand=256, k=TOPK):
    from sklearn.cluster import KMeans
    torch.manual_seed(seed)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    C = KMeans(n_clusters=n_cand, n_init=4, random_state=seed).fit(Xn).cluster_centers_
    Xt = torch.tensor(Xn, dtype=torch.float32).to(DEV)
    m = RASAE(Xt.shape[1], K, C).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            z = batch_topk(m.encode(xb), k)
            loss = F.mse_loss(m.decode(z), xb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m.cpu()


@torch.no_grad()
def encode_rasae(m, X, topk=TOPK):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    zs, rs = [], []
    for i in range(0, len(Xt), 512):
        z = m.encode(Xt[i:i + 512])
        vals, idx = torch.topk(z, topk, dim=-1)
        mask = torch.zeros_like(z)
        mask.scatter_(-1, idx, 1.0)
        z = z * mask
        zs.append(z.clamp_min(0).numpy())
        rs.append(m.decode(z).numpy())
    return np.concatenate(zs), np.concatenate(rs)


class MPSAE(nn.Module):

    def __init__(self, d, k):
        super().__init__()
        self.D = nn.Parameter(torch.randn(d, k) * (1.0 / d ** 0.5))
        self.b_dec = nn.Parameter(torch.zeros(d))

    @torch.no_grad()
    def renorm(self):
        self.D.copy_(F.normalize(self.D, dim=0, eps=1e-8))

    def encode_mp(self, x, steps=TOPK):
        r = x - self.b_dec
        z = torch.zeros(x.shape[0], self.D.shape[1], device=x.device)
        for _ in range(steps):
            corr = r @ self.D                       # (B,K)
            j = corr.argmax(-1)
            a = F.relu(corr.gather(-1, j[:, None]))
            onehot = F.one_hot(j, self.D.shape[1]).float()
            z = z + onehot * a
            r = r - a * self.D[:, j].T
        return z

    def decode(self, z):
        return z @ self.D.T + self.b_dec


def train_mpsae(X, epochs=EPOCHS, seed=SEED):
    torch.manual_seed(seed)
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8).to(DEV)
    m = MPSAE(Xt.shape[1], K).to(DEV)
    m.renorm()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            z = m.encode_mp(xb)
            loss = F.mse_loss(m.decode(z), xb)
            opt.zero_grad(); loss.backward(); opt.step(); m.renorm()
    return m.cpu()


@torch.no_grad()
def encode_mpsae(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    zs, rs = [], []
    for i in range(0, len(Xt), 512):
        z = m.encode_mp(Xt[i:i + 512])
        zs.append(z.clamp_min(0).numpy())
        rs.append(m.decode(z).numpy())
    return np.concatenate(zs), np.concatenate(rs)


def semi_nmf(X_tr, X_te, k=K, iters=200, seed=SEED):
    rng = np.random.default_rng(seed)
    Xn = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    G = np.abs(rng.standard_normal((len(Xn), k))) * 0.1 + 1e-3

    def pos(M):
        return (np.abs(M) + M) / 2

    def neg(M):
        return (np.abs(M) - M) / 2

    F_ = None
    for _ in range(iters):
        F_ = Xn.T @ G @ np.linalg.pinv(G.T @ G + 1e-6 * np.eye(k))
        XtF = Xn @ F_
        FtF = F_.T @ F_
        G = G * np.sqrt((pos(XtF) + G @ neg(FtF)) /
                        np.maximum(neg(XtF) + G @ pos(FtF), 1e-9))

    def enc(Xq, it=100):
        Xq = Xq / np.maximum(np.linalg.norm(Xq, axis=1, keepdims=True), 1e-8)
        Gq = np.abs(rng.standard_normal((len(Xq), k))) * 0.1 + 1e-3
        XtF = Xq @ F_
        FtF = F_.T @ F_
        for _ in range(it):
            Gq = Gq * np.sqrt((pos(XtF) + Gq @ neg(FtF)) /
                              np.maximum(neg(XtF) + Gq @ pos(FtF), 1e-9))
        return Gq

    G_te = enc(X_te)
    R_te = G_te @ F_.T
    return G, G_te, R_te


def main():
    t0 = time.time()
    emb = pd.read_parquet(EMB).set_index("sid")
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
    print(f"strict: train={len(tr)} test={len(te)} pos_te={y_te.mean():.1%} "
          f"dev={DEV}", flush=True)

    results = []

    def add(family, row):
        row["family"] = family
        results.append(row)

    # ---- ours ----
    m, _ = train_gasae(X_tr, n_proto=K, topk=TOPK, epochs=EPOCHS,
                       batch_size=BATCH, lr=LR, seed=SEED, device=DEV)
    W_tr = encode_gac(m, X_tr)
    W_te = encode_gac(m, X_te)
    with torch.no_grad():
        R_te = (torch.tensor(W_te) @ m.D.T.cpu()).numpy()
    add("GA-SAE", eval_run("GA-SAE (strict)", W_tr, W_te, R_te, X_te, y_tr, y_te))

    c2 = int(len(tr) * 0.8)
    Xf, yf = X_tr[:c2], y_tr[:c2]
    Xv, yv = X_tr[c2:], y_tr[c2:]
    lam_rows = []
    for lam in (0.1, 0.3, 1.0):
        mc, q, a, b = train_gasae_c(Xf, K, TOPK, lam_cal=lam, y=yf)
        Wv = encode_gac(mc, Xv)
        sv = 1 / (1 + np.exp(-(a * (Wv @ q) + b)))
        lam_rows.append((float(auc(sv, yv)), lam))
        print(f"  gasae-c lam={lam} val_auc={lam_rows[-1][0]:.3f}", flush=True)
    lam_best = max(lam_rows)[1]
    mc, q, a, b = train_gasae_c(X_tr, K, TOPK, lam_cal=lam_best, y=y_tr)
    Wc_tr, Wc_te = encode_gac(mc, X_tr), encode_gac(mc, X_te)
    with torch.no_grad():
        Rc_te = (torch.tensor(Wc_te) @ mc.D.T.cpu()).numpy()
    row = eval_run(f"GA-SAE-C lam={lam_best} (strict)", Wc_tr, Wc_te, Rc_te,
                   X_te, y_tr, y_te)
    s_te = 1 / (1 + np.exp(-(a * (Wc_te @ q) + b)))
    row["head_auc"] = float(auc(s_te, y_te))
    row["head_acc"] = float(((s_te >= .5) == y_te).mean())
    row["lam"] = lam_best
    print(f"  [SIMPL lambda_cal head] AUC={row['head_auc']:.3f} "
          f"Acc={row['head_acc']*100:.1f}", flush=True)
    add("GA-SAE-C", row)

    m = train_relu_sae(X_tr, 1e-3)
    Z_tr, _ = encode_dense(m, X_tr)
    Z_te, R_te = encode_dense(m, X_te)
    add("ReLU-SAE", eval_run("ReLU-SAE (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_gated_sae(X_tr, 0.01)
    Z_tr, _ = encode_gated(m, X_tr)
    Z_te, R_te = encode_gated(m, X_te)
    add("Gated-SAE", eval_run("Gated-SAE (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_jump_sae(X_tr, 3e-3)
    Z_tr, _ = encode_dense(m, X_tr, jump=True)
    Z_te, R_te = encode_dense(m, X_te, jump=True)
    add("JumpReLU-SAE", eval_run("JumpReLU (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_topk_sae(X_tr, n_proto=K, topk=TOPK, epochs=EPOCHS, seed=SEED,
                       device=DEV)
    W_tr, _ = encode_topk_simplex(m, X_tr)
    W_te, R_te = encode_topk_simplex(m, X_te)
    add("TopK-SAE", eval_run("TopK-SAE (strict)", W_tr, W_te, R_te, X_te, y_tr, y_te))

    m = train_batchtopk_sae(X_tr)
    Z_tr, _ = encode_dense(m, X_tr, topk=TOPK)
    Z_te, R_te = encode_dense(m, X_te, topk=TOPK)
    add("BatchTopK-SAE", eval_run("BatchTopK (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_matryoshka(X_tr)
    Z_tr, _ = encode_dense(m, X_tr, topk=TOPK)
    Z_te, R_te = encode_dense(m, X_te, topk=TOPK)
    add("Matryoshka-SAE", eval_run("Matryoshka (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_switch(X_tr)
    Z_tr, _ = encode_switch(m, X_tr)
    Z_te, R_te = encode_switch(m, X_te)
    add("Switch-SAE", eval_run("Switch (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_rasae(X_tr)
    Z_tr, _ = encode_rasae(m, X_tr)
    Z_te, R_te = encode_rasae(m, X_te)
    add("RA-SAE", eval_run("RA-SAE (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_mpsae(X_tr)
    Z_tr, _ = encode_mpsae(m, X_tr)
    Z_te, R_te = encode_mpsae(m, X_te)
    add("MP-SAE", eval_run("MP-SAE (strict)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    (W_tr, _), (W_te, R_te), _ = fit_kmeans_soft(X_tr, X_te, k=K, seed=SEED)
    add("k-means", eval_run("k-means soft (strict)", W_tr, W_te, R_te, X_te, y_tr, y_te))

    G_tr, G_te, R_te = semi_nmf(X_tr, X_te)
    add("Semi-NMF", eval_run("Semi-NMF (strict)", G_tr, G_te, R_te, X_te, y_tr, y_te))

    Xn_tr = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    Xn_te = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)
    s_knn = np.empty(len(te))
    for b_ in range(0, len(te), 512):
        sims = Xn_te[b_:b_ + 512] @ Xn_tr.T
        idx = np.argpartition(-sims, 50, axis=1)[:, :50]
        s_knn[b_:b_ + 512] = y_tr[idx].mean(1)
    add("kNN prior", {"name": "kNN k=50 (strict)",
                      "auc": float(auc(s_knn, y_te)),
                      "acc": float(((s_knn >= .5) == y_te).mean())})
    print(f"  [kNN] AUC={auc(s_knn, y_te):.3f} "
          f"Acc={((s_knn>=.5)==y_te).mean()*100:.1f}", flush=True)

    stat = {}
    for sid, y in zip(tr, y_tr):
        app = sid2s[sid]["current"].get("app_name") or "?"
        c = stat.setdefault(app, [0.0, 0.0])
        c[0] += y
        c[1] += 1
    pbar = y_tr.mean()
    s_app = np.array([(stat.get(sid2s[sid]["current"].get("app_name") or "?",
                                [0, 0])[0] + 5 * pbar) /
                      (stat.get(sid2s[sid]["current"].get("app_name") or "?",
                                [0, 0])[1] + 5) for sid in te])
    add("app-only prior", {"name": "app prior (strict)",
                           "auc": float(auc(s_app, y_te)),
                           "acc": float(((s_app >= .5) == y_te).mean())})
    print(f"  [app] AUC={auc(s_app, y_te):.3f} "
          f"Acc={((s_app>=.5)==y_te).mean()*100:.1f}", flush=True)

    pred = fit_logistic(Xn_tr, y_tr)
    p = pred(Xn_te)
    add("probe", {"name": "dense logistic probe (strict)",
                  "auc": float(auc(p, y_te)),
                  "acc": float(((p >= .5) == y_te).mean())})
    print(f"  [probe] AUC={auc(p, y_te):.3f} "
          f"Acc={((p>=.5)==y_te).mean()*100:.1f}", flush=True)

    json.dump({"protocol": "strict masked embeddings (AI tokens deleted), "
                           "time7030, simplex p_mix offline",
               "n_train": len(tr), "n_test": len(te),
               "results": results, "elapsed": time.time() - t0},
              open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)

    md = ["# SAE zoo v2 (strict masked protocol)", "",
          "| family | AUC | Acc@0.5 | Platt | alive | expl | top3 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        md.append(f"| {r['family']} | {r.get('auc', float('nan')):.3f} | "
                  f"{r.get('acc', float('nan'))*100:.1f} | "
                  f"{r.get('platt_acc', float('nan'))*100 if r.get('platt_acc') is not None else float('nan'):.1f} | "
                  f"{r.get('n_alive', '')} | "
                  f"{r.get('expl', float('nan')):.3f} | "
                  f"{r.get('top3_mass', float('nan')):.2f} |")
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSAE_ZOO_V2_DONE {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
