#!/usr/bin/env python3
"""Exploratory: Transformer and other supervised baselines for the compositional task."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e2_main_table import MIN_SEG, load_llm_labels  # noqa: E402
from eval_composition import DOM_LIST, eval_repr  # noqa: E402
from eval_compositional_sae import train_seg_sae  # noqa: E402
from run_sae_event_pipeline import l2norm_rows  # noqa: E402

L = 32
ND = len(DOM_LIST)


def get_combos(Y):
    pc = Counter()
    for i in range(len(Y)):
        for a, b in combinations(np.where(Y[i] == 1)[0].tolist(), 2):
            pc[(a, b)] += 1
    return pc.most_common()


class SegTransformer(nn.Module):
    def __init__(self, d_in=1024, d=128, heads=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.randn(1, L, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, batch_first=True,
                                         dropout=0.1, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, ND)

    def forward(self, x):                       # (B,L,1024)
        h = self.enc(self.proj(x) + self.pos)
        return self.head(h.mean(1))             # (B,7)


def transformer_eval(Xn, Y, combos, dev, seeds=(0, 1), epochs=150):
    Xt = torch.from_numpy(Xn).float()
    Yt = torch.from_numpy(Y).float()
    f1s_all = []
    for sd in seeds:
        torch.manual_seed(sd)
        f1s = []
        for (a, b), _ in combos:
            both = (Y[:, a] == 1) & (Y[:, b] == 1)
            if both.sum() < MIN_SEG:
                continue
            tr = np.where(~both)[0]
            te = np.where(both)[0]
            model = SegTransformer().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            bce = nn.BCEWithLogitsLoss()
            Xtr, Ytr = Xt[tr].to(dev), Yt[tr].to(dev)
            for ep in range(epochs):
                perm = torch.randperm(len(tr), device=dev)
                for i in range(0, len(tr), 64):
                    idx = perm[i:i + 64]
                    opt.zero_grad()
                    loss = bce(model(Xtr[idx]), Ytr[idx])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                pred = (torch.sigmoid(model(Xt[te].to(dev))) > 0.5).cpu().numpy().astype(int)
            f1s.append(f1_score(Y[te][:, [a, b]], pred[:, [a, b]],
                                average="macro", zero_division=0))
        f1s_all.append(float(np.mean(f1s)))
        print(f"    [A] transformer seed{sd}: F1={f1s_all[-1]:.3f}", flush=True)
    return float(np.mean(f1s_all)), float(np.std(f1s_all))


def supcon_repr(emb, Y, single_mask, dev, seed, epochs=500, temp=0.1):
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 128)).to(dev)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    idx = np.where(single_mask)[0]
    lab = Y[idx].argmax(1)
    X = torch.from_numpy(emb[idx]).float().to(dev)
    lab_t = torch.from_numpy(lab).to(dev)
    for ep in range(epochs):
        z = nn.functional.normalize(enc(X), dim=1)
        sim = z @ z.T / temp
        mask_pos = (lab_t[:, None] == lab_t[None, :]).float()
        mask_pos.fill_diagonal_(0)
        logits = sim - 1e9 * torch.eye(len(idx), device=dev)
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        denom = mask_pos.sum(1).clamp_min(1)
        loss = -(mask_pos * log_prob).sum(1).div(denom).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Z = enc(torch.from_numpy(emb).float().to(dev)).cpu().numpy()
    return Z


def prototype_eval(emb, Y, combos, single_mask):
    en = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    protos = np.zeros((ND, emb.shape[1]))
    for d in range(ND):
        m = single_mask & (Y[:, d] == 1)
        if m.sum() > 0:
            p = en[m].mean(0)
            protos[d] = p / (np.linalg.norm(p) + 1e-9)
    S = en @ protos.T                            # (N,7)
    f1s = []
    for (a, b), _ in combos:
        both = (Y[:, a] == 1) & (Y[:, b] == 1)
        if both.sum() < MIN_SEG:
            continue
        tr = np.where(~both)[0]
        te = np.where(both)[0]
        pred = np.zeros((len(te), ND), int)
        for d in range(ND):
            cand = np.quantile(S[tr, d], np.linspace(0.3, 0.95, 14))
            best_t, best_f = 0.5, -1
            for t in cand:
                f = f1_score(Y[tr, d], (S[tr, d] > t).astype(int), zero_division=0)
                if f > best_f:
                    best_f, best_t = f, t
            pred[:, d] = (S[te, d] > best_t).astype(int)
        f1s.append(f1_score(Y[te][:, [a, b]], pred[:, [a, b]],
                            average="macro", zero_division=0))
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    Y = load_llm_labels(N)
    single_mask = (Y.sum(1) == 1)
    combos = get_combos(Y)
    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    Xn = l2norm_rows(X.reshape(N * L, 1024)).reshape(N, L, 1024)
    emb = X.mean(1)

    out = {}

    print("[A] Transformer 端到端（per-combo 重训，2 seeds）...", flush=True)
    m, s = transformer_eval(Xn, Y, combos, dev)
    out["A_transformer_e2e"] = {"mean": round(m, 3), "std": round(s, 3)}

    print("[B] SupCon（singleton 表示层监督）+ linear probe ...", flush=True)
    f1s = []
    for sd in [0, 1]:
        Z = supcon_repr(emb, Y, single_mask, dev, sd)
        f1, _, _ = eval_repr("supcon", Z, Y, combos, min_seg=MIN_SEG)
        f1s.append(f1)
        print(f"    [B] supcon seed{sd}: F1={f1:.3f}", flush=True)
    out["B_supcon"] = {"mean": round(float(np.mean(f1s)), 3),
                       "std": round(float(np.std(f1s)), 3)}

    print("[C] 对齐-only（无重构，≈CBM 范式）...", flush=True)
    f1s = []
    for sd in [0, 1]:
        R = train_seg_sae(Xn, Y, single_mask, 1024, 300, 1.0, 16, dev,
                          sparse=False, seed=sd, recon_weight=0.0)
        f1, _, _ = eval_repr("alignonly", R, Y, combos, min_seg=MIN_SEG)
        f1s.append(f1)
        print(f"    [C] align-only seed{sd}: F1={f1:.3f}", flush=True)
    out["C_align_only"] = {"mean": round(float(np.mean(f1s)), 3),
                           "std": round(float(np.std(f1s)), 3)}

    print("[D] 原型 NCM（免训练）...", flush=True)
    f1 = prototype_eval(emb, Y, combos, single_mask)
    out["D_prototype_ncm"] = round(f1, 3)
    print(f"    [D] prototype: F1={f1:.3f}", flush=True)

    print("\n" + "=" * 64)
    print("E7 现代基线汇总（vs ours dense+align 0.603±0.002）")
    print("=" * 64)
    print(f"  Transformer 端到端        {out['A_transformer_e2e']['mean']:.3f}±{out['A_transformer_e2e']['std']:.3f}")
    print(f"  SupCon+linear(表示层监督) {out['B_supcon']['mean']:.3f}±{out['B_supcon']['std']:.3f}")
    print(f"  对齐-only(无重构/CBM式)   {out['C_align_only']['mean']:.3f}±{out['C_align_only']['std']:.3f}")
    print(f"  原型 NCM(免训练)          {out['D_prototype_ncm']:.3f}")

    (OUTPUT_ROOT / "eval_fair" / "e7_modern_baselines.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {OUTPUT_ROOT / 'eval_fair' / 'e7_modern_baselines.json'}")


if __name__ == "__main__":
    main()
