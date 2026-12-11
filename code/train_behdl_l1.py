#!/usr/bin/env python3
"""Phase A: trains BehDL Layer-1 (gated SAE) and compares it with DictFactorization."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import DICT_RANK, DICT_SVD_DIM, OUTPUT_ROOT  # noqa: E402
from src.models.gated_sae import GatedSAE  # noqa: E402

OUT = OUTPUT_ROOT / "behdl_l1"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=DICT_RANK)
    parser.add_argument("--svd-dim", type=int, default=DICT_SVD_DIM)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l1-gate", type=float, default=0.05)
    args = parser.parse_args()

    X_raw = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    N, L, d = X_raw.shape
    X_flat = X_raw.reshape(N, L * d)

    svd = TruncatedSVD(n_components=args.svd_dim, random_state=0)
    T = svd.fit_transform(X_flat).astype(np.float32)
    feat_dim = T.shape[1]
    T_norm = float(np.linalg.norm(T, "fro"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GatedSAE(feat_dim, args.k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    T_t = torch.from_numpy(T).to(device)

    print(f"[*] BehDL L1 Gated SAE: N={N}, F={feat_dim}, K={args.k}, device={device}", flush=True)

    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        loss, stats = model.loss(T_t, l1_gate=args.l1_gate)
        loss.backward()
        opt.step()
        if ep % 500 == 0 or ep == 1:
            with torch.no_grad():
                recon, code, gate = model(T_t)
                rel_err = float(torch.norm(T_t - recon) / torch.norm(T_t))
                nnz = float((gate > 0.1).float().mean())
            print(
                f"  ep{ep:5d} loss={loss.item():.4f} rel_err={rel_err:.4f} "
                f"active={stats['active_atoms']:.1f} gate_nnz={nnz:.3f}",
                flush=True,
            )

    with torch.no_grad():
        recon, code, gate = model(T_t)
        rel_err = float(torch.norm(T_t - recon) / torch.norm(T_t))
        R_np = code.cpu().numpy().T  # (K, N)
        D_np = model.D.detach().cpu().numpy()

    torch.save(model.state_dict(), OUT / "gated_sae_l1.pt")
    np.save(OUT / "D_l1.npy", D_np)
    np.save(OUT / "R_l1.npy", R_np)
    meta = {
        "method": "GatedSAE_L1",
        "K": args.k,
        "svd_dim": feat_dim,
        "rel_err": rel_err,
        "gate_nnz_ratio": float((gate > 0.1).float().mean()),
        "active_atoms_per_seg": float((gate > 0.5).float().sum(dim=1).mean()),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[OK] rel_err={rel_err:.4f}  saved -> {OUT}", flush=True)
    print(f"     vs classic DL: see outputs/torch_dict/dict_train_meta.json", flush=True)


if __name__ == "__main__":
    main()
