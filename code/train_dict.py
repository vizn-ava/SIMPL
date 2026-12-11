"""Global single-layer dictionary learning T ~ D @ R (PyTorch); T: (F, N), D: (F, K), R: (K, N)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    DICT_LAMBDA_SPARSE,
    DICT_LR,
    DICT_OUTPUT_DIR,
    DICT_RANK,
    DICT_RECON_WEIGHT,
    DICT_SVD_DIM,
    DICT_TRAIN_EPOCHS,
    DICT_USAGE_WEIGHT,
    OUTPUT_ROOT,
)


class DictFactorization(nn.Module):

    def __init__(self, feat_dim: int, n_samples: int, rank: int, d_nonneg: bool = False):
        super().__init__()
        self.d_nonneg = d_nonneg
        self.D_raw = nn.Parameter(torch.randn(feat_dim, rank) * (1.0 / feat_dim ** 0.5))
        self.R_raw = nn.Parameter(torch.full((rank, n_samples), -2.0) + torch.randn(rank, n_samples) * 0.1)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        D = torch.sigmoid(self.D_raw) if self.d_nonneg else self.D_raw
        R = nn.functional.softplus(self.R_raw)
        return D, R, D @ R


def _svd_reduce(X: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.decomposition import TruncatedSVD

    r = min(dim, min(X.shape) - 1)
    svd = TruncatedSVD(n_components=r, random_state=0)
    Z = svd.fit_transform(X)  # (N, r)
    ev = float(svd.explained_variance_ratio_.sum())
    print(f"SVD: {X.shape[1]} → {r} 维，累计解释方差 {ev:.3f}")
    return Z.astype(np.float32), svd.components_.astype(np.float32)


def train_global_dict(
    X_flat: np.ndarray,
    rank: int = DICT_RANK,
    epochs: int = DICT_TRAIN_EPOCHS,
    lr: float = DICT_LR,
    sparse_weight: float = DICT_LAMBDA_SPARSE,
    usage_weight: float = DICT_USAGE_WEIGHT,
    recon_weight: float = DICT_RECON_WEIGHT,
    d_nonneg: bool = False,
    svd_dim: int = DICT_SVD_DIM,
    seed: int = 0,
    device: str | None = None,
) -> dict:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    X = X_flat.astype(np.float32)
    row_norm = np.linalg.norm(X, axis=1, keepdims=True)
    row_norm = np.maximum(row_norm, 1e-8)
    X = X / row_norm

    components = None
    if svd_dim and svd_dim < X.shape[1]:
        Z, components = _svd_reduce(X, svd_dim)
    else:
        Z = X

    Z_t = torch.from_numpy(Z).to(device)
    N, F = Z_t.shape
    T = Z_t.T.contiguous()  # (F, N)
    T_norm = torch.norm(T)

    model = DictFactorization(F, N, rank, d_nonneg=d_nonneg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        optimizer.zero_grad()
        D, R, recon = model()
        diff = recon - T
        recon_loss = (diff * diff).sum() / N
        sparse_loss = R.abs().mean()
        usage_loss = torch.clamp(R.max(dim=1).values, max=1.0).sum() / rank
        loss = recon_weight * recon_loss + sparse_weight * sparse_loss + usage_weight * usage_loss
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                rel = (torch.norm(diff) / (T_norm + 1e-8)).item()
                nnz = (R > 1e-3).float().mean().item()
                used = (R.max(dim=1).values > 1e-3).float().sum().item()
            print(
                f"epoch {epoch:6d} loss={loss.item():.4f} rel_err={rel:.4f} "
                f"R>1e-3占比={nnz:.3f} 使用原子数={used:.0f}/{rank} |R|1={R.abs().sum().item():.0f}"
            )

    with torch.no_grad():
        D, R, diff_recon = model()
        rel_err = (torch.norm(D @ R - T) / (T_norm + 1e-8)).item()

    return {
        "D": D.detach().cpu(),
        "R": R.detach().cpu(),          # (K, N)
        "components": components,
        "rel_err": rel_err,
        "svd_dim": int(F),
        "weights": {
            "recon": float(recon_weight),
            "sparse": float(sparse_weight),
            "usage": float(usage_weight),
            "d_nonneg": bool(d_nonneg),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUTPUT_ROOT / "T_global_flat_L64.npy")
    parser.add_argument("--rank", type=int, default=DICT_RANK)
    parser.add_argument("--epochs", type=int, default=DICT_TRAIN_EPOCHS)
    parser.add_argument("--lr", type=float, default=DICT_LR)
    parser.add_argument("--svd-dim", type=int, default=DICT_SVD_DIM)
    parser.add_argument("--sparse-weight", type=float, default=DICT_LAMBDA_SPARSE)
    parser.add_argument("--usage-weight", type=float, default=DICT_USAGE_WEIGHT)
    parser.add_argument("--recon-weight", type=float, default=DICT_RECON_WEIGHT)
    parser.add_argument("--d-nonneg", action="store_true", help="D 用 sigmoid 约束到[0,1]（对齐参考，可能退化）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DICT_OUTPUT_DIR)
    args = parser.parse_args()

    X_flat = np.load(args.input)
    print(
        f"T_flat {X_flat.shape}, rank={args.rank}, svd_dim={args.svd_dim}, "
        f"lr={args.lr}, sparse_weight={args.sparse_weight}, epochs={args.epochs}"
    )

    res = train_global_dict(
        X_flat,
        rank=args.rank,
        epochs=args.epochs,
        lr=args.lr,
        sparse_weight=args.sparse_weight,
        usage_weight=args.usage_weight,
        recon_weight=args.recon_weight,
        d_nonneg=args.d_nonneg,
        svd_dim=args.svd_dim,
        seed=args.seed,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(res["D"], args.out / "D_global.pth")
    torch.save(res["R"], args.out / "R_global.pth")
    if res["components"] is not None:
        np.save(args.out / "svd_components.npy", res["components"])

    R = res["R"]
    meta = {
        "method": "pytorch_dict_factorization_svd",
        "X_flat_shape": list(X_flat.shape),
        "svd_dim": res["svd_dim"],
        "D_shape": list(res["D"].shape),
        "R_shape": list(R.shape),
        "rel_err": res["rel_err"],
        "R_sum": float(R.sum()),
        "R_nnz_ratio": float((R > 1e-3).float().mean()),
        "rank": args.rank,
        "epochs": args.epochs,
        "lr": args.lr,
        "sparse_weight": args.sparse_weight,
        "usage_weight": args.usage_weight,
        "recon_weight": args.recon_weight,
        "d_nonneg": bool(args.d_nonneg),
        "seed": args.seed,
    }
    with open(args.out / "dict_train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(
        f"已保存 → {args.out}  rel_err={res['rel_err']:.4f}  "
        f"R.sum={float(R.sum()):.1f}  R>1e-3占比={float((R>1e-3).float().mean()):.3f}"
    )


if __name__ == "__main__":
    main()
