"""Global dictionary learning with TruncatedSVD followed by NMF (no PyTorch)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import DICT_RANK, OUTPUT_ROOT  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUTPUT_ROOT / "T_global_flat_L64.npy")
    parser.add_argument("--rank", type=int, default=DICT_RANK)
    parser.add_argument("--svd-dim", type=int, default=256, help="SVD 降维维数（≤N-1）")
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    try:
        from sklearn.decomposition import NMF, TruncatedSVD
    except ImportError:
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "-q"])
        from sklearn.decomposition import NMF, TruncatedSVD

    X = np.load(args.input).astype(np.float64)
    N, F = X.shape
    svd_dim = min(args.svd_dim, N - 1, F)
    print(f"数据 X: {X.shape}, SVD→{svd_dim}, NMF K={args.rank}", flush=True)

    Xc = X - X.mean(axis=0, keepdims=True)
    svd = TruncatedSVD(n_components=svd_dim, random_state=42)
    Z = svd.fit_transform(Xc)  # (N, svd_dim)
    print(f"SVD 完成, 解释方差比 sum={svd.explained_variance_ratio_.sum():.4f}", flush=True)

    Z_pos = Z - Z.min() + 1e-6
    nmf = NMF(n_components=args.rank, init="nndsvda", max_iter=300, random_state=42)
    W = nmf.fit_transform(Z_pos)  # (N, K)
    H = nmf.components_  # (K, svd_dim)

    recon_z = W @ H
    err_z = np.linalg.norm(Z_pos - recon_z, "fro") / (np.linalg.norm(Z_pos, "fro") + 1e-8)
    print(f"低维 NMF 重构误差: {err_z:.4f}", flush=True)

    D_full = (svd.components_.T @ H.T).astype(np.float32)  # (F, K)
    R = W.T.astype(np.float32)  # (K, N)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "D_global.npy", D_full)
    np.save(args.out / "R_global.npy", R)
    np.save(args.out / "svd_Vt.npy", svd.components_.astype(np.float32))

    meta = {
        "method": "truncated_svd + nmf",
        "X_flat_shape": [int(N), int(F)],
        "svd_dim": int(svd_dim),
        "D_shape": list(D_full.shape),
        "R_shape": list(R.shape),
        "rank": args.rank,
        "nmf_recon_err_lowdim": float(err_z),
    }
    with open(args.out / "dict_train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"已保存 → {args.out}", flush=True)


if __name__ == "__main__":
    main()
