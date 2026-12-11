"""Compares sparsity penalty weights for the early dictionary (code distribution and interpretability)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DICT_RANK, OUTPUT_ROOT  # noqa: E402
from train_dict import train_global_dict  # noqa: E402


def sparsity_stats(R: np.ndarray, threshold: float = 0.65) -> dict:
    K, N = R.shape
    per_seg = (R > threshold).sum(axis=0)
    per_atom = (R > threshold).sum(axis=1)
    return {
        "R_min": float(R.min()),
        "R_max": float(R.max()),
        "R_std": float(R.std()),
        "R_sum": float(R.sum()),
        "active_pairs_th": int((R > threshold).sum()),
        "seg_atoms_mean_th": float(per_seg.mean()),
        "seg_atoms_max_th": int(per_seg.max()),
        "atom_seg_max_th": int(per_atom.max()),
        "atoms_with_any_th": int((per_atom > 0).sum()),
        "top5_mean": float(
            np.sort(R, axis=0)[-5:, :].mean()
        ),
    }


def main():
    X = np.load(OUTPUT_ROOT / "T_global_flat_L64.npy")
    weights = [1.0, 10.0, 50.0, 100.0, 200.0]
    epochs = 2500
    rows = []

    for w in weights:
        print(f"\n===== sparse_weight={w} =====", flush=True)
        D, R = train_global_dict(
            X,
            rank=DICT_RANK,
            epochs=epochs,
            sparse_weight=w,
            recon_weight=4000.0,
        )
        R_np = R.numpy()
        row = {"sparse_weight": w, "epochs": epochs, **sparsity_stats(R_np)}
        rows.append(row)
        print(row, flush=True)

    df = pd.DataFrame(rows)
    out = OUTPUT_ROOT / "sparse_weight_compare.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
