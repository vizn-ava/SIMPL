"""Interpretation of early dictionary atoms: cross-volunteer coverage and top segments per atom."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from src.load_dict import load_dictionary  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dict-dir", type=Path, default=DICT_OUTPUT_DIR)
    parser.add_argument(
        "--activation-topk",
        type=int,
        default=5,
        help="尺度无关的激活定义：原子 k 进入某段 R[:,n] 的前 topk 即视为在该段激活",
    )
    parser.add_argument("--top-k", type=int, default=10, help="每原子展示的代表段数")
    args = parser.parse_args()

    D, R = load_dictionary(args.dict_dir)
    segments = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")

    F, K = D.shape
    K2, N = R.shape
    assert K == K2
    print(f"[PyTorch] D {D.shape}, R {R.shape}, 段数 N={N}")

    tk = min(args.activation_topk, K)
    seg_top_atoms = np.argsort(-R, axis=0)[:tk, :]  # (tk, N)
    active_mask = np.zeros((K, N), dtype=bool)
    for n in range(N):
        active_mask[seg_top_atoms[:, n], n] = True

    rows = []
    for k in range(K):
        active = active_mask[k, :]
        if not active.any():
            continue
        seg_idx = np.where(active)[0]
        parts = segments.iloc[seg_idx]
        coef = R[k, :]
        top = np.argsort(-coef)[: args.top_k]
        rows.append(
            {
                "atom_id": k,
                "n_segments_active": int(active.sum()),
                "n_participants": int(parts["participant"].nunique()),
                "mean_coef_active": float(coef[active].mean()),
                "max_coef": float(coef.max()),
                "top_segment_ids": ",".join(map(str, top[:5])),
            }
        )

    report = pd.DataFrame(rows).sort_values(
        ["n_participants", "n_segments_active"], ascending=False
    )
    out = args.dict_dir / f"atom_report_top{tk}.csv"
    report.to_csv(out, index=False, encoding="utf-8-sig")
    report.to_csv(args.dict_dir / "atom_report.csv", index=False, encoding="utf-8-sig")
    print(f"已写 {out}（{len(report)} 个活跃原子，激活定义=每段 top{tk}）")
    print(report.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
