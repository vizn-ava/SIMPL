"""Writes the top-k activated atoms per segment to segment_atoms.csv."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from src.experiments import load_experiments  # noqa: E402
from src.load_dict import load_dictionary  # noqa: E402


def main():
    exp = load_experiments()
    default_k = exp.get("activation", {}).get("top_k_per_segment", 5)

    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=default_k)
    parser.add_argument("--dict-dir", type=Path, default=DICT_OUTPUT_DIR)
    args = parser.parse_args()

    _, R = load_dictionary(args.dict_dir)
    segments = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    K, N = R.shape
    assert N == len(segments)

    rows = []
    json_map = {}
    for n in range(N):
        coef = R[:, n]
        top_idx = np.argsort(-coef)[: args.top_k]
        atom_ids = top_idx.tolist()
        coefs = coef[top_idx].tolist()
        rows.append(
            {
                "segment_id": n,
                "participant": segments.iloc[n]["participant"],
                "segment_local_idx": int(segments.iloc[n]["segment_local_idx"]),
                "top_atom_ids": ",".join(map(str, atom_ids)),
                "top_coefs": ",".join(f"{c:.4f}" for c in coefs),
                "top1_atom": int(atom_ids[0]),
            }
        )
        json_map[str(n)] = {"atoms": atom_ids, "coefs": coefs}

    out_csv = args.dict_dir / "segment_atoms.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    with open(args.dict_dir / "segment_atoms_topk.json", "w", encoding="utf-8") as f:
        json.dump(json_map, f, ensure_ascii=False, indent=2)
    print(f"已写 {out_csv} (top_k={args.top_k})")


if __name__ == "__main__":
    main()
