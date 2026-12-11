#!/usr/bin/env python3
"""Early pipeline stages P2-P6: split, activation, mining, labeling, visualization."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]):
    print(">>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--sparse-weight", type=float, default=50.0)
    parser.add_argument("--recon-weight", type=float, default=4000.0)
    args = parser.parse_args()
    py = sys.executable

    run([py, "scripts/split_segments.py"])
    if args.retrain:
        run(
            [
                py,
                "train_dict.py",
                "--epochs",
                str(args.epochs),
                "--sparse-weight",
                str(args.sparse_weight),
                "--recon-weight",
                str(args.recon_weight),
            ]
        )
    run([py, "scripts/analyze_atoms.py"])
    run([py, "scripts/export_segment_atoms.py"])
    run([py, "scripts/mine_patterns.py"])
    if not args.skip_llm:
        run([py, "scripts/label_atoms_llm.py"])
    run([py, "scripts/visualize_results.py"])
    print("mining pipeline done.", flush=True)


if __name__ == "__main__":
    main()
