"""Splits segments into train and holdout sets by volunteer."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from src.experiments import load_experiments  # noqa: E402


def main():
    exp = load_experiments()
    split = exp.get("split", {})
    mode = split.get("mode", "global_pooled")
    segments = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")

    if mode != "holdout_participants":
        segments.assign(split="train").to_csv(
            OUTPUT_ROOT / "train_segments.csv", index=False, encoding="utf-8-sig"
        )
        print(f"global_pooled: {len(segments)} 段 → train_segments.csv")
        return

    holdout = set(split.get("holdout_participants", []))
    segments["split"] = segments["participant"].apply(
        lambda p: "holdout" if p in holdout else "train"
    )
    segments.to_csv(OUTPUT_ROOT / "segments_split.csv", index=False, encoding="utf-8-sig")
    tr = segments[segments["split"] == "train"]
    ho = segments[segments["split"] == "holdout"]
    tr.to_csv(OUTPUT_ROOT / "train_segments.csv", index=False, encoding="utf-8-sig")
    ho.to_csv(OUTPUT_ROOT / "holdout_segments.csv", index=False, encoding="utf-8-sig")
    print(f"train={len(tr)}, holdout={len(ho)} → train/holdout_segments.csv")


if __name__ == "__main__":
    main()
