"""Summarizes key metrics of the current results across L."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="current", help="本次配置标签，如 L64 / L32")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    d = DICT_OUTPUT_DIR
    m = {"tag": args.tag}

    seg = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    cnt = seg.groupby("participant").size()
    m["n_segments"] = int(len(seg))
    m["n_participants"] = int(seg["participant"].nunique())
    m["seg_per_person_median"] = int(cnt.median())
    m["seg_per_person_max"] = int(cnt.max())
    m["persons_ge10seg"] = int((cnt >= 10).sum())

    meta_p = d / "dict_train_meta.json"
    if meta_p.exists():
        meta = json.load(open(meta_p, encoding="utf-8"))
        m["rel_err"] = round(float(meta.get("rel_err", float("nan"))), 4)
        m["rank_K"] = int(meta.get("rank", -1))

    def safe(path, fn, default=0):
        p = d / path
        return fn(pd.read_csv(p)) if p.exists() else default

    m["coact_pairs_ge8p"] = safe("higher_order_coactivation.csv",
                                 lambda df: int((df["n_participants"] >= 8).sum()))
    m["seq_pairs_ge6p"] = safe("higher_order_sequential.csv",
                               lambda df: int((df["n_participants"] >= 6).sum()))
    m["causal_sig_p05"] = safe("causal_directional.csv",
                               lambda df: int((df["p_value"] < 0.05).sum()))
    m["causal_max_condlift"] = safe("causal_directional.csv",
                                    lambda df: round(float(df["cond_lift"].max()), 2) if len(df) else 0)
    m["triples_ge2p"] = safe("causal_triples.csv",
                             lambda df: int((df["n_participants"] >= 2).sum()))
    m["triples_total"] = safe("causal_triples.csv", lambda df: int(len(df)))

    print(json.dumps(m, ensure_ascii=False, indent=2))
    out = args.out or (OUTPUT_ROOT / f"metrics_{args.tag}.json")
    json.dump(m, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
