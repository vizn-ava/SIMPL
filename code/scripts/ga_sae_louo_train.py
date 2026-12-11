#!/usr/bin/env python3
"""LOUO retraining: retrains SIMPL without --exclude-user and writes the result to --out-dir."""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import train_gasae  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-user", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-proto", type=int, default=64)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    train_sids = [s["sid"] for s in pool
                  if s["user"] != args.exclude_user and s["sid"] in emb.index]
    n_excl = sum(1 for s in pool if s["user"] == args.exclude_user)
    assert n_excl > 0, f"用户 {args.exclude_user} 不存在"
    print(f"exclude={args.exclude_user}({n_excl}) train={len(train_sids)}")

    X_tr = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in train_sids])
    model, meta = train_gasae(
        X_tr, n_proto=args.n_proto, topk=args.topk, epochs=args.epochs,
        batch_size=256, lr=2e-3, seed=0,
    )
    meta["louo_user"] = args.exclude_user
    meta["model_kind"] = "gasae"
    print("final:", meta["final"])
    torch.save(model.state_dict(), out_dir / "gasae.pt")
    json.dump(meta, open(out_dir / "meta.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"写入 {out_dir} 耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
