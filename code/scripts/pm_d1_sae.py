#!/usr/bin/env python3
"""Trains an event-level TopK SAE on the LOUO training streams (pattern-rule memory)."""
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
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from run_sae_event_pipeline import l2norm_rows, train_event_sae  # noqa: E402

OUT = OUTPUT_ROOT / "proagent" / "pm_sae_b2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--emb", default="v1", choices=["v1", "v2"],
                    help="v1=event_summary 嵌入; v2=[app]标题|摘要 嵌入")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    split = json.load(open(OUTPUT_ROOT / "proagent" / "split_b2.json", encoding="utf-8"))
    train_keys = split["train"]["event_keys"]
    print(f"[split_b2] 训练事件 {len(train_keys)}（AI {split['train']['n_ai']}）", flush=True)

    emb_file = ("event_embeddings.parquet" if args.emb == "v1"
                else "event_embeddings_v2.parquet")
    emb = pd.read_parquet(OUTPUT_ROOT / emb_file, columns=["event_key", "embedding"])
    emb = emb.set_index("event_key")
    X = np.stack(emb.loc[train_keys]["embedding"].to_numpy()).astype(np.float32)
    ev = l2norm_rows(X)
    print(f"[emb] X={ev.shape} device={dev}", flush=True)

    t0 = time.time()
    model, code, rel, act_ev = train_event_sae(
        ev, args.k, args.epochs, 4096, 1e-3, 0.04,
        seed=0, method="topk", topk=args.topk, resample_every=50, device=dev)
    print(f"[done] rel_err={rel:.4f} active/event={act_ev:.2f} 用时 {time.time()-t0:.0f}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT / "sae_state.pt")
    top_idx = np.argsort(-code, axis=1)[:, : args.topk].astype(np.int32)
    top_val = np.take_along_axis(code, top_idx, axis=1).astype(np.float32)
    np.savez_compressed(OUT / "train_codes.npz", top_idx=top_idx, top_val=top_val)
    json.dump({"k": args.k, "topk": args.topk, "epochs": args.epochs, "seed": 0,
               "rel_err": rel, "active_per_event": act_ev,
               "n_train": len(train_keys), "split": "b2", "emb_file": emb_file,
               "alive_atoms": int(((code > 1e-5).mean(0) > 1e-4).sum())},
              open(OUT / "meta.json", "w", encoding="utf-8"), indent=2)
    (OUT / "train_keys.json").write_text(json.dumps(train_keys), encoding="utf-8")
    print(f"[save] {OUT}")


if __name__ == "__main__":
    main()
