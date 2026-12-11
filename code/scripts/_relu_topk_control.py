#!/usr/bin/env python3
"""Control: vanilla ReLU-SAE (l1=1e-3, the alive+dense sweet spot) with GA-SAE's
inference-only top-k applied post hoc. Answers: does dense-train/infer-sparse
alone replicate GA-SAE's sparse+alive+calibrated combination?"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sae_baseline_zoo import (  # noqa: E402
    TOPK, auc, encode_dense, eval_run, platt_acc, simplexify, soft_p_help,
    train_relu_sae, usage_stats, recon_explained,
)
import pandas as pd  # noqa: E402
from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from sae_baseline_zoo import EMB  # noqa: E402


def main():
    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    tr, te = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr.extend(x["sid"] for x in ss[:cut])
        te.extend(x["sid"] for x in ss[cut:])

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2s[sid]["label"] for sid in sids], float)
        return X, y

    X_tr, y_tr = pack(tr)
    X_te, y_te = pack(te)

    m = train_relu_sae(X_tr, 1e-3)
    for k in (None, TOPK):
        tag = "dense" if k is None else f"top{k}"
        Z_tr, _ = encode_dense(m, X_tr, topk=k)
        Z_te, R_te = encode_dense(m, X_te, topk=k)
        eval_run(f"ReLU-SAE l1=1e-3 {tag}", Z_tr, Z_te, R_te, X_te, y_tr, y_te)


if __name__ == "__main__":
    main()
