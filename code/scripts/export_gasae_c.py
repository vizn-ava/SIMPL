#!/usr/bin/env python3
"""Exports SIMPL with the When-label term (lambda_cal = 0.3) as an arch-custom checkpoint, retrained on the full temporal training fold."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from sae_baseline_zoo import auc, soft_p_help  # noqa: E402
from ga_sae_v2_lab import train_gasae_c, encode, recon_expl  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
OUT = PA / "arch_zoo" / "gasae_c"
LAM = 0.3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    emb = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr, te = [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr += [x["sid"] for x in ss[:cut] if x["sid"] in emb.index]
        te += [x["sid"] for x in ss[cut:] if x["sid"] in emb.index]

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
        y = np.array([sid2s[s]["label"] for s in sids], float)
        return X, y

    X_tr, y_tr = pack(tr)
    X_te, y_te = pack(te)
    print(f"train={len(X_tr)} test={len(X_te)} lam={LAM}", flush=True)

    m, q, a, b = train_gasae_c(X_tr, 64, 6, lam_cal=LAM, y=y_tr)
    W_tr, W_te = encode(m, X_tr), encode(m, X_te)

    alive = int((W_tr.mean(0) > 1e-3).sum())
    top3 = float(np.sort(W_te, 1)[:, -3:].sum(1).mean())
    expl = recon_expl(m, X_te)
    s_te = 1 / (1 + np.exp(-(a * (W_te @ q) + b)))
    mix = W_te @ soft_p_help(W_tr, y_tr)
    print(f"gates: alive={alive} top3={top3:.3f} expl={expl:.3f}", flush=True)
    print(f"head : AUC={auc(s_te, y_te):.3f} Acc={((s_te>=.5)==y_te).mean()*100:.1f}",
          flush=True)
    print(f"mix  : AUC={auc(mix, y_te):.3f} Acc={((mix>=.5)==y_te).mean()*100:.1f}",
          flush=True)

    torch.save(m.state_dict(), OUT / "gasae.pt")
    json.dump({"n_proto": 64, "topk": 6, "model_kind": "gasae",
               "variant": "gasae_c", "lam_cal": LAM, "seed": 0,
               "train_fold": "time7030_train_full"},
              open(OUT / "meta.json", "w", encoding="utf-8"), indent=1)
    json.dump({"q": q.tolist(), "a": a, "b": b},
              open(OUT / "head.json", "w", encoding="utf-8"))
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
