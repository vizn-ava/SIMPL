#!/usr/bin/env python3
"""Additions to the strict-masked comparison: JumpReLU re-sweep, three seeds of SIMPL with the When-label term, and the lambda_cal = 0.3 point."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ga_sae_method_ablation import fit_kmeans_soft
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from sae_baseline_zoo import auc, eval_run, encode_dense, train_jump_sae  # noqa: E402
from ga_sae_v2_lab import train_gasae_c, encode as encode_gac, recon_expl  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_strict.parquet"
OUT = OUTPUT_ROOT / "proagent" / "sae_zoo_v2"


def main():
    t0 = time.time()
    emb = pd.read_parquet(EMB).set_index("sid")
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
    out = {"jump_resweep": [], "gasae_c_seeds": {}, "gasae_c_gate": {}}

    print("=== JumpReLU strict resweep ===", flush=True)
    for l0 in (1e-4, 3e-4, 1e-3):
        m = train_jump_sae(X_tr, l0)
        Z_tr, _ = encode_dense(m, X_tr, jump=True)
        Z_te, R_te = encode_dense(m, X_te, jump=True)
        out["jump_resweep"].append(
            eval_run(f"JumpReLU l0={l0:g} (strict)", Z_tr, Z_te, R_te, X_te,
                     y_tr, y_te, {"knob": l0}))

    print("=== SIMPL lambda_cal=1.0 seeds ===", flush=True)
    aucs, accs = [], []
    for seed in (0, 1, 2):
        m, q, a, b = train_gasae_c(X_tr, 64, 6, lam_cal=1.0, y=y_tr, seed=seed)
        W_te = encode_gac(m, X_te)
        s = 1 / (1 + np.exp(-(a * (W_te @ q) + b)))
        aucs.append(float(auc(s, y_te)))
        accs.append(float(((s >= .5) == y_te).mean()))
        print(f"  seed{seed}: {aucs[-1]:.3f}/{accs[-1]*100:.1f}", flush=True)
    out["gasae_c_seeds"] = {"auc": aucs, "acc": accs,
                            "auc_mean": float(np.mean(aucs)),
                            "auc_std": float(np.std(aucs)),
                            "acc_mean": float(np.mean(accs)),
                            "acc_std": float(np.std(accs))}
    print(f"  mean AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f} "
          f"Acc={np.mean(accs)*100:.1f}±{np.std(accs)*100:.1f}", flush=True)

    print("=== SIMPL lambda_cal=0.3 (gate point) ===", flush=True)
    m, q, a, b = train_gasae_c(X_tr, 64, 6, lam_cal=0.3, y=y_tr)
    W_tr, W_te = encode_gac(m, X_tr), encode_gac(m, X_te)
    s = 1 / (1 + np.exp(-(a * (W_te @ q) + b)))
    out["gasae_c_gate"] = {
        "lam": 0.3,
        "auc": float(auc(s, y_te)),
        "acc": float(((s >= .5) == y_te).mean()),
        "alive": int((W_tr.mean(0) > 1e-3).sum()),
        "top3": float(np.sort(W_te, 1)[:, -3:].sum(1).mean()),
        "expl": recon_expl(m, X_te)}
    print(f"  lam=0.3: AUC={out['gasae_c_gate']['auc']:.3f} "
          f"Acc={out['gasae_c_gate']['acc']*100:.1f} "
          f"alive={out['gasae_c_gate']['alive']} "
          f"top3={out['gasae_c_gate']['top3']:.2f} "
          f"expl={out['gasae_c_gate']['expl']:.3f}", flush=True)

    json.dump(out, open(OUT / "extra.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    print(f"ZOO_V2_EXTRA_DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
