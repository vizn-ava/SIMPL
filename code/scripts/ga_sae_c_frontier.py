#!/usr/bin/env python3
"""lambda_cal sweep for SIMPL with the When-label term: codebook criteria versus offline scoring."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from sae_baseline_zoo import auc, soft_p_help  # noqa: E402
from ga_sae_v2_lab import (  # noqa: E402
    load_split, train_gasae_c, encode, recon_expl,
)
from config import OUTPUT_ROOT  # noqa: E402

OUT = OUTPUT_ROOT / "proagent" / "ga_sae_v2"


def main():
    t0 = time.time()
    (X_fit, y_fit), (X_val, y_val), (X_te, y_te), _, _ = load_split()
    print(f"fit={len(X_fit)} val={len(X_val)} test={len(X_te)}", flush=True)

    rows = []
    models = {}
    for lam in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0):
        m, q, a, b = train_gasae_c(X_fit, 64, 6, lam_cal=lam, y=y_fit)
        W_fit = encode(m, X_fit)
        W_val = encode(m, X_val)
        s_val = 1 / (1 + np.exp(-(a * (W_val @ q) + b))) if lam > 0 else \
            W_val @ soft_p_help(W_fit, y_fit)
        p_lap = soft_p_help(W_fit, y_fit)
        mix_val = W_val @ p_lap
        alive = int((W_fit.mean(0) > 1e-3).sum())
        top3 = float(np.sort(W_val, 1)[:, -3:].sum(1).mean())
        expl = recon_expl(m, X_val)
        acc_mix = float(((mix_val >= .5) == y_val).mean())
        gates = (alive == 64) and (top3 >= 0.9) and (expl >= 0.2) and (acc_mix >= 70)
        gates = (alive == 64) and (top3 >= 0.9) and (expl >= 0.2) and (acc_mix >= 0.70)
        row = {"lam": lam, "val_auc": float(auc(s_val, y_val)),
               "val_acc": float(((s_val >= .5) == y_val).mean()),
               "alive": alive, "top3": top3, "expl": expl,
               "acc_mix_val": acc_mix, "gates": bool(gates)}
        rows.append(row)
        models[lam] = (m, q, a, b)
        print(f"lam={lam:<5} val {row['val_auc']:.3f}/{row['val_acc']*100:.1f} | "
              f"alive={alive} top3={top3:.2f} expl={expl:.3f} "
              f"mixAcc={acc_mix*100:.1f} gates={'PASS' if gates else 'fail'}",
              flush=True)

    passing = [r for r in rows if r["gates"]]
    picks = []
    if passing:
        best_pass = max(passing, key=lambda r: r["val_auc"])
        picks.append(("best-gate-passing", best_pass))
    best_any = max(rows, key=lambda r: r["val_auc"])
    picks.append(("best-any", best_any))

    for tag, r in picks:
        lam = r["lam"]
        m, q, a, b = models[lam]
        W_te = encode(m, X_te)
        s_te = 1 / (1 + np.exp(-(a * (W_te @ q) + b))) if lam > 0 else \
            W_te @ soft_p_help(encode(m, X_fit), y_fit)
        t_auc = float(auc(s_te, y_te))
        t_acc = float(((s_te >= .5) == y_te).mean())
        top3_te = float(np.sort(W_te, 1)[:, -3:].sum(1).mean())
        expl_te = recon_expl(m, X_te)
        r.update({f"test_auc": t_auc, "test_acc": t_acc,
                  "test_top3": top3_te, "test_expl": expl_te, "pick": tag})
        print(f"[{tag}] lam={lam}  TEST {t_auc:.3f}/{t_acc*100:.1f} | "
              f"top3={top3_te:.2f} expl={expl_te:.3f}", flush=True)

    json.dump({"rows": rows, "elapsed": time.time() - t0},
              open(OUT / "frontier.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"saved -> {OUT/'frontier.json'} ({(time.time()-t0)/60:.1f} min)",
          flush=True)


if __name__ == "__main__":
    main()
