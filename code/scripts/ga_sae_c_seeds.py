#!/usr/bin/env python3
"""Seed robustness of SIMPL with the When-label term: lambda_cal in {0.3, 1.0} x seeds {0, 1, 2}."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from sae_baseline_zoo import auc  # noqa: E402
from ga_sae_v2_lab import load_split, train_gasae_c, encode, recon_expl  # noqa: E402
from config import OUTPUT_ROOT  # noqa: E402

OUT = OUTPUT_ROOT / "proagent" / "ga_sae_v2"


def main():
    t0 = time.time()
    (X_fit, y_fit), (X_val, y_val), (X_te, y_te), _, _ = load_split()
    res = {}
    for lam in (0.3, 1.0):
        aucs, accs, top3s, expls, alives = [], [], [], [], []
        for seed in (0, 1, 2):
            m, q, a, b = train_gasae_c(X_fit, 64, 6, lam_cal=lam, y=y_fit,
                                       seed=seed)
            W_te = encode(m, X_te)
            s = 1 / (1 + np.exp(-(a * (W_te @ q) + b)))
            aucs.append(float(auc(s, y_te)))
            accs.append(float(((s >= .5) == y_te).mean()))
            top3s.append(float(np.sort(W_te, 1)[:, -3:].sum(1).mean()))
            expls.append(recon_expl(m, X_te))
            alives.append(int((encode(m, X_fit).mean(0) > 1e-3).sum()))
        res[str(lam)] = {"auc": aucs, "acc": accs, "top3": top3s,
                         "expl": expls, "alive": alives}
        print(f"lam={lam}: AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f} "
              f"Acc={np.mean(accs)*100:.1f}±{np.std(accs)*100:.1f} "
              f"top3={np.mean(top3s):.3f}±{np.std(top3s):.3f} "
              f"expl={np.mean(expls):.3f} alive={alives}", flush=True)
    json.dump(res, open(OUT / "seeds.json", "w", encoding="utf-8"), indent=1)
    print(f"saved -> {OUT/'seeds.json'} ({(time.time()-t0)/60:.1f} min)",
          flush=True)


if __name__ == "__main__":
    main()
