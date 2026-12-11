#!/usr/bin/env python3
"""lambda_cal selection for SIMPL with the When-label term on masked embeddings (validation split inside the training fold)."""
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

from sae_baseline_zoo import auc, soft_p_help  # noqa: E402
from ga_sae_v2_lab import train_gasae_c, encode, recon_expl  # noqa: E402
from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
OUT = PA / "ga_sae_v2"


def load_masked_split():
    emb = pd.read_parquet(PA / "sample_embeddings_masked.parquet").set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    fit, val, te = [], [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr_u = [x["sid"] for x in ss[:cut] if x["sid"] in emb.index]
        te += [x["sid"] for x in ss[cut:] if x["sid"] in emb.index]
        c2 = int(len(tr_u) * 0.8)
        fit += tr_u[:c2]
        val += tr_u[c2:]

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
        y = np.array([sid2s[s]["label"] for s in sids], float)
        return X, y

    return pack(fit), pack(val), pack(te)


def main():
    t0 = time.time()
    (X_fit, y_fit), (X_val, y_val), (X_te, y_te) = load_masked_split()
    print(f"masked: fit={len(X_fit)} val={len(X_val)} test={len(X_te)}",
          flush=True)

    rows, models = [], {}
    for lam in (0.1, 0.3, 0.5, 1.0):
        m, q, a, b = train_gasae_c(X_fit, 64, 6, lam_cal=lam, y=y_fit)
        W_fit, W_val = encode(m, X_fit), encode(m, X_val)
        s_val = 1 / (1 + np.exp(-(a * (W_val @ q) + b)))
        alive = int((W_fit.mean(0) > 1e-3).sum())
        top3 = float(np.sort(W_val, 1)[:, -3:].sum(1).mean())
        expl = recon_expl(m, X_val)
        mixAcc = float((((W_val @ soft_p_help(W_fit, y_fit)) >= .5) == y_val).mean())
        gates = alive == 64 and top3 >= 0.9 and expl >= 0.2 and mixAcc >= 0.70
        row = {"lam": lam, "val_auc": float(auc(s_val, y_val)),
               "val_acc": float(((s_val >= .5) == y_val).mean()),
               "alive": alive, "top3": top3, "expl": expl, "gates": bool(gates)}
        rows.append(row)
        models[lam] = (m, q, a, b)
        print(f"lam={lam:<4} val {row['val_auc']:.3f}/{row['val_acc']*100:.1f} | "
              f"alive={alive} top3={top3:.2f} expl={expl:.3f} "
              f"gates={'PASS' if gates else 'fail'}", flush=True)

    picks = []
    passing = [r for r in rows if r["gates"]]
    if passing:
        picks.append(("best-gate-passing", max(passing, key=lambda r: r["val_auc"])))
    picks.append(("best-any", max(rows, key=lambda r: r["val_auc"])))

    for tag, r in picks:
        lam = r["lam"]
        m, q, a, b = models[lam]
        W_te = encode(m, X_te)
        s = 1 / (1 + np.exp(-(a * (W_te @ q) + b)))
        r.update({"pick": tag, "test_auc": float(auc(s, y_te)),
                  "test_acc": float(((s >= .5) == y_te).mean()),
                  "test_top3": float(np.sort(W_te, 1)[:, -3:].sum(1).mean()),
                  "test_expl": recon_expl(m, X_te)})
        print(f"[{tag}] lam={lam} TEST {r['test_auc']:.3f}/{r['test_acc']*100:.1f} "
              f"top3={r['test_top3']:.2f} expl={r['test_expl']:.3f}", flush=True)

    lam_best = picks[-1][1]["lam"]
    aucs, accs = [], []
    for seed in (0, 1, 2):
        m, q, a, b = train_gasae_c(X_fit, 64, 6, lam_cal=lam_best, y=y_fit,
                                   seed=seed)
        W_te = encode(m, X_te)
        s = 1 / (1 + np.exp(-(a * (W_te @ q) + b)))
        aucs.append(float(auc(s, y_te)))
        accs.append(float(((s >= .5) == y_te).mean()))
    print(f"[seeds lam={lam_best}] AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f} "
          f"Acc={np.mean(accs)*100:.1f}±{np.std(accs)*100:.1f}", flush=True)

    json.dump({"rows": rows, "picks": [dict(r, pick=t) for t, r in picks],
               "seeds": {"lam": lam_best, "auc": aucs, "acc": accs},
               "masked_refs": {"ReLU": 0.910, "Gated": 0.910, "kNN_acc": 83.1},
               "elapsed": time.time() - t0},
              open(OUT / "masked_frontier.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"saved -> {OUT/'masked_frontier.json'} ({(time.time()-t0)/60:.1f} min)",
          flush=True)


if __name__ == "__main__":
    main()
