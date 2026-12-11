#!/usr/bin/env python3
"""Fills the strict-masked table: SIMPL ablations, GMM, and the lambda_cal = 0.3 hybrid channel."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ga_sae_method_ablation import fit_kmeans_soft  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import train_gasae  # noqa: E402
from sae_baseline_zoo import eval_run  # noqa: E402
from ga_sae_v2_lab import train_gasae_c, encode as encode_gac  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_strict.parquet"
OUT = OUTPUT_ROOT / "proagent" / "sae_zoo_v2"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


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
    rows = []

    def run_gasae(tag, **kw):
        m, _ = train_gasae(X_tr, n_proto=64, topk=6, epochs=300, batch_size=256,
                           lr=2e-3, seed=0, device=DEV, **kw)
        W_tr = encode_gac(m, X_tr)
        W_te = encode_gac(m, X_te)
        with torch.no_grad():
            R_te = (torch.tensor(W_te) @ m.D.T.cpu()).numpy()
        rows.append(eval_run(tag, W_tr, W_te, R_te, X_te, y_tr, y_te))
        rows[-1]["tag"] = tag

    run_gasae("GA-SAE w/o diversity (strict)", divers_w=0.0)
    run_gasae("GA-SAE w/o entropy (strict)", entropy_w=0.0)

    # GMM
    from sklearn.mixture import GaussianMixture
    Xn_tr = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    Xn_te = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)
    gm = GaussianMixture(64, covariance_type="diag", random_state=0,
                         max_iter=200).fit(Xn_tr)
    W_tr = gm.predict_proba(Xn_tr)
    W_te = gm.predict_proba(Xn_te)
    R_te = W_te @ gm.means_
    rows.append(eval_run("GMM diag (strict)", W_tr, W_te, R_te, X_te, y_tr, y_te))
    rows[-1]["tag"] = "GMM"

    mc, q, a, b = train_gasae_c(X_tr, 64, 6, lam_cal=0.3, y=y_tr)
    Wc_tr, Wc_te = encode_gac(mc, X_tr), encode_gac(mc, X_te)
    with torch.no_grad():
        Rc_te = (torch.tensor(Wc_te) @ mc.D.T.cpu()).numpy()
    rows.append(eval_run("GA-SAE-C lam=0.3 mix (strict)", Wc_tr, Wc_te, Rc_te,
                         X_te, y_tr, y_te))
    rows[-1]["tag"] = "GA-SAE-C lam0.3 mix"

    json.dump({"rows": rows, "elapsed": time.time() - t0},
              open(OUT / "fill.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    print(f"ZOO_V2_FILL_DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
