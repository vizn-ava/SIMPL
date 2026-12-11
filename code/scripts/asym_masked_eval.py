#!/usr/bin/env python3
"""Train-clean / test-masked robustness evaluation: scorers fitted on the unmasked training fold and tested on masked inputs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ga_sae_method_ablation import (
    encode_topk_simplex, fit_kmeans_soft, train_topk_sae,
)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from sae_baseline_zoo import (  # noqa: E402
    auc, encode_dense, encode_gated, simplexify, soft_p_help,
    train_batchtopk_sae, train_gated_sae, train_jump_sae, train_relu_sae,
)

PA = OUTPUT_ROOT / "proagent"
OUT = PA / "asym_masked"
OUT.mkdir(parents=True, exist_ok=True)


def load_split():
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr, te = [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr += [x["sid"] for x in ss[:cut]]
        te += [x["sid"] for x in ss[cut:]]
    return pool, sid2s, tr, te


def pack(emb, sids, sid2s):
    X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
    y = np.array([sid2s[s]["label"] for s in sids], float)
    return X, y


@torch.no_grad()
def enc_gasae(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([m.encode(Xt[i:i + 512], sparsify=True).numpy()
                           for i in range(0, len(Xt), 512)], 0)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool, sid2s, tr, te = load_split()

    emb_clean = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")
    emb_ph = pd.read_parquet(PA / "sample_embeddings_masked.parquet").set_index("sid")
    emb_st = pd.read_parquet(PA / "emb_test_strict_masked.parquet").set_index("sid")

    tr = [s for s in tr if s in emb_clean.index]
    te = [s for s in te if s in emb_clean.index and s in emb_ph.index
          and s in emb_st.index]
    X_tr, y_tr = pack(emb_clean, tr, sid2s)
    tests = {
        "clean": pack(emb_clean, te, sid2s),
        "[AI]-placeholder": pack(emb_ph, te, sid2s),
        "strict-deleted": pack(emb_st, te, sid2s),
    }
    y_te = tests["clean"][1]
    print(f"train(clean)={len(tr)}  test={len(te)}  device={device}", flush=True)

    results = {}

    def report(name, score_fn):
        row = {}
        for cond, (X_te, _) in tests.items():
            s = score_fn(X_te)
            row[cond] = {"auc": float(auc(s, y_te)),
                         "acc": float(((s >= 0.5) == y_te).mean())}
        results[name] = row
        print(f"[{name:<14}] " + "  ".join(
            f"{c}: {row[c]['auc']:.3f}/{row[c]['acc']*100:.1f}"
            for c in tests), flush=True)

    g = GASAE(1024, 64, topk=6)
    g.load_state_dict(torch.load(PA / "ga_sae_official" / "gasae_official.pt",
                                 map_location="cpu", weights_only=True))
    g.eval()
    Wtr = enc_gasae(g, X_tr)
    p_g = soft_p_help(Wtr, y_tr)
    report("GA-SAE", lambda X: enc_gasae(g, X) @ p_g)

    # ReLU-SAE
    m_relu = train_relu_sae(X_tr, 1e-3)
    Ztr, _ = encode_dense(m_relu, X_tr)
    p_relu = soft_p_help(simplexify(Ztr), y_tr)
    report("ReLU-SAE", lambda X: simplexify(encode_dense(m_relu, X)[0]) @ p_relu)

    # Gated-SAE
    m_gate = train_gated_sae(X_tr, 0.01)
    Ztr, _ = encode_gated(m_gate, X_tr)
    p_gate = soft_p_help(simplexify(Ztr), y_tr)
    report("Gated-SAE", lambda X: simplexify(encode_gated(m_gate, X)[0]) @ p_gate)

    # JumpReLU
    m_jump = train_jump_sae(X_tr, 3e-3)
    Ztr, _ = encode_dense(m_jump, X_tr, jump=True)
    p_jump = soft_p_help(simplexify(Ztr), y_tr)
    report("JumpReLU-SAE",
           lambda X: simplexify(encode_dense(m_jump, X, jump=True)[0]) @ p_jump)

    # BatchTopK
    m_bt = train_batchtopk_sae(X_tr)
    Ztr, _ = encode_dense(m_bt, X_tr, topk=6)
    p_bt = soft_p_help(simplexify(Ztr), y_tr)
    report("BatchTopK-SAE",
           lambda X: simplexify(encode_dense(m_bt, X, topk=6)[0]) @ p_bt)

    # TopK
    m_tk = train_topk_sae(X_tr, n_proto=64, topk=6, epochs=300, seed=0,
                          device=device)
    Wtr, _ = encode_topk_simplex(m_tk, X_tr)
    p_tk = soft_p_help(Wtr, y_tr)
    report("TopK-SAE", lambda X: encode_topk_simplex(m_tk, X)[0] @ p_tk)

    (Wtr, _), _, C = fit_kmeans_soft(X_tr, X_tr[:10], k=64, seed=0)
    p_km = soft_p_help(Wtr, y_tr)

    def km_score(X):
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        z = (Xn @ C.T) / 0.2
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return (e / e.sum(1, keepdims=True)) @ p_km
    report("k-means", km_score)

    # kNN
    Xn_tr = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)

    def knn_score(X):
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        out = np.empty(len(X))
        for b in range(0, len(X), 512):
            sims = Xn[b:b + 512] @ Xn_tr.T
            idx = np.argpartition(-sims, 50, axis=1)[:, :50]
            out[b:b + 512] = y_tr[idx].mean(1)
        return out
    report("kNN prior", knn_score)

    json.dump({"protocol": "train clean / test {clean, [AI], strict}",
               "n_train": len(tr), "n_test": len(te), "results": results,
               "elapsed": time.time() - t0},
              open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nsaved -> {OUT/'results.json'}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
