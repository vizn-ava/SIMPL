#!/usr/bin/env python3
"""Encoder comparison on the summary template (rich-input variant of Table 3)."""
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
    auc, encode_dense, encode_gated, eval_run, simplexify, soft_p_help,
    train_batchtopk_sae, train_gated_sae, train_jump_sae, train_relu_sae,
)

PA = OUTPUT_ROOT / "proagent"
EMB = PA / "emb6000_sum.parquet"
CKPT_GA = PA / "mine28k_sum" / "ckpts" / "gasae_6ksum_k64.pt"
OUT = PA / "sum_template_zoo"
OUT.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def enc_gasae(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    ws, rs = [], []
    for i in range(0, len(Xt), 512):
        w = m.encode(Xt[i:i + 512], sparsify=True)
        ws.append(w.numpy())
        rs.append(m.decode(w).numpy())
    return np.concatenate(ws), np.concatenate(rs)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    print(f"sum-template: train={len(tr)} test={len(te)} device={device}",
          flush=True)

    results = []

    g = GASAE(1024, 64, topk=6)
    g.load_state_dict(torch.load(CKPT_GA, map_location="cpu", weights_only=True))
    g.eval()
    Z_tr, _ = enc_gasae(g, X_tr)
    Z_te, R_te = enc_gasae(g, X_te)
    results.append({**eval_run("GA-SAE (sum)", Z_tr, Z_te, R_te, X_te, y_tr, y_te),
                    "name": "GA-SAE"})

    m = train_relu_sae(X_tr, 1e-3)
    Z_tr, _ = encode_dense(m, X_tr)
    Z_te, R_te = encode_dense(m, X_te)
    results.append({**eval_run("ReLU-SAE (sum)", Z_tr, Z_te, R_te, X_te, y_tr, y_te),
                    "name": "ReLU-SAE"})

    m = train_gated_sae(X_tr, 0.01)
    Z_tr, _ = encode_gated(m, X_tr)
    Z_te, R_te = encode_gated(m, X_te)
    results.append({**eval_run("Gated-SAE (sum)", Z_tr, Z_te, R_te, X_te, y_tr, y_te),
                    "name": "Gated-SAE"})

    m = train_jump_sae(X_tr, 1e-3)
    Z_tr, _ = encode_dense(m, X_tr, jump=True)
    Z_te, R_te = encode_dense(m, X_te, jump=True)
    results.append({**eval_run("JumpReLU (sum)", Z_tr, Z_te, R_te, X_te, y_tr, y_te),
                    "name": "JumpReLU-SAE"})

    m = train_batchtopk_sae(X_tr)
    Z_tr, _ = encode_dense(m, X_tr, topk=6)
    Z_te, R_te = encode_dense(m, X_te, topk=6)
    results.append({**eval_run("BatchTopK (sum)", Z_tr, Z_te, R_te, X_te, y_tr, y_te),
                    "name": "BatchTopK-SAE"})

    m = train_topk_sae(X_tr, n_proto=64, topk=6, epochs=300, seed=0, device=device)
    W_tr, _ = encode_topk_simplex(m, X_tr)
    W_te, R_te = encode_topk_simplex(m, X_te)
    results.append({**eval_run("TopK-SAE (sum)", W_tr, W_te, R_te, X_te, y_tr, y_te),
                    "name": "TopK-SAE"})

    (W_tr, _), (W_te, R_te), _ = fit_kmeans_soft(X_tr, X_te, k=64, seed=0)
    results.append({**eval_run("k-means (sum)", W_tr, W_te, R_te, X_te, y_tr, y_te),
                    "name": "k-means"})

    Xn_tr = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    Xn_te = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)
    s = np.empty(len(te))
    for b in range(0, len(te), 512):
        sims = Xn_te[b:b + 512] @ Xn_tr.T
        idx = np.argpartition(-sims, 50, axis=1)[:, :50]
        s[b:b + 512] = y_tr[idx].mean(1)
    acc = float(((s >= 0.5) == y_te).mean())
    print(f"  [kNN (sum)] AUC={auc(s, y_te):.3f} Acc={acc:.1%}", flush=True)
    results.append({"name": "kNN prior", "auc": float(auc(s, y_te)), "acc": acc})

    apps = {sid: (sid2s[sid]["current"].get("app_name") or "?") for sid in tr + te}
    stat = {}
    for sid, y in zip(tr, y_tr):
        c = stat.setdefault(apps[sid], [0.0, 0.0])
        c[0] += y
        c[1] += 1
    pbar = y_tr.mean()
    s_app = np.array([(stat.get(apps[sid], [0, 0])[0] + 5 * pbar) /
                      (stat.get(apps[sid], [0, 0])[1] + 5) for sid in te])
    acc = float(((s_app >= 0.5) == y_te).mean())
    print(f"  [app prior (sum)] AUC={auc(s_app, y_te):.3f} Acc={acc:.1%}",
          flush=True)
    results.append({"name": "app-only prior", "auc": float(auc(s_app, y_te)),
                    "acc": acc})

    print("\n==== 含摘要模板排行(AUC / Acc@0.5)====")
    for r in sorted(results, key=lambda x: -x["acc"]):
        print(f"{r['name']:<16} {r['auc']:.3f} / {r['acc']*100:.1f}")

    json.dump({"results": results, "elapsed": time.time() - t0},
              open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    print(f"saved -> {OUT/'results.json'} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
