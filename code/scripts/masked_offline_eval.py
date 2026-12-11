#!/usr/bin/env python3
"""Offline encoder comparison after AI-keyword masking."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ga_sae_method_ablation import fit_kmeans_soft, train_topk_sae  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402
from sae_baseline_zoo import (  # noqa: E402
    auc, eval_run, encode_dense, encode_gated, platt_acc, simplexify,
    soft_p_help, train_batchtopk_sae, train_gated_sae, train_jump_sae,
    train_relu_sae,
)

EMB_MASKED = OUTPUT_ROOT / "proagent" / "sample_embeddings_masked.parquet"
OUT = OUTPUT_ROOT / "proagent" / "masked_offline"
OUT.mkdir(parents=True, exist_ok=True)

UNMASKED = {
    "GA-SAE": (0.853, 76.2), "ReLU-SAE": (0.920, 78.8),
    "Gated-SAE": (0.926, 41.0), "JumpReLU-SAE": (0.906, 76.3),
    "TopK-SAE": (0.869, 76.6), "BatchTopK-SAE": (0.918, 78.4),
    "k-means": (0.894, 41.0), "GMM": (0.810, 69.2),
    "kNN prior": (0.909, 82.4), "app-only prior": (0.740, 67.9),
}


@torch.no_grad()
def encode_gasae(m, X):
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
    emb = pd.read_parquet(EMB_MASKED).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    tr, te = [], []
    for ss in by_user.values():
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
    print(f"masked: train={len(tr)} test={len(te)} pos_te={y_te.mean():.1%} "
          f"device={device}", flush=True)

    results = []

    def add(name, row):
        row["name"] = name
        results.append(row)

    m, _ = train_gasae(X_tr, n_proto=64, topk=6, epochs=300, batch_size=256,
                       lr=2e-3, seed=0, device=device)
    Z_tr, _ = encode_gasae(m, X_tr)
    Z_te, R_te = encode_gasae(m, X_te)
    add("GA-SAE", eval_run("GA-SAE (masked)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_relu_sae(X_tr, 1e-3)
    Z_tr, _ = encode_dense(m, X_tr)
    Z_te, R_te = encode_dense(m, X_te)
    add("ReLU-SAE", eval_run("ReLU-SAE 1e-3 (masked)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_gated_sae(X_tr, 0.01)
    Z_tr, _ = encode_gated(m, X_tr)
    Z_te, R_te = encode_gated(m, X_te)
    add("Gated-SAE", eval_run("Gated-SAE 1e-2 (masked)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_jump_sae(X_tr, 3e-3)
    Z_tr, _ = encode_dense(m, X_tr, jump=True)
    Z_te, R_te = encode_dense(m, X_te, jump=True)
    add("JumpReLU-SAE", eval_run("JumpReLU 3e-3 (masked)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_batchtopk_sae(X_tr)
    Z_tr, _ = encode_dense(m, X_tr, topk=6)
    Z_te, R_te = encode_dense(m, X_te, topk=6)
    add("BatchTopK-SAE", eval_run("BatchTopK k=6 (masked)", Z_tr, Z_te, R_te, X_te, y_tr, y_te))

    m = train_topk_sae(X_tr, n_proto=64, topk=6, epochs=300, seed=0, device=device)
    from ga_sae_method_ablation import encode_topk_simplex
    W_tr, _ = encode_topk_simplex(m, X_tr)
    W_te, R_te = encode_topk_simplex(m, X_te)
    add("TopK-SAE", eval_run("TopK-SAE (masked)", W_tr, W_te, R_te, X_te, y_tr, y_te))

    (W_tr, _), (W_te, R_te), _ = fit_kmeans_soft(X_tr, X_te, k=64, seed=0)
    add("k-means", eval_run("k-means soft (masked)", W_tr, W_te, R_te, X_te, y_tr, y_te))

    Xn_tr = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    Xn_te = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)
    s_knn = np.empty(len(te))
    for b in range(0, len(te), 512):
        sims = Xn_te[b:b + 512] @ Xn_tr.T
        idx = np.argpartition(-sims, 50, axis=1)[:, :50]
        s_knn[b:b + 512] = y_tr[idx].mean(1)
    acc = float(((s_knn >= 0.5) == y_te).mean())
    add("kNN prior", {"auc": float(auc(s_knn, y_te)), "acc": acc})
    print(f"  [kNN prior (masked)] AUC={auc(s_knn, y_te):.3f} Acc={acc:.1%}",
          flush=True)

    import re
    _AI = re.compile(r"gemini|chatgpt|gpt|deepseek|kimi|copilot|claude|豆包|doubao|"
                     r"文心|通义|qwen|llm|ai助手|大模型|问ai|chat\.|openai|grok|"
                     r"perplexity|元宝|讯飞|星火", re.I)
    def app_of(sid):
        return _AI.sub("[AI]", sid2s[sid]["current"].get("app_name") or "?")
    stat = {}
    for sid, y in zip(tr, y_tr):
        c = stat.setdefault(app_of(sid), [0.0, 0.0])
        c[0] += y
        c[1] += 1
    pbar = y_tr.mean()
    s_app = np.array([(stat.get(app_of(sid), [0, 0])[0] + 5 * pbar) /
                      (stat.get(app_of(sid), [0, 0])[1] + 5) for sid in te])
    acc = float(((s_app >= 0.5) == y_te).mean())
    add("app-only prior", {"auc": float(auc(s_app, y_te)), "acc": acc})
    print(f"  [app prior (masked)] AUC={auc(s_app, y_te):.3f} Acc={acc:.1%}",
          flush=True)

    print("\n==== 掩码 vs 未掩码(AUC / Acc@0.5)====")
    for r in results:
        u = UNMASKED.get(r["name"])
        d_auc = r["auc"] - u[0]
        print(f"{r['name']:<16} masked {r['auc']:.3f}/{r['acc']*100:.1f}"
              f"   unmasked {u[0]:.3f}/{u[1]:.1f}   dAUC {d_auc:+.3f}")

    json.dump({"protocol": "masked embeddings, time7030, p_mix offline",
               "results": results, "unmasked_ref": UNMASKED,
               "elapsed": time.time() - t0},
              open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    print(f"\nsaved -> {OUT/'results.json'}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
