#!/usr/bin/env python3
"""Hyper-parameter sweep for SIMPL with selection by validation AUC inside the training fold."""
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

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import train_gasae  # noqa: E402
from sae_baseline_zoo import auc, soft_p_help  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
OUT = OUTPUT_ROOT / "proagent" / "ga_sweep_fair"
OUT.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def encode(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([m.encode(Xt[i:i + 512], sparsify=True).numpy()
                           for i in range(0, len(Xt), 512)], 0)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = pd.read_parquet(EMB).set_index("sid")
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

    X_fit, y_fit = pack(fit)
    X_val, y_val = pack(val)
    X_te, y_te = pack(te)
    print(f"fit={len(fit)} val={len(val)} test={len(te)} device={device}",
          flush=True)

    grid = [
        dict(n_steps=6, eta=1.0, topk=6, divers_w=0.05),
        dict(n_steps=4, eta=1.0, topk=6, divers_w=0.05),
        dict(n_steps=10, eta=1.0, topk=6, divers_w=0.05),
        dict(n_steps=6, eta=0.5, topk=6, divers_w=0.05),
        dict(n_steps=6, eta=2.0, topk=6, divers_w=0.05),
        dict(n_steps=6, eta=1.0, topk=4, divers_w=0.05),
        dict(n_steps=6, eta=1.0, topk=8, divers_w=0.05),
        dict(n_steps=6, eta=1.0, topk=6, divers_w=0.02),
        dict(n_steps=6, eta=1.0, topk=6, divers_w=0.10),
        dict(n_steps=10, eta=2.0, topk=8, divers_w=0.05),
    ]
    rows = []
    for cfg in grid:
        m, _ = train_gasae(X_fit, n_proto=64, epochs=300, batch_size=256,
                           lr=2e-3, seed=0, device=device,
                           entropy_w=0.001, **{k: v for k, v in cfg.items()
                                               if k != "topk"})
        m.topk = cfg["topk"]
        W_fit = encode(m, X_fit)
        p = soft_p_help(W_fit, y_fit)
        v_auc = float(auc(encode(m, X_val) @ p, y_val))
        alive = int((W_fit.mean(0) > 1e-3).sum())
        rows.append({**cfg, "val_auc": v_auc, "alive": alive})
        print(f"cfg={cfg}  val_AUC={v_auc:.3f} alive={alive}", flush=True)

    best = max(rows, key=lambda r: r["val_auc"])
    print(f"\nbest by val: {best}", flush=True)

    X_tr = np.concatenate([X_fit, X_val])
    y_tr = np.concatenate([y_fit, y_val])
    m, _ = train_gasae(X_tr, n_proto=64, epochs=300, batch_size=256, lr=2e-3,
                       seed=0, device=device, entropy_w=0.001,
                       n_steps=best["n_steps"], eta=best["eta"],
                       divers_w=best["divers_w"])
    m.topk = best["topk"]
    W_tr = encode(m, X_tr)
    p = soft_p_help(W_tr, y_tr)
    W_te = encode(m, X_te)
    mix = W_te @ p
    t_auc = float(auc(mix, y_te))
    t_acc = float(((mix >= 0.5) == y_te).mean())
    alive = int((W_tr.mean(0) > 1e-3).sum())
    top3 = float(np.sort(W_te, 1)[:, -3:].sum(1).mean())
    print(f"\n[GA-SAE swept] test AUC={t_auc:.3f} Acc@0.5={t_acc:.1%} "
          f"alive={alive}/64 top3={top3:.2f}  (默认配置对照: 0.853/76.2)",
          flush=True)

    json.dump({"grid": rows, "best": best,
               "test": {"auc": t_auc, "acc": t_acc, "alive": alive,
                        "top3": top3},
               "elapsed": time.time() - t0},
              open(OUT / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"saved -> {OUT/'results.json'} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
