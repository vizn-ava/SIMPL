#!/usr/bin/env python3
"""Raw-stream K scan and two-level hierarchy (offline, no API calls)."""
from __future__ import annotations

import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402

EMB28 = OUTPUT_ROOT / "proagent" / "emb28k_raw.parquet"
EMB6K = OUTPUT_ROOT / "proagent" / "emb6000_reduced.parquet"
OUT = OUTPUT_ROOT / "proagent" / "ga_sae_28k"
TOPK, EPOCHS, LAPLACE_M, SEED = 6, 300, 5.0, 0


def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = int(labels.sum()), len(labels) - int(labels.sum())
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


@torch.no_grad()
def encode(model, X, bs=512):
    model.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    ws = []
    for i in range(0, len(Xt), bs):
        ws.append(model.encode(Xt[i:i + bs], sparsify=True).numpy())
    return np.concatenate(ws, 0)


def usage_stats(W):
    usage = W.mean(0)
    un = usage / max(usage.sum(), 1e-8)
    return int((usage > 1e-3).sum()), float(-(un * np.log(un + 1e-12)).sum())


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    e28 = pd.read_parquet(EMB28)
    e6k = pd.read_parquet(EMB6K).set_index("sid")
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}

    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr_sids, te_sids, cutoffs = [], [], {}
    for u, ss in by.items():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        tr_sids += [x["sid"] for x in ss[:k]]
        te_sids += [x["sid"] for x in ss[k:]]
        if k < len(ss):
            cutoffs[u] = ss[k]["timestamp"]
    mask = [(cutoffs.get(r.user) is None or str(r.timestamp) < str(cutoffs[r.user]))
            for r in e28.itertuples()]
    e28f = e28.loc[mask].reset_index(drop=True)
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    print(f"28k filtered {len(e28f)}  device={device}")

    def pack(sids):
        X = np.stack([np.asarray(e6k.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2[sid]["label"] for sid in sids], float)
        return X, y

    Xb_tr, yb_tr = pack(tr_sids)
    Xb_te, yb_te = pack(te_sids)

    results = {"k_sweep": [], "hierarchy": {}}
    models = {}

    for K in (64, 128, 256):
        print(f"\n=== 28k GA-SAE K={K} ===")
        m, meta = train_gasae(X28, n_proto=K, topk=TOPK, epochs=EPOCHS,
                              batch_size=256, lr=2e-3, seed=SEED, device=device)
        models[K] = m
        W28 = encode(m, X28)
        alive, H = usage_stats(W28)
        Wb_tr = encode(m, Xb_tr)
        supp = Wb_tr.sum(0) + 1e-8
        pos = (Wb_tr * yb_tr[:, None]).sum(0)
        pbar = float(yb_tr.mean())
        ph = (pos + LAPLACE_M * pbar) / (supp + LAPLACE_M)
        mix = encode(m, Xb_te) @ ph
        a = auc(mix, yb_te)
        acc = float(((mix >= 0.5) == yb_te).mean())
        row = {"K": K, "alive": alive, "aliveratio": alive / K, "usageH": H,
               "expl_raw": float(meta["final"]["explained_var"]),
               "bench_auc": a, "bench_acc": acc}
        results["k_sweep"].append(row)
        print(f"K={K}: alive={alive}/{K}  H={H:.2f}  expl={row['expl_raw']:.3f}  "
              f"transfer AUC={a:.3f} Acc={acc:.1%}")

    print("\n=== hierarchy: coarse K=16 over fine K=128 ===")
    m16, meta16 = train_gasae(X28, n_proto=16, topk=3, epochs=EPOCHS,
                              batch_size=256, lr=2e-3, seed=SEED, device=device)
    m128 = models[128]
    with torch.no_grad():
        D_fine = m128.D.detach().cpu()          # (1024, 128)
        atoms = F.normalize(D_fine.T, dim=1)     # (128, 1024)
        Wpar = m16.encode(atoms, sparsify=True).numpy()  # (128, 16)
    parent = Wpar.argmax(1)
    par_conc = float(Wpar.max(1).mean())
    W128_28 = encode(m128, X28)
    fine_usage = W128_28.mean(0)

    texts = e28f["embed_text"].tolist()
    tree = {}
    for c in range(16):
        kids = [j for j in range(128) if parent[j] == c]
        kids.sort(key=lambda j: -fine_usage[j])
        kid_info = []
        for j in kids[:4]:
            order = np.argsort(-W128_28[:, j])[:3]
            wins = []
            for ii in order:
                for line in texts[ii].split("\n"):
                    if line.startswith("Window:"):
                        wins.append(line[8:60])
                        break
            kid_info.append({"fine_id": int(j), "usage": float(fine_usage[j]),
                             "top_windows": wins})
        tree[c] = {"n_children": len(kids), "children_preview": kid_info}
    alive16, H16 = usage_stats(encode(m16, X28))
    results["hierarchy"] = {
        "coarse_K": 16, "fine_K": 128,
        "coarse_alive": alive16, "coarse_usageH": H16,
        "parent_concentration": par_conc,
        "children_per_coarse": dict(Counter(int(p) for p in parent)),
        "tree_preview": tree,
    }
    print(f"coarse alive={alive16}/16 H={H16:.2f} | 细->粗父归属集中度 {par_conc:.2f}")
    print("children per coarse:", dict(Counter(int(p) for p in parent)))
    for c in list(tree)[:5]:
        info = tree[c]
        if not info["children_preview"]:
            continue
        print(f"\n主题#{c} ({info['n_children']} 个细模式)")
        for kid in info["children_preview"][:2]:
            print(f"  细#{kid['fine_id']} usage={kid['usage']:.4f} | " +
                  " / ".join(kid["top_windows"][:2]))

    json.dump(results, open(OUT / "scale_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    print(f"\n写入 {OUT/'scale_results.json'} 耗时 {time.time()-t0:.0f}s")
    print("SCALE_DONE")


if __name__ == "__main__":
    main()
