#!/usr/bin/env python3
"""Data for the appendix transfer table: raw-stream SIMPL (K=64/256) versus the benchmark-native K=64 under the reduced template."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_names_llm import load_28k_filtered
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from sae_baseline_zoo import auc, platt_acc, soft_p_help  # noqa: E402

D28 = OUTPUT_ROOT / "proagent" / "ga_sae_28k"
EMB6R = OUTPUT_ROOT / "proagent" / "emb6000_reduced.parquet"


@torch.no_grad()
def encode(m, X, bs=512):
    m.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([m.encode(Xt[i:i + bs], sparsify=True).numpy()
                           for i in range(0, len(Xt), bs)], 0)


def load_model(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    k = sd["D"].shape[1]
    m = GASAE(1024, k, topk=6)
    m.load_state_dict(sd)
    return m, k


def recon_expl(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    with torch.no_grad():
        W = encode(m, X)
        R = torch.tensor(W, dtype=torch.float32) @ m.D.T.cpu()
    Xn = Xt.numpy()
    Rn = F.normalize(R, dim=1, eps=1e-8).numpy()
    cos = (Xn * Rn).sum(1)
    mean_dir = Xn.mean(0)
    mean_dir /= max(np.linalg.norm(mean_dir), 1e-8)
    base = 1.0 - (Xn * mean_dir).sum(1)
    return float(1.0 - (1.0 - cos).mean() / max(base.mean(), 1e-8))


def main():
    emb = pd.read_parquet(EMB6R).set_index("sid")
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
    print(f"reduced bench: train={len(tr)} test={len(te)}")

    e28f = load_28k_filtered()
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])

    models = [
        ("28k-mined K=64 (transfer)", D28 / "gasae_28k.pt", X28),
        ("28k-mined K=256 (transfer)", D28 / "gasae_28k_k256.pt", X28),
        ("bench-native K=64 (reduced)", D28 / "gasae_6k_reduced.pt", X_tr),
    ]
    for name, path, X_alive in models:
        m, k = load_model(path)
        W_tr, W_te = encode(m, X_tr), encode(m, X_te)
        p = soft_p_help(W_tr, y_tr)
        mix_tr, mix = W_tr @ p, W_te @ p
        acc = float(((mix >= 0.5) == y_te).mean())
        pacc = platt_acc(mix_tr, y_tr, mix, y_te)
        usage = encode(m, X_alive).mean(0)
        alive = int((usage > 1e-3).sum())
        top3 = float(np.sort(W_te, 1)[:, -3:].sum(1).mean())
        ex = recon_expl(m, X_te)
        print(f"[{name}] K={k} AUC={auc(mix, y_te):.3f} Acc@0.5={acc:.1%} "
              f"Platt={pacc:.1%} alive={alive}/{k} expl={ex:.3f} top3={top3:.2f}")


if __name__ == "__main__":
    main()
