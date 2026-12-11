#!/usr/bin/env python3
"""Top-3 renormalized mass + Platt Acc for GA-SAE / TopK-SAE checkpoints
(same protocol as sae_baseline_zoo, for table comparability)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from src.models.gated_sae import TopKSAE  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from sae_baseline_zoo import (  # noqa: E402
    EMB, LAPLACE_M, auc, platt_acc, simplexify, soft_p_help,
)

N_PROTO, TOPK = 64, 6
CKPT = OUTPUT_ROOT / "proagent" / "ga_sae_method_ablation" / "ckpts"


def split():
    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    tr, te = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr.extend(x["sid"] for x in ss[:cut])
        te.extend(x["sid"] for x in ss[cut:])

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in sids])
        y = np.array([sid2s[sid]["label"] for sid in sids], float)
        return X, y

    return pack(tr), pack(te)


@torch.no_grad()
def enc_gasae(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([m.encode(Xt[i:i + 512], sparsify=True).numpy()
                           for i in range(0, len(Xt), 512)])


@torch.no_grad()
def enc_topk(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    out = []
    for i in range(0, len(Xt), 512):
        code = m.encode_topk(Xt[i:i + 512]).clamp_min(0)
        out.append((code / code.sum(-1, keepdim=True).clamp_min(1e-8)).numpy())
    return np.concatenate(out)


def report(name, W_tr, W_te, y_tr, y_te):
    p_help = soft_p_help(W_tr, y_tr)
    mix_tr, mix = W_tr @ p_help, W_te @ p_help
    acc = float(((mix >= 0.5).astype(int) == y_te).mean())
    top3 = float(np.sort(W_te, axis=1)[:, -3:].sum(1).mean())
    print(f"[{name}] AUC={auc(mix, y_te):.3f} Acc@0.5={acc:.1%} "
          f"Platt={platt_acc(mix_tr, y_tr, mix, y_te):.1%} top3={top3:.3f}")


def main():
    (X_tr, y_tr), (X_te, y_te) = split()

    for tag in ("GA-SAE_default", "GA-SAE_wo_divers", "GA-SAE_wo_entropy"):
        g = GASAE(feat_dim=X_tr.shape[1], n_proto=N_PROTO, topk=TOPK)
        g.load_state_dict(torch.load(CKPT / f"{tag}.pt", map_location="cpu"))
        g.eval()
        report(tag, enc_gasae(g, X_tr), enc_gasae(g, X_te), y_tr, y_te)

    t = TopKSAE(X_tr.shape[1], N_PROTO, topk=TOPK)
    t.load_state_dict(torch.load(CKPT / "TopK_SAE.pt", map_location="cpu"))
    t.eval()
    report("TopK-SAE", enc_topk(t, X_tr), enc_topk(t, X_te), y_tr, y_te)


if __name__ == "__main__":
    main()
