#!/usr/bin/env python3
"""Anticipatory-label experiment on the raw stream, with decision points placed before the LLM event."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from sae_baseline_zoo import auc, soft_p_help  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "emb28k_sum.parquet"
CK = OUTPUT_ROOT / "proagent" / "mine28k_sum" / "ckpts"
OUT = OUTPUT_ROOT / "proagent" / "anticipation"
OUT.mkdir(parents=True, exist_ok=True)

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--horizon", type=int, default=300)
_ap.add_argument("--cooldown", type=int, default=300)
_args = _ap.parse_args()

HORIZON = _args.horizon
COOLDOWN = _args.cooldown
KNN_K = 50


@torch.no_grad()
def encode(m, X, bs=512):
    m.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([m.encode(Xt[i:i + bs], sparsify=True).numpy()
                           for i in range(0, len(Xt), bs)], 0)


def load_model(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m = GASAE(1024, sd["D"].shape[1], topk=6)
    m.load_state_dict(sd)
    return m


def main():
    t0 = time.time()
    df = pd.read_parquet(EMB)
    df["t"] = [datetime.fromisoformat(str(x)) for x in df["timestamp"]]
    df["app"] = [t.split("\n")[0][5:] for t in df["embed_text"]]

    rows = []
    for user, g in df.groupby("user"):
        g = g.sort_values("t").reset_index()
        ts = g["t"].tolist()
        is_llm = g["label"].tolist()
        llm_times = [ts[i] for i in range(len(g)) if is_llm[i]]
        lt = np.array([x.timestamp() for x in llm_times])
        for i in range(len(g)):
            if is_llm[i]:
                continue
            now = ts[i].timestamp()
            fut = lt[(lt > now) & (lt <= now + HORIZON)]
            prev = lt[(lt < now) & (lt >= now - COOLDOWN)]
            rows.append({
                "idx": int(g.loc[i, "index"]), "user": user, "tsec": now,
                "y": int(len(fut) > 0), "cold": int(len(prev) == 0),
            })
    lab = pd.DataFrame(rows)
    print(f"非LLM事件 {len(lab)}  前瞻正例率 {lab['y'].mean():.1%}  "
          f"onset子集 {lab['cold'].sum()}({lab.loc[lab['cold']==1,'y'].mean():.1%} 正)",
          flush=True)

    lab = lab.sort_values(["user", "tsec"]).reset_index(drop=True)
    tr_mask = np.zeros(len(lab), bool)
    for user, g in lab.groupby("user"):
        cut = int(len(g) * 0.7)
        tr_mask[g.index[:cut]] = True
    te_mask = ~tr_mask

    X = np.stack([np.asarray(v, np.float32) for v in df["embedding"]])
    apps = df["app"].tolist()

    def idxs(mask):
        return lab.loc[mask, "idx"].to_numpy()

    i_tr, i_te = idxs(tr_mask), idxs(te_mask)
    y_tr = lab.loc[tr_mask, "y"].to_numpy().astype(float)
    y_te = lab.loc[te_mask, "y"].to_numpy().astype(float)
    cold_te = lab.loc[te_mask, "cold"].to_numpy().astype(bool)
    print(f"train={len(i_tr)}({y_tr.mean():.1%}) test={len(i_te)}({y_te.mean():.1%}) "
          f"test-onset={int(cold_te.sum())}({y_te[cold_te].mean():.1%})", flush=True)

    results = []

    def report(name, s_te):
        a_all = auc(s_te, y_te)
        a_cold = auc(s_te[cold_te], y_te[cold_te])
        row = {"name": name, "auc_all": float(a_all), "auc_onset": float(a_cold)}
        results.append(row)
        print(f"[{name:<26}] AUC(all)={a_all:.3f}  AUC(onset)={a_cold:.3f}",
              flush=True)

    # GA-SAE p_mix
    for tag, ck in (("GA-SAE 28k-sum K=256", "gasae_28ksum_k256.pt"),
                    ("GA-SAE 28k-sum K=64", "gasae_28ksum_k64.pt")):
        m = load_model(CK / ck)
        W_tr = encode(m, X[i_tr])
        W_te = encode(m, X[i_te])
        p = soft_p_help(W_tr, y_tr)
        report(tag, W_te @ p)

    # app-only prior
    app_tr = [apps[i] for i in i_tr]
    app_te = [apps[i] for i in i_te]
    pbar = y_tr.mean()
    stat = {}
    for a, y in zip(app_tr, y_tr):
        c = stat.setdefault(a, [0.0, 0.0])
        c[0] += y
        c[1] += 1
    m_lap = 5.0
    s_app = np.array([(stat.get(a, [0, 0])[0] + m_lap * pbar) /
                      (stat.get(a, [0, 0])[1] + m_lap) for a in app_te])
    report("app-only prior", s_app)

    # kNN prior
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Xtr, Xte = Xn[i_tr], Xn[i_te]
    s_knn = np.empty(len(i_te))
    for b in range(0, len(i_te), 512):
        sims = Xte[b:b + 512] @ Xtr.T
        idx = np.argpartition(-sims, KNN_K, axis=1)[:, :KNN_K]
        s_knn[b:b + 512] = y_tr[idx].mean(1)
    report(f"kNN prior (k={KNN_K})", s_knn)

    json.dump({"horizon_sec": HORIZON, "cooldown_sec": COOLDOWN,
               "n_train": len(i_tr), "n_test": len(i_te),
               "pos_rate_test": float(y_te.mean()),
               "onset_n_test": int(cold_te.sum()),
               "onset_pos_rate": float(y_te[cold_te].mean()),
               "results": results,
               "ts": time.strftime("%Y-%m-%d %H:%M")},
              open(OUT / f"results_h{HORIZON}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nsaved -> {OUT / f'results_h{HORIZON}.json'}  ({time.time()-t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
