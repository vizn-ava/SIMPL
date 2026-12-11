#!/usr/bin/env python3
"""Exploratory: additional baselines (MLP probe, NMF, and others) under the same compositional protocol."""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse as sp
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e2_main_table import MIN_SEG, load_llm_labels  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

L = 32


def eval_with_clf(make_clf, Xr, Y, combos, min_seg=MIN_SEG):
    f1s = []
    for (a, b), _ in combos:
        both = (Y[:, a] == 1) & (Y[:, b] == 1)
        if both.sum() < min_seg:
            continue
        test = np.where(both)[0]
        train = np.where(~both)[0]
        if Y[train, a].sum() < 10 or Y[train, b].sum() < 10:
            continue
        clf = make_clf()
        clf.fit(Xr[train], Y[train])
        pred = np.asarray(clf.predict(Xr[test]))
        f1s.append(f1_score(Y[test][:, [a, b]], pred[:, [a, b]],
                            average="macro", zero_division=0))
    return float(np.mean(f1s)), len(f1s)


def main():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    Y = load_llm_labels(N)
    pair_cnt = Counter()
    for i in range(N):
        for a, b in combinations(np.where(Y[i] == 1)[0].tolist(), 2):
            pair_cnt[(a, b)] += 1
    combos = pair_cnt.most_common()

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    emb = X.mean(1)                                        # (884,1024)

    results = {}

    f1s = []
    for sd in [0, 1, 2]:
        def mk(sd=sd):
            return MLPClassifier(hidden_layer_sizes=(256,), max_iter=400,
                                 random_state=sd, early_stopping=True)
        f1, nc = eval_with_clf(mk, emb, Y, combos)
        f1s.append(f1)
    results["MLP_probe_on_emb"] = {"mean": round(float(np.mean(f1s)), 3),
                                   "std": round(float(np.std(f1s)), 3)}
    print(f"[*] B1 MLP-probe(emb)   F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}  ({nc} 组合)",
          flush=True)

    # ---- B2: NMF(64) ----
    Xs = emb - emb.min()
    W = NMF(n_components=64, init="nndsvda", max_iter=400,
            random_state=0).fit_transform(Xs)
    f1, _ = eval_with_clf(lambda: MultiOutputClassifier(
        LogisticRegression(max_iter=1000, C=0.5)), W, Y, combos)
    results["NMF(64)"] = {"mean": round(f1, 3), "std": 0.0}
    print(f"[*] B2 NMF(64)          F1={f1:.3f}", flush=True)

    events = load_all_events()
    key2app = events.set_index("event_key")["app_name"].to_dict()
    docs = []
    for sid in range(N):
        keys = json.loads(segs.iloc[sid]["event_keys"])
        docs.append([str(key2app.get(k, "")) for k in keys])
    cv = CountVectorizer(analyzer=lambda x: x)
    bow = cv.fit_transform(docs)
    theta = LatentDirichletAllocation(n_components=32, random_state=0,
                                      max_iter=30).fit_transform(bow)
    f1, _ = eval_with_clf(lambda: MultiOutputClassifier(
        LogisticRegression(max_iter=1000, C=0.5)), theta, Y, combos)
    results["LDA(32)_app"] = {"mean": round(f1, 3), "std": 0.0}
    print(f"[*] B3 LDA(32)-app      F1={f1:.3f}", flush=True)

    R16 = torch.load(OUTPUT_ROOT / "sae_event_topk_K16384" / "R_global.pth",
                     map_location="cpu", weights_only=True).numpy().T  # (884,16384)
    R16s = sp.csr_matrix(R16)
    f1, _ = eval_with_clf(lambda: MultiOutputClassifier(
        LogisticRegression(solver="liblinear", C=0.5)), R16s, Y, combos)
    results["unsup_SAE_K16384"] = {"mean": round(f1, 3), "std": 0.0}
    print(f"[*] B4 无监督SAE(16384)  F1={f1:.3f}", flush=True)

    e2 = json.loads((OUTPUT_ROOT / "eval_fair" / "e2_main_table.json")
                    .read_text(encoding="utf-8"))["results"]
    print("\n" + "=" * 64)
    print(f"E2 完整对比表（LLM 标签，{nc} 个 held-out 组合）")
    print("=" * 64)
    order = [
        ("raw_emb + linear probe", e2["raw_emb(1024)"]),
        ("PCA(128) + linear",      e2["PCA(128)"]),
        ("经典字典(32) + linear",   e2["classic_dict(32)"]),
        ("LDA(32)-app + linear",   results["LDA(32)_app"]),
        ("NMF(64) + linear",       results["NMF(64)"]),
        ("无监督SAE(16384)+linear", results["unsup_SAE_K16384"]),
        ("MLP probe on emb ★强监督", results["MLP_probe_on_emb"]),
        ("sparse(tk16)+align",     e2["sparse(tk16)+align"]),
        ("dense+align (ours)",     e2["dense+align"]),
    ]
    for name, v in order:
        print(f"  {name:<28}{v['mean']:.3f}±{v.get('std', 0):.3f}")

    out = OUTPUT_ROOT / "eval_fair"
    (out / "e2b_baselines.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out / 'e2b_baselines.json'}")


if __name__ == "__main__":
    main()
