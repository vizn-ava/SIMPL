#!/usr/bin/env python3
"""Exploratory: within-event co-activation patterns of event-level SAE atoms (support, lift, binomial test, BH-FDR)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e9_facet_diagnosis import tool_of  # noqa: E402
from run_sae_event_pipeline import l2norm_rows, train_event_sae  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

L = 32


def load_event_facets():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    keys = []
    for sid in range(len(segs)):
        keys += json.loads(segs.iloc[sid]["event_keys"])
    ev_df = load_all_events().reset_index(drop=True)
    key2row = {k: i for i, k in enumerate(ev_df["event_key"])}
    rows = np.array([key2row[k] for k in keys])
    tool = ev_df["app_name"].map(tool_of).to_numpy()[rows]
    isllm = ev_df["is_llm_event"].to_numpy()[rows].astype(int)
    person = ev_df["participant"].to_numpy()[rows]
    smp = pd.read_csv(OUTPUT_ROOT / "eval_fair" / "e9_event_facets_sample.csv")
    r2d = {int(r["row"]): (str(r["domains"]).split("|")[0] if str(r["domains"]) else "")
           for _, r in smp.iterrows() if pd.notna(r["domains"])}
    dom = np.array([r2d.get(int(r), "__unlabeled__") for r in rows], dtype=object)
    return tool, isllm, dom, person


def purity(vals):
    c = Counter(vals)
    return c.most_common(1)[0][1] / max(len(vals), 1) if vals.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--min-sup", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    rng = np.random.default_rng(0)

    tool, isllm, dom, person = load_event_facets()
    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    N = X.shape[0] * L
    ev = l2norm_rows(X.reshape(N, 1024))
    print(f"[*] 事件 {N}；客观 facet 就绪（工具/AI）；领域标注事件 "
          f"{int((dom != '__unlabeled__').sum())}", flush=True)

    print(f"[*] 训练无监督事件级 TopK SAE（K={args.k}, topk={args.topk}）...", flush=True)
    _, code, rel, _ = train_event_sae(ev, args.k, args.epochs, 4096, 1e-3, 0.04,
                                      method="topk", topk=args.topk,
                                      resample_every=50, device=dev)
    print(f"    rel_err={rel:.4f}", flush=True)
    act = np.argsort(-code, axis=1)[:, :args.topk]
    C = np.zeros((N, args.k), dtype=bool)
    np.put_along_axis(C, act, True, axis=1)

    c_atom = C.sum(0)                                         # (K,)
    pair_cnt = Counter()
    for i in range(N):
        for a, b in combinations(sorted(act[i].tolist()), 2):
            pair_cnt[(a, b)] += 1
    cands = [(p, c) for p, c in pair_cnt.items() if c >= args.min_sup]
    pvals, keep = [], []
    for (a, b), c in cands:
        exp_p = (c_atom[a] / N) * (c_atom[b] / N)
        lift = c / (N * exp_p + 1e-12)
        if lift < 2.0:
            continue
        pv = float(binom.sf(c - 1, N, exp_p))
        keep.append(((a, b), c, lift))
        pvals.append(pv)
    # BH-FDR
    order = np.argsort(pvals)
    m = len(pvals)
    sig = np.zeros(m, bool)
    for rank, oi in enumerate(order, 1):
        if pvals[oi] <= 0.05 * rank / m:
            sig[oi] = True
    patterns = [keep[i] for i in range(m) if sig[i]]
    patterns.sort(key=lambda x: -x[2])
    print(f"\n[V1] 候选对(支持≥{args.min_sup}) {len(cands)} → lift≥2 {m} → "
          f"FDR 显著模式 **{len(patterns)}**", flush=True)

    def pattern_stats(plist):
        tp, lr, dp = [], [], []
        for (a, b), _, _ in plist:
            mask = C[:, a] & C[:, b]
            tp.append(purity(tool[mask]))
            lr.append(float(isllm[mask].mean()))
            dmask = mask & (dom != "__unlabeled__")
            if dmask.sum() >= 10:
                dp.append(purity(dom[dmask]))
        return (float(np.mean(tp)), float(np.mean(np.abs(np.array(lr) - isllm.mean()))),
                float(np.mean(dp)) if dp else 0.0)

    top = patterns[:200]
    tp, ldev, dp = pattern_stats(top)
    freq_atoms = np.argsort(-c_atom)[:200]
    rnd = []
    while len(rnd) < 200:
        a, b = rng.choice(freq_atoms, 2, replace=False)
        mask = C[:, a] & C[:, b]
        if mask.sum() >= 30:
            rnd.append(((int(a), int(b)), int(mask.sum()), 0.0))
    tp_r, ldev_r, dp_r = pattern_stats(rnd)
    single_tp = float(np.mean([max(purity(tool[C[:, a]]), purity(tool[C[:, b]]))
                               for (a, b), _, _ in top]))
    comp_gain = float(np.mean([purity(tool[C[:, a] & C[:, b]]) >
                               max(purity(tool[C[:, a]]), purity(tool[C[:, b]])) + 1e-9
                               for (a, b), _, _ in top]))
    base_tool = purity(tool)
    print(f"\n[V2] 模式含义（top-200 显著模式）")
    print(f"    工具纯度：模式 {tp:.3f} vs 随机对 {tp_r:.3f} vs 全局基率 {base_tool:.3f}")
    print(f"    AI 率偏离基率：模式 {ldev:.3f} vs 随机对 {ldev_r:.3f}")
    print(f"    领域纯度（有标注处）：模式 {dp:.3f} vs 随机对 {dp_r:.3f}")
    print(f"    组合增益：{comp_gain:.1%} 的模式纯度 > 其最优单原子（单原子均值 {single_tp:.3f}）")
    for (a, b), c, lf in top[:6]:
        mask = C[:, a] & C[:, b]
        t = Counter(tool[mask]).most_common(1)[0]
        print(f"      原子({a},{b}) 支持{c} lift={lf:.1f} → 主工具 {t[0]}({t[1]/mask.sum():.0%}) "
              f"AI率{isllm[mask].mean():.0%}")

    print(f"\n[V3] few-shot 下游（accuracy，5 次重复均值）", flush=True)
    P = np.stack([C[:, a] & C[:, b] for (a, b), _, _ in top], 1).astype(np.float32)
    feats = {"raw_emb": ev, "sae_code": code, "patterns(200)": P,
             "code+patterns": np.hstack([code, P])}
    tasks = {}
    big_tools = [t for t, c in Counter(tool).items() if c >= 500]
    tmask = np.isin(tool, big_tools)
    tasks["工具(客观)"] = (tmask, pd.factorize(tool[tmask])[0])
    tasks["AI(客观)"] = (np.ones(N, bool), isllm)
    dmask = dom != "__unlabeled__"
    tasks["领域(E9标注)"] = (dmask, pd.factorize(dom[dmask])[0])

    res = {}
    for tname, (mask, y) in tasks.items():
        idx_all = np.where(mask)[0]
        y = np.asarray(y)
        for n_shot in [5, 20, 50]:
            for fname, F in feats.items():
                accs = []
                for sd in range(5):
                    r = np.random.default_rng(sd)
                    tr = []
                    for c in np.unique(y):
                        cls = idx_all[y == c] if tname != "AI(客观)" else np.where(isllm == c)[0]
                        cls_local = np.where(y == c)[0]
                        pick = r.choice(cls_local, min(n_shot, len(cls_local)), replace=False)
                        tr += pick.tolist()
                    tr = np.array(tr)
                    te = np.setdiff1d(np.arange(len(y)), tr)
                    Xf = F[idx_all]
                    clf = LogisticRegression(max_iter=500, C=1.0)
                    clf.fit(Xf[tr], y[tr])
                    accs.append(float(clf.score(Xf[te], y[te])))
                res[f"{tname}|{n_shot}|{fname}"] = round(float(np.mean(accs)), 3)
        line = f"    {tname:<12}"
        for n_shot in [5, 20, 50]:
            e = res[f"{tname}|{n_shot}|raw_emb"]
            s = res[f"{tname}|{n_shot}|sae_code"]
            p = res[f"{tname}|{n_shot}|patterns(200)"]
            cp = res[f"{tname}|{n_shot}|code+patterns"]
            line += f"  n={n_shot}: emb={e:.3f} code={s:.3f} pat={p:.3f} c+p={cp:.3f} |"
        print(line, flush=True)

    out = {"V1": {"n_candidates": len(cands), "n_lift2": m, "n_significant": len(patterns)},
           "V2": {"tool_purity": {"patterns": round(tp, 3), "random": round(tp_r, 3),
                                  "base": round(base_tool, 3), "single_atom": round(single_tp, 3)},
                  "ai_dev": {"patterns": round(ldev, 3), "random": round(ldev_r, 3)},
                  "domain_purity": {"patterns": round(dp, 3), "random": round(dp_r, 3)},
                  "composition_gain_frac": round(comp_gain, 3)},
           "V3": res}
    (OUTPUT_ROOT / "eval_fair" / "e10_pattern_feasibility.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {OUTPUT_ROOT / 'eval_fair' / 'e10_pattern_feasibility.json'}")


if __name__ == "__main__":
    main()
