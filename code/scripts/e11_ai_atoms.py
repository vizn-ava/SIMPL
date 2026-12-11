#!/usr/bin/env python3
"""Exploratory: atoms with a high concurrent AI rate, and atoms that precede AI use."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e9_facet_diagnosis import tool_of  # noqa: E402
from run_sae_event_pipeline import l2norm_rows, train_event_sae  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

L = 32


def load_facets_with_text():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    keys = []
    for sid in range(len(segs)):
        keys += json.loads(segs.iloc[sid]["event_keys"])
    ev_df = load_all_events().reset_index(drop=True)
    key2row = {k: i for i, k in enumerate(ev_df["event_key"])}
    rows = np.array([key2row[k] for k in keys])
    tool = ev_df["app_name"].map(tool_of).to_numpy()[rows]
    isllm = ev_df["is_llm_event"].to_numpy()[rows].astype(int)
    summ = ev_df["event_summary"].astype(str).to_numpy()[rows]
    return tool, isllm, summ


def bh_sig(pvals, q=0.05):
    m = len(pvals)
    order = np.argsort(pvals)
    sig = np.zeros(m, bool)
    for rank, oi in enumerate(order, 1):
        if pvals[oi] <= q * rank / m:
            sig[oi] = True
    return sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    tool, isllm, summ = load_facets_with_text()
    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    N = X.shape[0] * L
    ev = l2norm_rows(X.reshape(N, 1024))
    base_ai = float(isllm.mean())
    print(f"[*] 事件 {N}，AI 基率 {base_ai:.3f}", flush=True)

    print(f"[*] 训练无监督事件级 TopK SAE（K={args.k}, topk={args.topk}, seed=0）...", flush=True)
    _, code, rel, _ = train_event_sae(ev, args.k, args.epochs, 4096, 1e-3, 0.04,
                                      method="topk", topk=args.topk,
                                      resample_every=50, device=dev)
    act = np.argsort(-code, axis=1)[:, :args.topk]
    C = np.zeros((N, args.k), dtype=bool)
    np.put_along_axis(C, act, True, axis=1)
    np.save(OUTPUT_ROOT / "eval_fair" / "e11_event_atoms.npy", act)

    def describe(k, mask):
        t = Counter(tool[mask]).most_common(1)[0]
        exs = [s[:42] for s in summ[mask][:2]]
        return f"工具{t[0]}({t[1]/mask.sum():.0%}) 例:{' / '.join(exs)}"

    sup = C.sum(0)
    cand = np.where(sup >= 100)[0]
    rates = np.array([isllm[C[:, k]].mean() for k in cand])
    pv = np.array([float(binom.sf(int(rates[i] * sup[cand[i]]) - 1, int(sup[cand[i]]), base_ai))
                   for i in range(len(cand))])
    sig = bh_sig(pv)
    order = np.argsort(-rates)
    print(f"\n[Q1] 并发 AI 率 Top-10（支持≥100，基率 {base_ai:.2f}，FDR 标记*）")
    q1 = []
    for oi in order[:10]:
        k = int(cand[oi])
        mark = "*" if sig[oi] else " "
        print(f"  原子{k:<5} AI率={rates[oi]:.2f}({rates[oi]/base_ai:.1f}x){mark} "
              f"支持{int(sup[k]):<5} {describe(k, C[:, k])}", flush=True)
        q1.append({"atom": k, "ai_rate": round(float(rates[oi]), 3),
                   "support": int(sup[k]), "sig": bool(sig[oi])})

    i_idx = np.arange(N).reshape(-1, L)[:, :-1].reshape(-1)
    j_idx = np.arange(N).reshape(-1, L)[:, 1:].reshape(-1)
    cur_nonai = isllm[i_idx] == 0
    ii, jj = i_idx[cur_nonai], j_idx[cur_nonai]
    base_next = float(isllm[jj].mean())
    print(f"\n[Q2] 前兆分析：非AI→下一事件 的基率 = {base_next:.3f}（对 {len(ii)} 对）")

    tool_base = {}
    for t in set(tool):
        m = tool[ii] == t
        if m.sum() >= 200:
            tool_base[t] = float(isllm[jj[m]].mean())
    tb_str = {t: round(v, 3) for t, v in sorted(tool_base.items(), key=lambda x: -x[1])}
    print(f"    工具级前兆基线：{tb_str}")

    Ci = C[ii]                                   # (n_pairs, K)
    nxt = isllm[jj]
    n_k = Ci.sum(0)
    cand2 = np.where(n_k >= 80)[0]
    rate2 = np.array([nxt[Ci[:, k]].mean() for k in cand2])
    pv2 = np.array([float(binom.sf(int(rate2[i] * n_k[cand2[i]]) - 1,
                                   int(n_k[cand2[i]]), base_next))
                    for i in range(len(cand2))])
    sig2 = bh_sig(pv2)
    order2 = np.argsort(-rate2)
    print(f"\n    前兆原子 Top-10（当前非AI & 支持≥80 对，FDR 标记*；括号=其主工具的前兆基线）")
    q2 = []
    for oi in order2[:10]:
        k = int(cand2[oi])
        mask_pairs = Ci[:, k]
        mt = Counter(tool[ii[mask_pairs]]).most_common(1)[0][0]
        tb = tool_base.get(mt, base_next)
        mark = "*" if sig2[oi] else " "
        print(f"  原子{k:<5} P(下一=AI)={rate2[oi]:.2f}({rate2[oi]/base_next:.1f}x基率, "
              f"{rate2[oi]/max(tb,1e-9):.1f}x其工具基线{tb:.2f}){mark} "
              f"n={int(n_k[k]):<4} {describe(k, C[:, k])}", flush=True)
        q2.append({"atom": k, "p_next_ai": round(float(rate2[oi]), 3),
                   "n_pairs": int(n_k[k]), "tool_baseline": round(float(tb), 3),
                   "sig": bool(sig2[oi])})

    n_sig_precursor = int(sig2.sum())
    beyond_tool = sum(1 for r in q2 if r["p_next_ai"] > r["tool_baseline"] * 1.5)
    print(f"\n    FDR 显著前兆原子共 {n_sig_precursor} 个；Top-10 中 {beyond_tool} 个超越其工具基线 1.5x")

    out = {"base_ai": round(base_ai, 3), "base_next_ai_given_nonai": round(base_next, 3),
           "tool_precursor_baseline": tb_str, "Q1_top": q1, "Q2_top": q2,
           "n_sig_precursor_atoms": n_sig_precursor}
    (OUTPUT_ROOT / "eval_fair" / "e11_ai_atoms.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {OUTPUT_ROOT / 'eval_fair' / 'e11_ai_atoms.json'}")


if __name__ == "__main__":
    main()
