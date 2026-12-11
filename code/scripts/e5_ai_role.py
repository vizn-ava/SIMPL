#!/usr/bin/env python3
"""Exploratory: whether AI use concentrates at domain transitions or is spread within domains (permutation tests)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e2_main_table import load_llm_labels  # noqa: E402
from eval_composition import DOM_LIST  # noqa: E402

B = 2000


def main():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    Y = load_llm_labels(N)
    llm = segs["llm_ratio"].fillna(0.0).to_numpy(float)
    parts = segs["participant"].to_numpy()
    loc = segs["segment_local_idx"].to_numpy()

    dom_sets = [frozenset(np.where(Y[i] == 1)[0].tolist()) for i in range(N)]
    persons = sorted(set(parts.tolist()))
    order = {p: sorted([i for i in range(N) if parts[i] == p], key=lambda i: loc[i])
             for p in persons}

    rng = np.random.default_rng(0)

    trans_vals, stable_vals = [], []
    pair_llm = []
    for p in persons:
        ids = order[p]
        for t in range(1, len(ids)):
            a, b = ids[t - 1], ids[t]
            if not dom_sets[a] or not dom_sets[b]:
                continue
            is_trans = dom_sets[a] != dom_sets[b]
            v = llm[b]
            pair_llm.append((is_trans, v, p))
            (trans_vals if is_trans else stable_vals).append(v)

    obs_diff = float(np.mean(trans_vals) - np.mean(stable_vals))
    null = []
    for _ in range(B):
        sh = {}
        for p in persons:
            ids = order[p]
            v = llm[ids].copy()
            rng.shuffle(v)
            sh[p] = dict(zip(ids, v))
        tv, sv = [], []
        for p in persons:
            ids = order[p]
            for t in range(1, len(ids)):
                a, b = ids[t - 1], ids[t]
                if not dom_sets[a] or not dom_sets[b]:
                    continue
                v = sh[p][b]
                (tv if dom_sets[a] != dom_sets[b] else sv).append(v)
        null.append(np.mean(tv) - np.mean(sv))
    null = np.array(null)
    p1 = float((1 + np.sum(null >= obs_diff)) / (B + 1))
    p1_two = float((1 + np.sum(np.abs(null) >= abs(obs_diff))) / (B + 1))

    hi_thr = float(np.quantile(llm, 0.75))
    mid_between_hi, mid_between_lo = [], []
    for p in persons:
        ids = order[p]
        for t in range(1, len(ids) - 1):
            a, m, c = ids[t - 1], ids[t], ids[t + 1]
            if not dom_sets[a] or not dom_sets[c]:
                continue
            between = dom_sets[a] != dom_sets[c]
            (mid_between_hi if llm[m] > hi_thr else mid_between_lo).append(float(between))
    obs2 = float(np.mean(mid_between_hi) - np.mean(mid_between_lo))
    null2 = []
    all_llm_mid = []
    triples = []
    for p in persons:
        ids = order[p]
        for t in range(1, len(ids) - 1):
            a, m, c = ids[t - 1], ids[t], ids[t + 1]
            if not dom_sets[a] or not dom_sets[c]:
                continue
            triples.append((float(dom_sets[a] != dom_sets[c]), llm[m]))
    betw = np.array([x[0] for x in triples])
    lm = np.array([x[1] for x in triples])
    for _ in range(B):
        sh = rng.permutation(lm)
        hi = sh > hi_thr
        if hi.sum() == 0 or (~hi).sum() == 0:
            continue
        null2.append(betw[hi].mean() - betw[~hi].mean())
    null2 = np.array(null2)
    p2 = float((1 + np.sum(null2 >= obs2)) / (len(null2) + 1))

    print("=" * 64)
    print("E5：AI 的结构角色——桥接 or 嵌入？")
    print("=" * 64)
    print(f"\nT1 接缝检验（{len(trans_vals)} 个转换 / {len(stable_vals)} 个稳定对）")
    print(f"  转换处 llm_ratio = {np.mean(trans_vals):.4f}")
    print(f"  稳定处 llm_ratio = {np.mean(stable_vals):.4f}")
    print(f"  差 = {obs_diff:+.4f}   单侧p={p1:.4f}  双侧p={p1_two:.4f}")

    print(f"\nT2 居间检验（高AI阈值=llm_ratio>{hi_thr:.3f}，三元组 {len(triples)} 个）")
    print(f"  高AI段两侧领域不同比例 = {np.mean(mid_between_hi):.3f} (n={len(mid_between_hi)})")
    print(f"  低AI段两侧领域不同比例 = {np.mean(mid_between_lo):.3f} (n={len(mid_between_lo)})")
    print(f"  差 = {obs2:+.4f}   单侧p={p2:.4f}")

    bridge1 = obs_diff > 0 and p1 < 0.05
    bridge2 = obs2 > 0 and p2 < 0.05
    if bridge1 or bridge2:
        verdict = "桥接（bridging）：AI 在领域接缝处显著升高"
    elif p1_two < 0.05 and obs_diff < 0:
        verdict = "反桥接：AI 在稳定期更高（深耕型嵌入）"
    else:
        verdict = "嵌入（embedded）：AI 均匀融入领域内部，接缝处无显著升高"
    print(f"\n  结论：{verdict}")
    print("  （两种答案都是发现：桥接→接缝介入设计依据；嵌入→AI已内化为领域内工具）")

    out = OUTPUT_ROOT / "eval_fair"
    (out / "e5_ai_role.json").write_text(json.dumps({
        "T1": {"trans_mean": float(np.mean(trans_vals)),
               "stable_mean": float(np.mean(stable_vals)),
               "diff": obs_diff, "p_one": p1, "p_two": p1_two,
               "n_trans": len(trans_vals), "n_stable": len(stable_vals)},
        "T2": {"hi_between": float(np.mean(mid_between_hi)),
               "lo_between": float(np.mean(mid_between_lo)),
               "diff": obs2, "p_one": p2, "hi_thr": hi_thr},
        "verdict": verdict,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out / 'e5_ai_role.json'}")


if __name__ == "__main__":
    main()
