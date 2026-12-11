#!/usr/bin/env python3
"""Exploratory: predictive power of atom combinations for the next event being AI use."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from e9_facet_diagnosis import tool_of  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

L = 32
TOPK = 8
MIN_N = 40


def load_all():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    keys, seg_person = [], []
    for sid in range(len(segs)):
        kk = json.loads(segs.iloc[sid]["event_keys"])
        keys += kk
        seg_person += [segs.iloc[sid]["participant"]] * len(kk)
    ev_df = load_all_events().reset_index(drop=True)
    key2row = {k: i for i, k in enumerate(ev_df["event_key"])}
    rows = np.array([key2row[k] for k in keys])
    tool = ev_df["app_name"].map(tool_of).to_numpy()[rows]
    isllm = ev_df["is_llm_event"].to_numpy()[rows].astype(int)
    summ = ev_df["event_summary"].astype(str).to_numpy()[rows]
    person = np.array(seg_person)
    act = np.load(OUTPUT_ROOT / "eval_fair" / "e11_event_atoms.npy")   # (N,8)
    return tool, isllm, summ, person, act


def bh_sig(pv, q=0.05):
    pv = np.asarray(pv)
    m = len(pv)
    order = np.argsort(pv)
    sig = np.zeros(m, bool)
    for rank, oi in enumerate(order, 1):
        if pv[oi] <= q * rank / m:
            sig[oi] = True
    return sig


def main():
    tool, isllm, summ, person, act = load_all()
    N = len(isllm)
    C = np.zeros((N, act.max() + 1), dtype=bool)
    np.put_along_axis(C, act, True, axis=1)

    def desc(k):
        m = C[:, k]
        t = Counter(tool[m]).most_common(1)[0]
        return f"[{t[0]}{t[1]/m.sum():.0%}]{summ[m][0][:30]}"

    grid = np.arange(N).reshape(-1, L)
    i1, j1 = grid[:, :-1].reshape(-1), grid[:, 1:].reshape(-1)          # (i,i+1)
    tri_a, tri_b, tri_c = (grid[:, :-2].reshape(-1), grid[:, 1:-1].reshape(-1),
                           grid[:, 2:].reshape(-1))                     # (i-1,i,i+1)

    m1 = isllm[i1] == 0
    ii, jj = i1[m1], j1[m1]
    base1 = float(isllm[jj].mean())
    r1, n1 = {}, {}
    Ci = C[ii]
    nxt = isllm[jj]
    for k in range(C.shape[1]):
        nk = int(Ci[:, k].sum())
        if nk >= MIN_N:
            n1[k], r1[k] = nk, float(nxt[Ci[:, k]].mean())
    cnt, hit, pers = Counter(), Counter(), defaultdict(set)
    for t in range(len(ii)):
        aset = sorted(act[ii[t]].tolist())
        y = nxt[t]
        p = person[ii[t]]
        for a, b in combinations(aset, 2):
            cnt[(a, b)] += 1
            if y:
                hit[(a, b)] += 1
            pers[(a, b)].add(p)
    rows1, pv_base, pv_single = [], [], []
    for pr, n in cnt.items():
        if n < MIN_N:
            continue
        a, b = pr
        if a not in r1 or b not in r1:
            continue
        rate = hit[pr] / n
        best_single = max(r1[a], r1[b])
        rows1.append((pr, n, rate, best_single, len(pers[pr])))
        pv_base.append(float(binom.sf(hit[pr] - 1, n, base1)))
        pv_single.append(float(binom.sf(hit[pr] - 1, n, best_single)))
    sigB, sigS = bh_sig(pv_base), bh_sig(pv_single)
    order = np.argsort([-r[2] for r in rows1])
    n_super = int(sigS.sum())
    print(f"[P1] 事件内组合前兆：候选 {len(rows1)}（n≥{MIN_N}），基率 {base1:.3f}")
    print(f"     vs基率显著 {int(sigB.sum())} 个；**组合增益显著（超最强单原子）{n_super} 个**")
    print(f"\n     Top-8（按 P(下一=AI)；gain=组合/最强单原子；☆=组合增益显著）")
    p1_out = []
    for oi in order[:8]:
        (a, b), n, rate, bs, np_ = rows1[oi]
        star = "☆" if sigS[oi] else (" " if not sigB[oi] else "*")
        print(f"  ({a},{b}) P={rate:.2f}({rate/base1:.1f}x) gain={rate/max(bs,1e-9):.2f} "
              f"n={n} 人={np_} {star}\n"
              f"      a:{desc(a)}\n      b:{desc(b)}", flush=True)
        p1_out.append({"atoms": [int(a), int(b)], "p_next_ai": round(rate, 3),
                       "gain_vs_best_single": round(rate / max(bs, 1e-9), 2),
                       "n": int(n), "persons": int(np_),
                       "sig_vs_single": bool(sigS[oi])})
    sup_idx = [i for i in range(len(rows1)) if sigS[i]]
    sup_idx.sort(key=lambda i: -(rows1[i][2] / max(rows1[i][3], 1e-9)))
    n_super_p3 = sum(1 for i in sup_idx if rows1[i][4] >= 3)
    print(f"\n     组合增益榜 Top-5（gain 最大且显著；超加性组合中跨>=3人的共 {n_super_p3} 个）")
    for i in sup_idx[:5]:
        (a, b), n, rate, bs, np_ = rows1[i]
        print(f"  ({a},{b}) P={rate:.2f} vs 最强单原子 {bs:.2f} -> gain={rate/bs:.2f} "
              f"n={n} 人={np_}\n      a:{desc(a)}\n      b:{desc(b)}", flush=True)
    rob_idx = [i for i in sup_idx if rows1[i][4] >= 3]
    print(f"\n     ★ 稳健超加性组合 Top-5（显著 & 跨>=3人——论文级）")
    for i in rob_idx[:5]:
        (a, b), n, rate, bs, np_ = rows1[i]
        print(f"  ({a},{b}) P={rate:.2f}({rate/base1:.1f}x) gain={rate/bs:.2f} "
              f"n={n} 人={np_}\n      a:{desc(a)}\n      b:{desc(b)}", flush=True)

    m2 = (isllm[tri_a] == 0) & (isllm[tri_b] == 0)
    aa, bb, cc = tri_a[m2], tri_b[m2], tri_c[m2]
    base2 = float(isllm[cc].mean())
    rA, rB = {}, {}
    CA, CB = C[aa], C[bb]
    y2 = isllm[cc]
    for k in range(C.shape[1]):
        na = int(CA[:, k].sum())
        nb = int(CB[:, k].sum())
        if na >= MIN_N:
            rA[k] = float(y2[CA[:, k]].mean())
        if nb >= MIN_N:
            rB[k] = float(y2[CB[:, k]].mean())
    cnt2, hit2, pers2 = Counter(), Counter(), defaultdict(set)
    for t in range(len(aa)):
        y = y2[t]
        p = person[bb[t]]
        for a in act[aa[t]]:
            for b in act[bb[t]]:
                if a == b:
                    continue
                cnt2[(a, b)] += 1
                if y:
                    hit2[(a, b)] += 1
                pers2[(a, b)].add(p)
    rows2, pv2s = [], []
    for pr, n in cnt2.items():
        if n < MIN_N:
            continue
        a, b = pr
        if a not in rA or b not in rB:
            continue
        rate = hit2[pr] / n
        bs = max(rA[a], rB[b])
        rows2.append((pr, n, rate, bs, len(pers2[pr])))
        pv2s.append(float(binom.sf(hit2[pr] - 1, n, bs)))
    sig2 = bh_sig(pv2s)
    order2 = np.argsort([-r[2] for r in rows2])
    print(f"\n[P2] 时序接力前兆（a->b 则 AI）：候选 {len(rows2)}，基率 {base2:.3f}，"
          f"接力增益显著 {int(sig2.sum())} 个")
    p2_out = []
    for oi in order2[:6]:
        (a, b), n, rate, bs, np_ = rows2[oi]
        star = "S" if sig2[oi] else " "
        print(f"  {a}->{b} P={rate:.2f}({rate/base2:.1f}x) gain={rate/max(bs,1e-9):.2f} "
              f"n={n} 人={np_} {star}\n"
              f"      前:{desc(a)}\n      后:{desc(b)}", flush=True)
        p2_out.append({"seq": [int(a), int(b)], "p_next_ai": round(rate, 3),
                       "gain": round(rate / max(bs, 1e-9), 2), "n": int(n),
                       "persons": int(np_), "sig": bool(sig2[oi])})

    print(f"\n[提前量] top-5 事件内组合的 P(AI 在未来 1/2/3 事件内)")
    i2 = grid[:, :-3].reshape(-1)
    w1 = isllm[grid[:, 1:-2].reshape(-1)]
    w2 = isllm[grid[:, 2:-1].reshape(-1)]
    w3 = isllm[grid[:, 3:].reshape(-1)]
    within = {1: w1, 2: np.maximum(w1, w2), 3: np.maximum(np.maximum(w1, w2), w3)}
    m3 = isllm[i2] == 0
    lead = []
    for oi in order[:5]:
        (a, b), *_ = rows1[oi]
        mk = C[i2, a] & C[i2, b] & m3
        if mk.sum() < 20:
            continue
        ps = {m: round(float(within[m][mk].mean()), 3) for m in (1, 2, 3)}
        lead.append({"atoms": [int(a), int(b)], **{f"within_{m}": v for m, v in ps.items()}})
        print(f"  ({a},{b}) within1={ps[1]:.2f} within2={ps[2]:.2f} within3={ps[3]:.2f}")

    out = {"base_next_ai": round(base1, 3), "P1_top": p1_out,
           "n_super_additive": n_super, "P2_top": p2_out,
           "base2": round(base2, 3), "lead_time": lead}
    (OUTPUT_ROOT / "eval_fair" / "e12_precursor_patterns.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {OUTPUT_ROOT / 'eval_fair' / 'e12_precursor_patterns.json'}")


if __name__ == "__main__":
    main()
