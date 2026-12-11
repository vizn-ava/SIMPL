"""Cross-checks exploratory findings over the L x K grid and tabulates the settings in which each holds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.load_events import load_all_events  # noqa: E402
from src.segment import build_segments  # noqa: E402

LIVE = ROOT / "outputs" / "torch_dict"
CMP = ROOT / "outputs" / "_compare"
OUT = []
_SEGCACHE = {}


def log_(s=""):
    OUT.append(str(s)); print(s)


def cfg_dir(L, K):
    return LIVE if (L == 32 and K == 32) else (CMP / (f"K{K}" if L == 32 else f"L{L}_K{K}"))


def seg_time(events, L):
    if L not in _SEGCACHE:
        s = build_segments(events, segment_length=L)
        s["llm_ratio"] = s["llm_ratio"].astype(float)
        _SEGCACHE[L] = s[["segment_id", "participant", "segment_local_idx", "llm_ratio", "start_time_first"]]
    return _SEGCACHE[L]


def metrics(events, L, K):
    d = cfg_dir(L, K)
    if not (d / "segment_atoms.csv").exists():
        return None
    Krank = json.load(open(d / "dict_train_meta.json", encoding="utf-8"))["R_shape"][0]
    sa = pd.read_csv(d / "segment_atoms.csv")
    st = seg_time(events, L)
    df = sa.merge(st, on=["segment_id", "participant", "segment_local_idx"], how="inner")
    df = df.sort_values(["participant", "segment_local_idx"]).reset_index(drop=True)

    obs, base = [], []
    for p, g in df.groupby("participant"):
        a = g["top1_atom"].to_numpy()
        if len(a) < 5:
            continue
        obs.append(np.mean(a[:-1] == a[1:]))
        fr = pd.Series(a).value_counts(normalize=True)
        base.append((fr ** 2).sum())
    stick = np.mean(obs) / np.mean(base)

    r1, r3 = [], []
    for p, g in df.groupby("participant"):
        x = g["llm_ratio"].to_numpy()
        if len(x) < 12 or np.std(x) < 1e-6:
            continue
        r1.append(np.corrcoef(x[:-1], x[1:])[0, 1])
        if len(x) > 3:
            r3.append(np.corrcoef(x[:-3], x[3:])[0, 1])
    ac1, ac3 = np.nanmean(r1), np.nanmean(r3)

    med = df["llm_ratio"].median()
    hi, lo = [], []
    for p, g in df.groupby("participant"):
        a = g["top1_atom"].to_numpy(); lr = g["llm_ratio"].to_numpy()
        for t in range(len(a) - 1):
            (hi if lr[t] > med else lo).append(int(a[t] != a[t + 1]))
    sw_diff = (np.mean(hi) - np.mean(lo)) if hi and lo else float("nan")

    r1acc = reid(sa, Krank)
    uniq1 = uniqueness(d)

    return dict(stick=stick, ac1=ac1, ac3=ac3, sw=sw_diff, reid=r1acc, uniq1=uniq1)


def reid(sa, K, seeds=(0, 1, 2)):
    persons = sorted(sa["participant"].unique())
    accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        gal, pro, who = [], [], []
        for p in persons:
            idx = sa.index[sa["participant"] == p].to_numpy().copy()
            if len(idx) < 4:
                continue
            rng.shuffle(idx); h = len(idx) // 2
            gal.append(hist(sa.loc[idx[:h], "top_atom_ids"], K))
            pro.append(hist(sa.loc[idx[h:], "top_atom_ids"], K)); who.append(p)
        G = np.array(gal); P = np.array(pro)
        Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        S = Pn @ Gn.T
        accs.append(np.mean(np.argmax(S, axis=1) == np.arange(len(who))))
    return np.mean(accs)


def hist(rows, K):
    v = np.zeros(K)
    for ids in rows:
        for a in str(ids).split(","):
            v[int(a)] += 1
    s = v.sum()
    return v / s if s else v


def uniqueness(d, k=1):
    u = pd.read_csv(d / "person_atom_usage.csv")
    acols = [c for c in u.columns if c.startswith("a")]
    M = u[acols].to_numpy()
    sets = [frozenset(np.argsort(-M[i])[:k]) for i in range(len(M))]
    return sum(1 for s in sets if sets.count(s) == 1) / len(M)


def main():
    events = load_all_events()
    Ls, Ks = [8, 16, 32], [32, 64, 128, 512]
    res = {}
    for L in Ls:
        for K in Ks:
            m = metrics(events, L, K)
            if m:
                res[(L, K)] = m
    names = {
        "stick": "黏性(自转移/随机, >1黏)",
        "ac1": "AI自相关lag1(>0成簇)",
        "ac3": "AI自相关lag3(长程)",
        "sw": "AI→换任务差(≈0无影响)",
        "reid": "重识别rank-1(随机~0.06)",
        "uniq1": "top-1指纹唯一率",
    }
    for key, title in names.items():
        log_(f"\n=== {title} ===")
        log_(f'{"L\\K":>6}' + "".join(f"{k:>9}" for k in Ks))
        for L in Ls:
            row = f"{L:>6}"
            for K in Ks:
                v = res.get((L, K))
                row += f"{(f'{v[key]:.2f}' if v else '-'):>9}"
            log_(row)
    (CMP / "robustness.txt").write_text("\n".join(OUT), encoding="utf-8")
    print("\n[saved]", CMP / "robustness.txt")


if __name__ == "__main__":
    main()
