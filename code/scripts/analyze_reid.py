"""Exploratory behavioral re-identification: per-person gallery/probe split with nearest-neighbor matching."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LIVE = ROOT / "outputs" / "torch_dict"
CMP = ROOT / "outputs" / "_compare"
OUT = []


def log_(s=""):
    OUT.append(str(s)); print(s)


def cfg_dir(tag):
    if tag == "K32":
        return LIVE
    return CMP / tag


def load_seg(tag):
    d = cfg_dir(tag)
    sa = pd.read_csv(d / "segment_atoms.csv")
    K = int(json_rank(d))
    return sa, K


def json_rank(d):
    import json
    return json.load(open(d / "dict_train_meta.json", encoding="utf-8"))["R_shape"][0]


def hist(seg_rows, K):
    v = np.zeros(K)
    for ids in seg_rows:
        for a in str(ids).split(","):
            v[int(a)] += 1
    s = v.sum()
    return v / s if s > 0 else v


def reid(tag, seeds=(0, 1, 2, 3, 4)):
    sa, K = load_seg(tag)
    persons = sorted(sa["participant"].unique())
    rank1s, rank3s = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        gal, pro, who = [], [], []
        for p in persons:
            idx = sa.index[sa["participant"] == p].to_numpy().copy()
            if len(idx) < 4:
                continue
            rng.shuffle(idx)
            half = len(idx) // 2
            A = sa.loc[idx[:half], "top_atom_ids"]
            B = sa.loc[idx[half:], "top_atom_ids"]
            gal.append(hist(A, K)); pro.append(hist(B, K)); who.append(p)
        G = np.array(gal); P = np.array(pro)
        # cosine
        Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        S = Pn @ Gn.T
        order = np.argsort(-S, axis=1)
        correct = np.arange(len(who))
        r1 = np.mean(order[:, 0] == correct)
        r3 = np.mean([correct[i] in order[i, :3] for i in range(len(who))])
        rank1s.append(r1); rank3s.append(r3)
    n = len(who)
    log_(f"[{tag}] K={K}, 参与重识别 {n} 人, 随机基线 rank-1={1/n:.3f}")
    log_(f"   rank-1 = {np.mean(rank1s):.3f} ± {np.std(rank1s):.3f}（提升 {np.mean(rank1s)*n:.1f}×随机）")
    log_(f"   rank-3 = {np.mean(rank3s):.3f}")
    return np.mean(rank1s), n


def uniqueness(tag, ks=(1, 2, 3, 4, 5)):
    d = cfg_dir(tag)
    u = pd.read_csv(d / "person_atom_usage.csv")
    acols = [c for c in u.columns if c.startswith("a")]
    M = u[acols].to_numpy()
    persons = u.iloc[:, 0].tolist()
    log_(f"[{tag}] 指纹唯一性（每人 top-k 使用原子集合是否唯一）：")
    for k in ks:
        sets = [frozenset(np.argsort(-M[i])[:k]) for i in range(len(persons))]
        uniq = sum(1 for i, s in enumerate(sets) if sets.count(s) == 1)
        log_(f"   top-{k} 原子 → {uniq}/{len(persons)} 人可唯一识别 ({uniq/len(persons)*100:.0f}%)")


def main():
    for tag in ["L8_K512", "K32"]:
        log_(f"==================== {tag} ====================")
        reid(tag)
        uniqueness(tag)
        log_("")
    (CMP / "reid.txt").write_text("\n".join(OUT), encoding="utf-8")
    print("[saved]", CMP / "reid.txt")


if __name__ == "__main__":
    main()
