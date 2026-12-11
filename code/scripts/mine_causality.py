"""Exploratory temporal-precedence analysis between atoms."""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from src.load_dict import load_dictionary  # noqa: E402
from scripts.mine_higher_order import load_labels, name, _draw_network  # noqa: E402

FIG = OUTPUT_ROOT / "figures"


def _adjacencies(seg, seg_sets, persons_idx):
    seqs = []
    for p, idx in persons_idx.items():
        g = seg.loc[idx].sort_values("segment_local_idx")
        seqs.append((p, [seg_sets[i] for i in g.index]))
    return seqs


def _count_matrix(seqs, K):
    M = np.zeros((K, K), dtype=np.int32)
    for _, seq in seqs:
        for t in range(len(seq) - 1):
            for a in seq[t]:
                for b in seq[t + 1]:
                    M[a, b] += 1
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict-dir", type=Path, default=DICT_OUTPUT_DIR)
    ap.add_argument("--top-k", type=int, default=3, help="每段激活集合大小")
    ap.add_argument("--min-part", type=int, default=6)
    ap.add_argument("--min-count", type=int, default=8)
    ap.add_argument("--n-perm", type=int, default=500, help="置换检验次数")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    _, R = load_dictionary(args.dict_dir)
    seg = pd.read_csv(args.dict_dir / "segment_atoms.csv")
    labels = load_labels(args.dict_dir)
    K, N = R.shape

    top = np.argsort(-R, axis=0)[: args.top_k, :]
    seg_sets = [set(top[:, n].tolist()) for n in range(N)]
    persons_idx = {p: seg.index[seg["participant"] == p].tolist() for p in sorted(seg["participant"].unique())}
    seqs = _adjacencies(seg, seg_sets, persons_idx)

    M = _count_matrix(seqs, K)
    total_adj = int(sum(len(s) - 1 for _, s in seqs if len(s) > 1))
    base_next = np.zeros(K)
    for _, s in seqs:
        for t in range(1, len(s)):
            for b in s[t]:
                base_next[b] += 1
    base_next /= max(total_adj, 1)
    from_count = np.zeros(K)
    for _, s in seqs:
        for t in range(len(s) - 1):
            for a in s[t]:
                from_count[a] += 1

    pair_part = defaultdict(set)
    for p, s in seqs:
        for t in range(len(s) - 1):
            for a in s[t]:
                for b in s[t + 1]:
                    if a != b:
                        pair_part[(a, b)].add(p)

    ge = np.zeros((K, K), dtype=np.int32)  # #(perm >= obs)
    for _ in range(args.n_perm):
        perm_seqs = []
        for p, s in seqs:
            order = rng.permutation(len(s))
            perm_seqs.append((p, [s[i] for i in order]))
        Mp = _count_matrix(perm_seqs, K)
        ge += (Mp >= M).astype(np.int32)
    pval = (1 + ge) / (args.n_perm + 1)

    rows = []
    for a in range(K):
        for b in range(K):
            if a == b or M[a, b] < args.min_count:
                continue
            npart = len(pair_part[(a, b)])
            if npart < args.min_part:
                continue
            nab, nba = int(M[a, b]), int(M[b, a])
            dir_score = (nab - nba) / max(nab + nba, 1)
            cond = (nab / from_count[a]) if from_count[a] > 0 else 0.0
            cond_lift = cond / (base_next[b] + 1e-9)
            rows.append({
                "from_atom": a, "to_atom": b,
                "label_from": labels.get(a, ""), "label_to": labels.get(b, ""),
                "n_AtoB": nab, "n_BtoA": nba, "dir_score": round(dir_score, 2),
                "cond_prob": round(float(cond), 3), "cond_lift": round(float(cond_lift), 2),
                "p_value": round(float(pval[a, b]), 4), "n_participants": npart,
            })
    dir_cols = ["from_atom", "to_atom", "label_from", "label_to", "n_AtoB", "n_BtoA",
                "dir_score", "cond_prob", "cond_lift", "p_value", "n_participants"]
    df = pd.DataFrame(rows, columns=dir_cols)
    if not df.empty:
        df = df.sort_values(["p_value", "cond_lift"], ascending=[True, False])
    df.to_csv(args.dict_dir / "causal_directional.csv", index=False, encoding="utf-8-sig")

    sig = df[df["p_value"] < 0.05].copy()
    strong = sig[(sig["dir_score"] >= 0.3) & (sig["cond_lift"] >= 1.2)].copy()

    top1 = np.argmax(R, axis=0)
    tri, tri_part = Counter(), defaultdict(set)
    for p, idx in persons_idx.items():
        g = seg.loc[idx].sort_values("segment_local_idx")
        s = [int(top1[i]) for i in g["segment_id"]]
        for t in range(len(s) - 2):
            a, b, c = s[t], s[t + 1], s[t + 2]
            if len({a, b, c}) == 3:
                tri[(a, b, c)] += 1
                tri_part[(a, b, c)].add(p)
    tri_rows = [{
        "motif": f"{labels.get(a,'')}→{labels.get(b,'')}→{labels.get(c,'')}",
        "count": c2, "n_participants": len(tri_part[(a, b, c)]),
    } for (a, b, c), c2 in tri.items()]
    tri_df = pd.DataFrame(tri_rows, columns=["motif", "count", "n_participants"])
    if not tri_df.empty:
        tri_df = tri_df.sort_values(["n_participants", "count"], ascending=False)
    tri_df.to_csv(args.dict_dir / "causal_triples.csv", index=False, encoding="utf-8-sig")

    if not strong.empty:
        _draw_network(
            strong.sort_values("cond_lift", ascending=False).head(18),
            "from_atom", "to_atom", "cond_lift", "n_AtoB", labels, directed=True,
            title="显著时序先行图（置换p<0.05 且方向性强，箭头=先行，粗细=条件提升)",
            out=FIG / "causal_directional_network.png",
        )

    print(f"[相邻有向对] 满足支持度 {len(df)} 条；其中 置换显著(p<0.05) {len(sig)} 条；"
          f"强方向性+高提升 {len(strong)} 条")
    cols = ["label_from", "label_to", "n_AtoB", "n_BtoA", "dir_score", "cond_lift", "p_value", "n_participants"]
    if not strong.empty:
        print("\nTop 强先行关系（A 先行于 B，且 A 抬高 B 紧随概率）：")
        print(strong.sort_values("cond_lift", ascending=False).head(12)[cols].to_string(index=False))
    else:
        print("\n[提示] 无满足条件的强先行关系（K 过大导致原子过细/跨人支持不足时常见）。")
    print(f"\n[长度-3 有序工作流链] 跨人 top（→ 表先后）:")
    print(tri_df.head(10).to_string(index=False) if not tri_df.empty else "（空）")


if __name__ == "__main__":
    main()
