"""Higher-order pattern mining: co-activation within segments and ordered pairs across adjacent segments."""
from __future__ import annotations

import argparse
import json
import re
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

FIG = OUTPUT_ROOT / "figures"


def load_labels(dict_dir: Path) -> dict[int, str]:
    p = dict_dir / "atom_labels.json"
    labels: dict[int, str] = {}
    if not p.exists():
        return labels
    data = json.load(open(p, encoding="utf-8"))
    for item in data:
        aid = int(item["atom_id"])
        raw = item.get("raw_llm", "")
        txt = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        lab = None
        try:
            lab = json.loads(txt).get("label_zh")
        except Exception:
            m = re.search(r'"label_zh"\s*:\s*"([^"]+)"', raw)
            if m:
                lab = m.group(1)
        labels[aid] = lab or f"原子{aid}"
    return labels


def name(aid: int, labels: dict[int, str]) -> str:
    return f"{aid}·{labels.get(aid, '原子'+str(aid))}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dict-dir", type=Path, default=DICT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=5, help="每段取系数前 k 个原子作为激活集合")
    parser.add_argument("--min-part", type=int, default=6, help="跨多少志愿者才算规律")
    parser.add_argument("--max-edges", type=int, default=20, help="网络图最多画几条边")
    args = parser.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    _, R = load_dictionary(args.dict_dir)
    seg = pd.read_csv(args.dict_dir / "segment_atoms.csv")
    labels = load_labels(args.dict_dir)
    K, N = R.shape

    top = np.argsort(-R, axis=0)[: args.top_k, :]
    seg_sets = [set(top[:, n].tolist()) for n in range(N)]
    parts = seg["participant"].tolist()

    co, co_part = Counter(), defaultdict(set)
    for n in range(N):
        a = sorted(seg_sets[n])
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                co[(a[i], a[j])] += 1
                co_part[(a[i], a[j])].add(parts[n])
    co_rows = [
        {
            "atom_a": x, "atom_b": y, "label_a": labels.get(x, ""), "label_b": labels.get(y, ""),
            "co_count": c, "n_participants": len(co_part[(x, y)]),
        }
        for (x, y), c in co.items()
    ]
    co_df = pd.DataFrame(co_rows).sort_values(["n_participants", "co_count"], ascending=False)
    co_top = co_df[co_df["n_participants"] >= args.min_part].reset_index(drop=True)
    co_df.to_csv(args.dict_dir / "higher_order_coactivation.csv", index=False, encoding="utf-8-sig")

    seq, seq_part = Counter(), defaultdict(set)
    for pname, g in seg.groupby("participant"):
        ids = g.sort_values("segment_local_idx")["segment_id"].tolist()
        for i in range(len(ids) - 1):
            for x in seg_sets[ids[i]]:
                for y in seg_sets[ids[i + 1]]:
                    if x != y:
                        seq[(x, y)] += 1
                        seq_part[(x, y)].add(pname)
    seq_rows = [
        {
            "from_atom": x, "to_atom": y, "label_from": labels.get(x, ""), "label_to": labels.get(y, ""),
            "seq_count": c, "n_participants": len(seq_part[(x, y)]),
        }
        for (x, y), c in seq.items()
    ]
    seq_df = pd.DataFrame(seq_rows).sort_values(["n_participants", "seq_count"], ascending=False)
    seq_top = seq_df[seq_df["n_participants"] >= args.min_part].reset_index(drop=True)
    seq_df.to_csv(args.dict_dir / "higher_order_sequential.csv", index=False, encoding="utf-8-sig")

    _draw_network(
        co_top.head(args.max_edges), "atom_a", "atom_b", "n_participants", "co_count",
        labels, directed=False,
        title=f"共激活网络 Top{min(args.max_edges, len(co_top))}（跨≥{args.min_part}人）",
        out=FIG / "coactivation_network.png",
    )
    _draw_network(
        seq_top.head(args.max_edges), "from_atom", "to_atom", "n_participants", "seq_count",
        labels, directed=True,
        title=f"顺序激活网络 Top{min(args.max_edges, len(seq_top))}（跨≥{args.min_part}人，箭头=先后）",
        out=FIG / "sequential_network.png",
    )

    print(f"共激活对（跨≥{args.min_part}人）{len(co_top)} 条 → higher_order_coactivation.csv")
    print(co_top.head(10).to_string(index=False))
    print(f"\n顺序对（跨≥{args.min_part}人）{len(seq_top)} 条 → higher_order_sequential.csv")
    print(seq_top.head(10).to_string(index=False))


def _draw_network(df, ca, cb, w, wcount, labels, directed, title, out):
    if df.empty:
        return
    nodes = sorted(set(df[ca]) | set(df[cb]))
    ang = {a: 2 * np.pi * i / len(nodes) for i, a in enumerate(nodes)}
    pos = {a: (np.cos(t), np.sin(t)) for a, t in ang.items()}
    wmax = df[w].max()

    plt.figure(figsize=(11, 9))
    for _, r in df.iterrows():
        x1, y1 = pos[r[ca]]
        x2, y2 = pos[r[cb]]
        lw = 0.5 + 4.0 * r[w] / wmax
        alpha = 0.25 + 0.6 * r[w] / wmax
        if directed:
            plt.annotate(
                "", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="steelblue", lw=lw, alpha=alpha,
                                shrinkA=14, shrinkB=14, connectionstyle="arc3,rad=0.12"),
            )
        else:
            plt.plot([x1, x2], [y1, y2], color="darkorange", lw=lw, alpha=alpha, zorder=1)
    for a, (x, y) in pos.items():
        plt.scatter([x], [y], s=420, color="white", edgecolors="black", zorder=2)
        plt.text(x, y, name(a, labels), ha="center", va="center", fontsize=8, zorder=3)
    plt.title(title, fontsize=13)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
