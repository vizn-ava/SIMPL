"""Per-person pattern mining: person x atom usage and signature atoms."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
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
from scripts.mine_higher_order import load_labels  # noqa: E402

FIG = OUTPUT_ROOT / "figures"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dict-dir", type=Path, default=DICT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-seg", type=int, default=10, help="段数≥此值才进入高置信个性化分析")
    parser.add_argument("--n-clusters", type=int, default=3)
    parser.add_argument("--lift", type=float, default=1.5, help="签名原子的最低 lift")
    args = parser.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    _, R = load_dictionary(args.dict_dir)
    seg = pd.read_csv(args.dict_dir / "segment_atoms.csv")
    labels = load_labels(args.dict_dir)
    K, N = R.shape
    short = {k: (labels.get(k, f"原子{k}") or f"原子{k}")[:8] for k in range(K)}

    top = np.argsort(-R, axis=0)[: args.top_k, :]
    seg_act = np.zeros((K, N), dtype=bool)
    for n in range(N):
        seg_act[top[:, n], n] = True

    persons = sorted(seg["participant"].unique())
    seg_idx_by_p = {p: seg.index[seg["participant"] == p].tolist() for p in persons}
    counts = {p: len(v) for p, v in seg_idx_by_p.items()}

    usage = np.zeros((len(persons), K))
    for pi, p in enumerate(persons):
        idx = seg_idx_by_p[p]
        usage[pi] = seg_act[:, idx].mean(axis=1)
    usage_df = pd.DataFrame(usage, index=persons, columns=[f"a{k}" for k in range(K)])
    usage_df.insert(0, "n_segments", [counts[p] for p in persons])
    usage_df.to_csv(args.dict_dir / "person_atom_usage.csv", encoding="utf-8-sig")

    global_freq = seg_act.mean(axis=1)  # (K,)

    sig_rows = []
    for pi, p in enumerate(persons):
        if counts[p] < args.min_seg:
            continue
        lift = usage[pi] / (global_freq + 1e-9)
        for k in range(K):
            if usage[pi, k] >= 0.2 and lift[k] >= args.lift:
                sig_rows.append({
                    "participant": p, "n_segments": counts[p], "atom_id": k,
                    "label": labels.get(k, ""), "personal_freq": round(float(usage[pi, k]), 3),
                    "global_freq": round(float(global_freq[k]), 3), "lift": round(float(lift[k]), 2),
                })
    sig_df = pd.DataFrame(sig_rows).sort_values(["participant", "lift"], ascending=[True, False])
    sig_df.to_csv(args.dict_dir / "person_signature_atoms.csv", index=False, encoding="utf-8-sig")

    keep = [pi for pi, p in enumerate(persons) if counts[p] >= args.min_seg]
    keep_p = [persons[i] for i in keep]
    Uk = usage[keep]
    Un = Uk / (np.linalg.norm(Uk, axis=1, keepdims=True) + 1e-9)
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    nc = min(args.n_clusters, len(keep_p))
    km = KMeans(n_clusters=nc, random_state=0, n_init=10).fit(Un)
    lab = km.labels_
    clus_rows = []
    for i, p in enumerate(keep_p):
        clus_rows.append({"participant": p, "n_segments": counts[p], "cluster": int(lab[i])})
    clus_df = pd.DataFrame(clus_rows).sort_values(["cluster", "n_segments"], ascending=[True, False])
    clus_def = {}
    for c in range(nc):
        members = [i for i in range(len(keep_p)) if lab[i] == c]
        mean_use = Uk[members].mean(axis=0)
        top_atoms = np.argsort(-mean_use)[:5]
        clus_def[c] = [(int(k), labels.get(k, ""), round(float(mean_use[k]), 2)) for k in top_atoms]
    clus_df.to_csv(args.dict_dir / "person_clusters.csv", index=False, encoding="utf-8-sig")

    spec_rows = []
    for pi, p in enumerate(persons):
        if counts[p] < args.min_seg:
            continue
        dist = usage[pi] / (usage[pi].sum() + 1e-9)
        ent = -(dist * np.log(dist + 1e-12)).sum()
        ent_norm = ent / np.log(K)
        spec_rows.append({
            "participant": p, "n_segments": counts[p],
            "entropy_norm": round(float(ent_norm), 3),
            "top_atom": int(np.argmax(usage[pi])),
            "top_label": labels.get(int(np.argmax(usage[pi])), ""),
        })
    spec_df = pd.DataFrame(spec_rows).sort_values("entropy_norm").reset_index(drop=True)
    med = spec_df["entropy_norm"].median()
    spec_df["type"] = np.where(spec_df["entropy_norm"] <= med, "相对专注", "相对发散")
    spec_df.to_csv(args.dict_dir / "person_specialization.csv", index=False, encoding="utf-8-sig")

    motif_rows = []
    top1 = np.argmax(R, axis=0)
    for p in persons:
        if counts[p] < args.min_seg:
            continue
        g = seg.loc[seg_idx_by_p[p]].sort_values("segment_local_idx")
        sids = g["segment_id"].tolist()
        trans = Counter()
        for i in range(len(sids) - 1):
            a, b = int(top1[sids[i]]), int(top1[sids[i + 1]])
            if a != b:
                trans[(a, b)] += 1
        if trans:
            (a, b), c = trans.most_common(1)[0]
            motif_rows.append({
                "participant": p, "n_segments": counts[p],
                "motif": f"{labels.get(a,'')}→{labels.get(b,'')}", "count": c,
            })
    motif_df = pd.DataFrame(motif_rows).sort_values("count", ascending=False)
    motif_df.to_csv(args.dict_dir / "person_top_motif.csv", index=False, encoding="utf-8-sig")

    order = sorted(keep_p, key=lambda p: counts[p], reverse=True)
    oi = [persons.index(p) for p in order]
    plt.figure(figsize=(14, 6))
    plt.imshow(usage[oi], aspect="auto", cmap="YlOrRd")
    plt.colorbar(label="激活频率")
    plt.yticks(range(len(order)), order, fontsize=8)
    plt.xticks(range(K), [short[k] for k in range(K)], rotation=90, fontsize=6)
    plt.title("人 × 行为基元 使用频率（仅段数≥%d 的人）" % args.min_seg)
    plt.tight_layout()
    plt.savefig(FIG / "person_atom_heatmap.png", dpi=150)
    plt.close()

    xy = PCA(n_components=2, random_state=0).fit_transform(Un)
    plt.figure(figsize=(9, 7))
    sc = plt.scatter(xy[:, 0], xy[:, 1], c=lab, cmap="tab10", s=180, edgecolors="black")
    for i, p in enumerate(keep_p):
        plt.text(xy[i, 0], xy[i, 1], p, fontsize=8, ha="center", va="bottom")
    plt.title("行为人群聚类（按行为画像，PCA 2D）")
    plt.tight_layout()
    plt.savefig(FIG / "person_clusters.png", dpi=150)
    plt.close()

    sd = spec_df.sort_values("entropy_norm")
    plt.figure(figsize=(9, 5))
    colors = ["#d62728" if t == "相对专注" else "#1f77b4" for t in sd["type"]]
    plt.barh(sd["participant"], sd["entropy_norm"], color=colors)
    plt.axvline(float(med), ls="--", color="gray", label="中位数")
    plt.xlim(0.7, 0.95)
    plt.xlabel("归一化熵（越左越专注少数行为；全员偏通才）")
    plt.legend()
    plt.title("个人行为专精度（相对）")
    plt.tight_layout()
    plt.savefig(FIG / "person_specialization.png", dpi=150)
    plt.close()

    print(f"参与高置信分析的人（段数≥{args.min_seg}）：{keep_p}")
    print(f"\n[聚类] 分 {nc} 群：")
    for c in range(nc):
        members = clus_df[clus_df.cluster == c]["participant"].tolist()
        print(f"  群{c}: {members}")
        print(f"    定义性基元: {[f'{x[1]}({x[2]})' for x in clus_def[c]]}")
    print(f"\n[专精度] 相对专注/发散（全员熵 0.79–0.92，普遍通才）：")
    print(spec_df[["participant", "entropy_norm", "type", "top_label"]].to_string(index=False))
    print(f"\n[签名原子] 共 {len(sig_df)} 条 → person_signature_atoms.csv（节选）")
    print(sig_df.head(12).to_string(index=False))
    print(f"\n[个人主导 motif]")
    print(motif_df.to_string(index=False))


if __name__ == "__main__":
    main()
