"""Writes the pipeline result figures to outputs/figures/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT, SEGMENT_LENGTH  # noqa: E402
from src.load_dict import load_dictionary  # noqa: E402

FIG = OUTPUT_ROOT / "figures"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    dict_dir = DICT_OUTPUT_DIR
    D, R = load_dictionary(dict_dir)

    plt.figure(figsize=(8, 4))
    plt.hist(R.flatten(), bins=50, color="steelblue", alpha=0.8)
    plt.xlabel("R coefficient")
    plt.ylabel("count")
    plt.title("R coefficient distribution")
    plt.tight_layout()
    plt.savefig(FIG / "R_coef_hist.png", dpi=150)
    plt.close()

    report_path = dict_dir / "atom_report.csv"
    if report_path.exists():
        rep = pd.read_csv(report_path).sort_values("n_participants", ascending=False).head(30)
        plt.figure(figsize=(10, 5))
        plt.bar(rep["atom_id"].astype(str), rep["n_participants"], color="coral")
        plt.xlabel("atom_id")
        plt.ylabel("n_participants")
        plt.title("Top atoms by participant coverage")
        plt.tight_layout()
        plt.savefig(FIG / "atom_participant_coverage.png", dpi=150)
        plt.close()

    trans_path = dict_dir / "transitions.csv"
    if trans_path.exists():
        tr = pd.read_csv(trans_path)
        atoms = sorted(set(tr["from_atom"]) | set(tr["to_atom"]))[:20]
        idx = {a: i for i, a in enumerate(atoms)}
        mat = np.zeros((len(atoms), len(atoms)))
        for _, row in tr.iterrows():
            a, b = int(row["from_atom"]), int(row["to_atom"])
            if a in idx and b in idx:
                mat[idx[a], idx[b]] = row["count"]
        plt.figure(figsize=(8, 7))
        plt.imshow(mat, cmap="YlOrRd", aspect="auto")
        plt.colorbar(label="count")
        plt.xticks(range(len(atoms)), atoms, rotation=90, fontsize=7)
        plt.yticks(range(len(atoms)), atoms, fontsize=7)
        plt.title("Atom transition (top-20 subset)")
        plt.tight_layout()
        plt.savefig(FIG / "transition_heatmap.png", dpi=150)
        plt.close()

    ng_path = dict_dir / "frequent_ngrams.csv"
    if ng_path.exists():
        ng = pd.read_csv(ng_path).head(15)
        plt.figure(figsize=(10, 5))
        plt.barh(ng["ngram"][::-1], ng["count"][::-1], color="seagreen")
        plt.xlabel("count")
        plt.title("Top frequent atom n-grams (segment top-1)")
        plt.tight_layout()
        plt.savefig(FIG / "top_ngrams.png", dpi=150)
        plt.close()

    try:
        from sklearn.decomposition import PCA

        D_np = D if isinstance(D, np.ndarray) else np.asarray(D)
        pca = PCA(n_components=2)
        xy = pca.fit_transform(D_np.T)  # K points
        plt.figure(figsize=(7, 6))
        plt.scatter(xy[:, 0], xy[:, 1], alpha=0.7)
        for i in range(xy.shape[0]):
            if i % 8 == 0:
                plt.text(xy[i, 0], xy[i, 1], str(i), fontsize=7)
        plt.title("Atoms in PCA space (columns of D)")
        plt.tight_layout()
        plt.savefig(FIG / "atoms_embedding_2d.png", dpi=150)
        plt.close()
    except ImportError:
        pass

    seg_path = dict_dir / "segment_atoms.csv"
    segments = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    if seg_path.exists():
        sa = pd.read_csv(seg_path)
        for participant in ["志愿者1", "志愿者17"]:
            sub = sa[sa["participant"] == participant].sort_values("segment_local_idx")
            if sub.empty:
                continue
            plt.figure(figsize=(12, 3))
            plt.scatter(sub["segment_local_idx"], sub["top1_atom"], c=sub["top1_atom"], cmap="tab20", s=40)
            plt.xlabel("segment index (time order)")
            plt.ylabel("top1 atom id")
            plt.title(f"Segment timeline: {participant}")
            plt.tight_layout()
            plt.savefig(FIG / f"timeline_{participant}.png", dpi=150)
            plt.close()

    labels_path = dict_dir / "atom_labels.json"
    if labels_path.exists():
        with open(labels_path, encoding="utf-8") as f:
            labels = json.load(f)
        html = ["<html><body><h2>Atom labels</h2>"]
        for item in labels:
            html.append(f"<h3>Atom {item['atom_id']}</h3><pre>{item.get('raw_llm','')}</pre>")
        html.append("</body></html>")
        (FIG / "atom_cards.html").write_text("\n".join(html), encoding="utf-8")

    print(f"图表已写入 {FIG}")


if __name__ == "__main__":
    main()
