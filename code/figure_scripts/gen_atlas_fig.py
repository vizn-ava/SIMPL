#!/usr/bin/env python3
"""Figure 2 (atlas): (a) t-SNE tiling with prototype names, (b) help-rate lift terrain, (c) 16 x 256 hierarchical sunburst."""
from __future__ import annotations

import io
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figure_scripts"))
from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from gen_appendix_assets import CARD_EN  # noqa: E402
from gen_paper_figures import THEME_EN  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
FIG = ROOT / "figures"

plt.rcParams.update({
    "font.size": 6.5, "axes.titlesize": 7.2, "pdf.fonttype": 42,
    "figure.dpi": 200,
})

LIFT_CMAP = plt.get_cmap("RdYlGn")
LIFT_NORM = matplotlib.colors.Normalize(vmin=0.2, vmax=2.0)


def short_name(s: str, width: int = 19, lines: int = 2) -> str:
    s = s.replace("\\&", "&")
    ws = textwrap.wrap(s, width)
    out = ws[:lines]
    if len(ws) > lines:
        out[-1] = out[-1].rstrip(" /") + "…"
    return "\n".join(out)


def main() -> None:
    # ---------- data: 6k model, train embeddings ----------
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}
    by: dict = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr_sids = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        tr_sids += [x["sid"] for x in ss[: int(len(ss) * 0.7)]]
    emb = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")
    X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in tr_sids])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9

    base = PA / "ga_sae_official"
    meta = json.load(open(base / "meta.json", encoding="utf-8"))
    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(torch.load(base / "gasae_official.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    cards = json.load(open(base / "pattern_cards.json", encoding="utf-8"))
    pj = np.zeros(meta["n_proto"])
    for c in cards["cards"]:
        pj[c["proto_id"]] = c["p_help"]

    with torch.no_grad():
        W = model.encode(torch.from_numpy(X), sparsify=True).numpy()

    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), size=min(3000, len(X)), replace=False)
    from sklearn.manifold import TSNE
    Z = TSNE(n_components=2, perplexity=40, init="pca", random_state=0,
             max_iter=600).fit_transform(X[idx])
    top1 = W[idx].argmax(1)
    lift1 = pj[top1] / cards["base_rate"]

    # ---------- figure ----------
    fig = plt.figure(figsize=(7.25, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.3], wspace=0.10)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # (a) prototype tiling with names
    cm20 = plt.get_cmap("tab20")
    ax_a.scatter(Z[:, 0], Z[:, 1], c=[cm20(t % 20) for t in top1], s=2.2, lw=0,
                 alpha=0.85, rasterized=True)
    support = np.bincount(top1, minlength=64)
    span = Z.max(0) - Z.min(0)
    placed: list[np.ndarray] = []
    n_lab = 0
    for j in np.argsort(-support):
        if n_lab >= 6:
            break
        m = top1 == j
        cxy = np.median(Z[m], axis=0)
        if any(abs(cxy[0] - p[0]) < 0.42 * span[0]
               and abs(cxy[1] - p[1]) < 0.17 * span[1] for p in placed):
            continue
        placed.append(cxy)
        n_lab += 1
        lo = Z.min(0) + np.array([0.24, 0.10]) * span
        hi = Z.max(0) - np.array([0.24, 0.10]) * span
        txt_xy = np.clip(cxy, lo, hi)
        moved = not np.allclose(txt_xy, cxy)
        ax_a.annotate(
            short_name(CARD_EN.get(int(j), f"card {j}"), 21),
            xy=cxy, xytext=txt_xy, ha="center", va="center", fontsize=4.7,
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#9ca3af",
                      lw=0.4, alpha=0.92),
            arrowprops=(dict(arrowstyle="-", lw=0.4, color="#6b7280")
                        if moved else None), zorder=5)
    ax_a.margins(0.05)
    ax_a.set_title("(a) prototype tiling (t-SNE)", fontsize=7)
    ax_a.set_xticks([]); ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    # Color legend: top-support prototypes (addresses "what does each color mean?")
    from matplotlib.lines import Line2D
    legend_ids = list(np.argsort(-support)[:6])
    handles = [Line2D([0], [0], marker="o", color="w",
                      markerfacecolor=cm20(j % 20), markersize=4.5)
               for j in legend_ids]
    labels = [short_name(CARD_EN.get(int(j), f"#{j}"), 16, 1) for j in legend_ids]
    ax_a.legend(handles, labels, fontsize=3.8, loc="lower left",
                frameon=False, handletextpad=0.2, borderpad=0.1,
                labelspacing=0.15, markerscale=0.9)

    # (b) lift terrain
    ax_b.scatter(Z[:, 0], Z[:, 1], c=lift1, cmap=LIFT_CMAP, norm=LIFT_NORM,
                 s=2.2, lw=0, alpha=0.9, rasterized=True)
    ax_b.set_title("(b) help-seeking terrain (lift)", fontsize=7)
    ax_b.set_xticks([]); ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_visible(False)
    ax_b.text(0.02, 0.015, "green = help-seeking\nred = interruption-averse",
              transform=ax_b.transAxes, fontsize=4.8, color="#374151")
    cax = ax_b.inset_axes([0.60, 0.025, 0.36, 0.035])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=LIFT_CMAP, norm=LIFT_NORM),
                      cax=cax, orientation="horizontal")
    cb.set_label("lift $\\ell_j$", fontsize=5.2, labelpad=1.5)
    cb.ax.tick_params(labelsize=4.8, length=1.5)

    # (c) hierarchical sunburst from the raw stream (13,251 de-overlapped events)
    hier = json.loads((PA / "ga_sae_28k" / "hierarchy.json")
                      .read_text(encoding="utf-8"))
    fine = {f["id"]: f for f in hier["fine"]}
    themes = sorted(hier["themes"], key=lambda t: -t["usage"])

    total = sum(t["usage"] for t in themes)
    ax_c.set_aspect("equal")
    ax_c.set_xlim(-2.15, 2.15)
    ax_c.set_ylim(-1.48, 1.48)
    ax_c.axis("off")
    r_in, r_mid, r_out = 0.42, 0.86, 1.14
    theta = 90.0
    anchors = []  # (theme_id, anchor_xy)
    for t in themes:
        span = 360.0 * t["usage"] / total
        mlift = float(np.mean([fine[j]["lift"] for j in t["children"]]))
        w = matplotlib.patches.Wedge(
            (0, 0), r_mid, theta - span, theta, width=r_mid - r_in,
            fc=LIFT_CMAP(LIFT_NORM(mlift)), ec="white", lw=0.5)
        ax_c.add_patch(w)
        ang = np.deg2rad(theta - span / 2)
        anchors.append((t["id"], np.array([np.cos(ang), np.sin(ang)]) * 1.17))
        # children wedges
        cth = theta
        kid_sum = sum(fine[j]["usage"] for j in t["children"]) or 1e-9
        for j in sorted(t["children"], key=lambda j: -fine[j]["usage"]):
            kspan = span * fine[j]["usage"] / kid_sum
            wk = matplotlib.patches.Wedge(
                (0, 0), r_out, cth - kspan, cth, width=r_out - r_mid,
                fc=LIFT_CMAP(LIFT_NORM(fine[j]["lift"])), ec="white", lw=0.15)
            ax_c.add_patch(wk)
            cth -= kspan
        theta -= span

    # two-column labels with greedy vertical de-overlap
    for side in (+1, -1):
        col = [(tid, a) for tid, a in anchors
               if (a[0] >= 0) == (side > 0)]
        col.sort(key=lambda x: -x[1][1])
        ys = [a[1] for _, a in col]
        min_gap = 0.34
        # push down then re-center within bounds
        for i in range(1, len(ys)):
            ys[i] = min(ys[i], ys[i - 1] - min_gap)
        over = max(0.0, -1.30 - ys[-1])
        ys = [y + over for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = max(ys[i], ys[i + 1] + min_gap)
        for (tid, a), ly in zip(col, ys):
            lx = 1.42 * side
            ax_c.annotate(
                short_name(THEME_EN[tid], 15, 2),
                xy=a, xytext=(lx, ly), fontsize=4.8,
                ha="left" if side > 0 else "right", va="center",
                color="#1f2937",
                arrowprops=dict(arrowstyle="-", lw=0.3, color="#9ca3af",
                                shrinkA=0, shrinkB=1,
                                connectionstyle="arc3,rad=0.08"))
    ax_c.text(0, 0.06, "13,251\nevents", ha="center", va="center",
              fontsize=5.4, fontweight="bold", color="#111827")
    ax_c.text(0, -0.22, "de-overlapped", ha="center", va="center", fontsize=4.6,
              style="italic", color="#6b7280")
    ax_c.set_title("(c) 16 themes $\\times$ 256 prototypes (label-free)", fontsize=7)

    fig.savefig(FIG / "fig_atlas.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_atlas.png", bbox_inches="tight", dpi=220)
    print("saved fig_atlas")


if __name__ == "__main__":
    main()
