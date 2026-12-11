#!/usr/bin/env python3
"""Generate AAAI paper figures from canonical metrics + pattern cards."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402

OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Publication-ish style (AAAI B&W-friendly, print-safe colors)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

C_ZS = "#6b7280"
C_KG = "#2563eb"
C_ARCH = "#b45309"
C_ARCH0 = "#d9a05b"
C_PLAIN = "#9ca3af"


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}.pdf/.png")


def fig_main_bars() -> None:
    # Short x labels for print readability; full names in the paper caption.
    methods = ["ZS", "KG", r"$\lambda{=}0$", "SIMPL"]
    acc = [67.3, 69.6, 78.9, 88.4]
    intent = [46.1, 49.7, 46.1, 46.6]
    sem = [0.571, 0.617, 0.593, 0.595]
    colors = [C_ZS, C_KG, C_ARCH0, C_ARCH]

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.55))
    titles = ["When Acc (%)", "Intent Acc (%)", "SemSim"]
    series = [acc, intent, sem]
    ylims = [(40, 95), (25, 55), (0.5, 0.65)]

    for ax, title, vals, ylim in zip(axes, titles, series, ylims):
        bars = ax.bar(np.arange(len(methods)), vals, color=colors, width=0.72, edgecolor="black", linewidth=0.4)
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(methods, fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + (ylim[1] - ylim[0]) * 0.02,
                f"{v:.1f}" if isinstance(v, float) and v > 1 else f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    fig.suptitle(
        r"Main temporal 70/30 (qwen3-max): ZS / KG / SIMPL($\lambda{=}0$) / SIMPL",
        y=1.02,
        fontsize=8.5,
    )
    fig.tight_layout()
    save(fig, "fig_main_bars")


def fig_cold_start() -> None:
    methods = ["ZS", "KG", r"$\lambda{=}0$"]
    colors = [C_ZS, C_KG, C_ARCH0]
    panels = [
        ("raw (15.6% pos)", [47.4, 43.3, 68.9], [33.3, 33.8, 47.0]),
        ("balanced 1:1", [61.9, 63.1, 77.4], [68.8, 71.5, 79.6]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    x = np.arange(len(methods))
    w = 0.38
    for ax, (title, acc, f1) in zip(axes, panels):
        b1 = ax.bar(x - w / 2, acc, w, color=colors, edgecolor="black", linewidth=0.4)
        b2 = ax.bar(x + w / 2, f1, w, color=colors, alpha=0.45, edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=8)
        ax.set_ylim(20, 92)
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(axis="y", labelsize=6.5)
        for bars in (b1, b2):
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 1.0,
                    f"{b.get_height():.0f}",
                    ha="center",
                    fontsize=6,
                )
    axes[0].set_ylabel("%", fontsize=7)
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc="#6b7280", ec="black", lw=0.4),
        plt.Rectangle((0, 0), 1, 1, fc="#6b7280", alpha=0.45, ec="black", lw=0.4),
    ]
    axes[0].legend(handles, ["Acc", "F1"], loc="upper left", frameon=False, fontsize=6, handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_cold_start")


def fig_ablation() -> None:
    labels = [
        "plain full",
        "force top-1\nintent",
        "w/o intent\ndist.",
        "prior only",
        "mask AI\n+retrain",
        "how_ground\n(ours)",
    ]
    acc = [77.3, 78.0, 78.3, 77.8, 78.1, 78.9]
    intent = [42.8, 29.2, 42.9, 44.6, 45.2, 46.1]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    b1 = ax.bar(x - w / 2, acc, w, label="Acc", color=C_ARCH, edgecolor="black", linewidth=0.4)
    b2 = ax.bar(x + w / 2, intent, w, label="Intent", color="#94a3b8", edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("%")
    ax.set_ylim(20, 90)
    ax.set_title(r"Injection ablations on temporal 70/30 ($\lambda_{cal}{=}0$)")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    # highlight harmful intent
    ax.annotate(
        "harmful",
        xy=(1 + w / 2, 29.2),
        xytext=(1.55, 36),
        fontsize=7,
        color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.7),
    )
    fig.tight_layout()
    save(fig, "fig_ablation")


def fig_lift_hist() -> None:
    # Prefer official training cards; fall back to the released 64-card codebook.
    candidates = [
        OUTPUT_ROOT / "proagent" / "ga_sae_official" / "pattern_cards.json",
        ROOT / "data" / "codebook_K64_cards.json",
    ]
    cards = None
    for cards_path in candidates:
        if cards_path.exists():
            payload = json.loads(cards_path.read_text(encoding="utf-8"))
            cards = payload["cards"] if isinstance(payload, dict) else payload
            break
    if cards is None:
        raise FileNotFoundError("No pattern-card JSON found for lift histogram")
    lifts = np.array([c["lift"] for c in cards], dtype=float)
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    bins = np.linspace(0, max(2.2, float(lifts.max()) + 0.05), 18)
    ax.hist(lifts, bins=bins, color="#64748b", edgecolor="white", linewidth=0.5)
    ax.axvline(1.0, color="#111827", ls="--", lw=0.9, label=r"base rate ($\ell=1$)")
    ax.axvline(1.5, color="#059669", ls=":", lw=1.0, label=r"high ($\ell\geq 1.5$)")
    ax.axvline(0.67, color="#dc2626", ls=":", lw=1.0, label=r"low ($\ell\leq 0.67$)")
    ax.set_xlabel(r"Lift $\ell_j = p_j / \bar{p}$")
    ax.set_ylabel("# prototypes")
    ax.set_title(r"Lift distribution of $K=64$ prototypes", pad=34)
    n_high = int((lifts >= 1.5).sum())
    n_low = int((lifts <= 0.67).sum())
    # Two rows ABOVE the axes: counts, then legend — nothing covers bars.
    ax.text(
        0.5,
        1.22,
        f"high={n_high}   mid={64 - n_high - n_low}   low={n_low}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.0,
        handlelength=1.6,
    )
    fig.tight_layout()
    save(fig, "fig_lift_hist")


def fig_louo() -> None:
    users = ["L1\n($n{=}293$)", "L2\n($n{=}468$)", "L3\n($n{=}298$)",
             "L4\n($n{=}675$)", "L5\n($n{=}792$)"]
    zs = [63.8, 55.8, 61.7, 63.1, 46.3]
    arch = [58.7, 86.8, 69.8, 78.2, 80.8]
    sig = ["$p{=}.27$", "$p{<}10^{-22}$", "$p{=}.04$",
           "$p{<}10^{-12}$", "$p{<}10^{-44}$"]
    x = np.arange(len(users))
    w = 0.36
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    b1 = ax.bar(x - w / 2, zs, w, color=C_ZS, edgecolor="black", linewidth=0.4, label="ZS")
    b2 = ax.bar(x + w / 2, arch, w, color=C_ARCH0, edgecolor="black", linewidth=0.4,
                label=r"SIMPL-LOUO ($\lambda_{cal}{=}0$)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0,
                    f"{b.get_height():.1f}", ha="center", fontsize=6)
    for xi, s in zip(x, sig):
        ax.text(xi, 97, s, ha="center", fontsize=5.8, color="#374151")
    ax.set_xticks(x)
    ax.set_xticklabels(users, fontsize=8)
    ax.set_ylabel("When Acc (%)")
    ax.set_ylim(35, 103)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "fig_louo")


THEME_EN = {
    0: "Code debugging",
    1: "Materials modeling",
    2: "Lecture slides",
    3: "Tech-ops research",
    4: "Literature review",
    5: "File management",
    6: "Quant strategy dev.",
    7: "Spreadsheet work",
    8: "Academic editing",
    9: "Finance reconciliation",
    10: "Bio-finance analysis",
    11: "Collaborative docs",
    12: "Scholarly PDF reading",
    13: "Trade data checking",
    14: "Funding reports",
    15: "Investment prep",
}


def fig_hier() -> None:
    hier = json.loads(
        (OUTPUT_ROOT / "proagent" / "ga_sae_28k" / "hierarchy.json")
        .read_text(encoding="utf-8"))
    fine = {f["id"]: f for f in hier["fine"]}
    themes = sorted(hier["themes"], key=lambda t: -t["usage"])
    names = [THEME_EN[t["id"]] for t in themes]
    usage = np.array([t["usage"] * 100 for t in themes])
    mlift = np.array([np.mean([fine[j]["lift"] for j in t["children"]]) for t in themes])
    nkids = [len(t["children"]) for t in themes]

    fig, ax = plt.subplots(figsize=(3.4, 2.05))
    cmap = plt.get_cmap("RdYlGn")
    norm = matplotlib.colors.Normalize(vmin=0.3, vmax=1.7)
    y = np.arange(len(themes))[::-1]
    ax.barh(y, usage, color=[cmap(norm(v)) for v in mlift],
            edgecolor="black", linewidth=0.35, height=0.72)
    for yi, u, k in zip(y, usage, nkids):
        ax.text(u + 0.08, yi, f"{k}", va="center", fontsize=5.6, color="#374151")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=5.7)
    ax.set_xlabel("Theme usage share (%)", fontsize=6.5)
    ax.set_xlim(0, usage.max() * 1.14)
    ax.tick_params(axis="x", labelsize=6.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, pad=0.02, aspect=28)
    cb.set_label(r"mean child lift $\bar{\ell}$", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.set_title("16 themes $\\times$ 256 prototypes (13,251 events)", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_hier")


def main() -> None:
    fig_main_bars()
    fig_cold_start()
    fig_ablation()
    fig_lift_hist()
    fig_louo()
    fig_hier()
    print(f"all figures in {OUT}")


if __name__ == "__main__":
    main()
