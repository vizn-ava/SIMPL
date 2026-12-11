"""Figures 3 and 4 and the appendix LOUO figure (Figure 17) from the released codebook and the
reported numbers. The camera-ready PDF redraws Figures 3 and 4 from the same numbers with
larger in-figure type (at least 9 pt, as the AAAI author kit requires).

Same numbers as gen_paper_figures.py (hard-coded there as well); Figure 3 reads the released
codebook data/codebook_K64_cards.json, so it runs without any private data. Differences from
gen_paper_figures.py:
  * canvas sizes chosen so that the printed size matches the paper (Figure 4 is placed at
    height 1.38 in, Figure 3 at 0.72\\columnwidth) with ~6-7 pt type;
  * Figure 4 (left): no in-figure title (the caption carries it);
  * Figure 4: lambda_cal=0 tick labels, as in the text;
  * LOUO figure: held-out users are labelled L1-L5, legend "SIMPL".

    python figure_scripts/gen_camera_small_figs.py      # writes figures/*.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "data" / "codebook_K64_cards.json"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 7,
    "axes.titlesize": 7.2,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.3,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
})

C_ZS, C_KG, C_ARCH, C_ARCH0 = "#6b7280", "#2563eb", "#b45309", "#d9a05b"
LAM0 = r"$\lambda_{\mathrm{cal}}{=}0$"


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig_main_bars():
    # Second and fourth labels one line lower so that the four labels do not collide.
    methods = ["ZS", "\nKG", LAM0, "\nSIMPL"]
    series = [("When Acc (%)", [67.3, 69.6, 78.9, 88.4], (40, 95)),
              ("Intent Acc (%)", [46.1, 49.7, 46.1, 46.6], (25, 55)),
              ("SemSim", [0.571, 0.617, 0.593, 0.595], (0.5, 0.65))]
    colors = [C_ZS, C_KG, C_ARCH0, C_ARCH]
    fig, axes = plt.subplots(1, 3, figsize=(4.1, 1.5))
    for ax, (title, vals, ylim) in zip(axes, series):
        x = np.arange(len(methods))
        bars = ax.bar(x, vals, color=colors, width=0.74, edgecolor="black", linewidth=0.35)
        ax.set_title(title, pad=3)
        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=6.2, linespacing=1.15)
        ax.tick_params(axis="x", length=0, pad=1.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.015,
                    f"{v:.1f}" if v > 1 else f"{v:.3f}", ha="center", va="bottom",
                    fontsize=5.6)
    axes[2].set_yticks([0.50, 0.55, 0.60, 0.65])
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_main_bars")


def fig_cold_start():
    methods = ["ZS", "KG", LAM0]
    colors = [C_ZS, C_KG, C_ARCH0]
    panels = [("raw (15.6% pos)", [47.4, 43.3, 68.9], [33.3, 33.8, 47.0]),
              ("balanced 1:1", [61.9, 63.1, 77.4], [68.8, 71.5, 79.6])]
    fig, axes = plt.subplots(1, 2, figsize=(2.7, 1.5), sharey=True)
    x = np.arange(len(methods))
    w = 0.4
    for ax, (title, acc, f1) in zip(axes, panels):
        b1 = ax.bar(x - w / 2, acc, w, color=colors, edgecolor="black", linewidth=0.35)
        b2 = ax.bar(x + w / 2, f1, w, color=colors, alpha=0.45, edgecolor="black",
                    linewidth=0.35)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=6.3)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_ylim(20, 92)
        ax.set_title(title, pad=3)
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0,
                        f"{b.get_height():.0f}", ha="center", fontsize=5.6)
    axes[0].set_ylabel("%")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=C_ZS, ec="black", lw=0.35),
               plt.Rectangle((0, 0), 1, 1, fc=C_ZS, alpha=0.45, ec="black", lw=0.35)]
    axes[0].legend(handles, ["Acc", "F1"], loc="upper left", frameon=False,
                   handlelength=1.0, borderaxespad=0.2)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_cold_start")


def fig_lift_hist():
    payload = json.loads(CARDS.read_text(encoding="utf-8"))
    cards = payload["cards"] if isinstance(payload, dict) else payload
    lifts = np.array([c["lift"] for c in cards], dtype=float)
    fig, ax = plt.subplots(figsize=(2.66, 1.56))
    bins = np.linspace(0, max(2.2, float(lifts.max()) + 0.05), 18)
    ax.hist(lifts, bins=bins, color="#64748b", edgecolor="white", linewidth=0.4)
    ax.axvline(1.0, color="#111827", ls="--", lw=0.8, label=r"base rate ($\ell=1$)")
    ax.axvline(1.5, color="#059669", ls=":", lw=0.9, label=r"high ($\ell\geq 1.5$)")
    ax.axvline(0.67, color="#dc2626", ls=":", lw=0.9, label=r"low ($\ell\leq 0.67$)")
    ax.set_xlabel(r"Lift $\ell_j = p_j / \bar{p}$", labelpad=1)
    ax.set_ylabel("# prototypes", labelpad=1)
    n_high = int((lifts >= 1.5).sum())
    n_low = int((lifts <= 0.67).sum())
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_title(f"high={n_high}   mid={64 - n_high - n_low}   low={n_low}", pad=15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False,
              fontsize=5.4, columnspacing=0.7, handlelength=1.3, handletextpad=0.3)
    fig.tight_layout()
    save(fig, "fig_lift_hist")


def fig_louo():
    users = ["L1\n($n{=}293$)", "L2\n($n{=}468$)", "L3\n($n{=}298$)",
             "L4\n($n{=}675$)", "L5\n($n{=}792$)"]
    zs = [63.8, 55.8, 61.7, 63.1, 46.3]
    arch = [58.7, 86.8, 69.8, 78.2, 80.8]
    sig = ["$p{=}.27$", "$p{<}10^{-22}$", "$p{=}.04$", "$p{<}10^{-12}$", "$p{<}10^{-44}$"]
    x = np.arange(len(users))
    w = 0.36
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    b1 = ax.bar(x - w / 2, zs, w, color=C_ZS, edgecolor="black", linewidth=0.4, label="ZS")
    b2 = ax.bar(x + w / 2, arch, w, color=C_ARCH0, edgecolor="black", linewidth=0.4,
                label=r"SIMPL-LOUO ($\lambda_{\mathrm{cal}}{=}0$)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0,
                    f"{b.get_height():.1f}", ha="center", fontsize=6)
    for xi, s in zip(x, sig):
        ax.text(xi, 97, s, ha="center", fontsize=6, color="#374151")
    ax.set_xticks(x)
    ax.set_xticklabels(users, fontsize=7)
    ax.set_ylabel("When Acc (%)")
    ax.set_ylim(35, 103)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False)
    fig.tight_layout()
    save(fig, "fig_louo")


if __name__ == "__main__":
    fig_main_bars()
    fig_cold_start()
    fig_lift_hist()
    fig_louo()
