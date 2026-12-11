#!/usr/bin/env python3
"""Figure 1: single-column VERTICAL teaser.

Story (top -> bottom):
  1. User desktop behavior trace (motivation / data)
  2. Dictionary learning  X ~= D . W  ->  named situational prototypes (+ help rate)
  3. Proactive assistant: inject prototypes -> predict When / What

Designed for one AAAI column (~3.4in wide), compact, minimal whitespace.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 6.5, "font.family": "sans-serif", "pdf.fonttype": 42,
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
})

INK = "#111827"; SUB = "#6b7280"; BORDER = "#d1d5db"
BLUE = "#2563eb"; VIOLET = "#7c3aed"; ARROW = "#6b7280"
# help-rate scale (green = help-seeking, red = interruption-averse)
C_HI = "#16a34a"; C_MID = "#84cc16"; C_LO = "#f59e0b"; C_MIN = "#dc2626"


def rbox(ax, x, y, w, h, fc="white", ec=BORDER, lw=0.8, z=2, rs=0.05, accent=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f"round,pad=0,rounding_size={rs}", fc=fc, ec=ec, lw=lw, zorder=z))
    if accent:
        ax.add_patch(FancyBboxPatch((x, y), 0.06, h,
                     boxstyle=f"round,pad=0,rounding_size=0.02", fc=accent, ec="none", zorder=z + 1))


def darrow(ax, x, y0, y1, color=ARROW, lw=1.5):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=10,
                 color=color, lw=lw, zorder=4))


def rarrow(ax, x0, x1, y, color=ARROW, lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8,
                 color=color, lw=lw, zorder=4))


def matgrid(ax, x, y, w, h, ncol, nrow, palette, ec=BORDER):
    cw, ch = w / ncol, h / nrow
    for r in range(nrow):
        for c in range(ncol):
            v = palette[(r * ncol + c) % len(palette)]
            ax.add_patch(Rectangle((x + c * cw, y + r * ch), cw, ch, fc=v, ec="white", lw=0.4, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=0.8, zorder=4))


def lift_color(l):
    if l >= 1.5: return C_HI
    if l >= 1.0: return C_MID
    if l >= 0.5: return C_LO
    return C_MIN


def main() -> None:
    W, H = 3.4, 5.0
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    cx = W / 2

    # ============ (1) behavior trace ============
    ax.text(cx, 4.86, "User desktop behavior trace", ha="center", fontsize=7.2,
            fontweight="bold", color=INK)
    apps = [("AI chat", VIOLET), ("Slides", C_LO), ("Code", INK), ("Files", BLUE)]
    n = len(apps); x0 = 0.30; span = W - 0.60; xw = span / n
    for i, (t, c) in enumerate(apps):
        xc = x0 + xw * (i + 0.5)
        rbox(ax, xc - 0.31, 4.40, 0.62, 0.34, fc="#f8fafc", z=3)
        ax.add_patch(FancyBboxPatch((xc - 0.31, 4.66), 0.62, 0.08,
                     boxstyle="round,pad=0,rounding_size=0.02", fc=c, ec="none", zorder=4))
        ax.text(xc, 4.53, t, ha="center", va="center", fontsize=5.8, color=INK, zorder=5)
    ax.annotate("", xy=(W - 0.26, 4.28), xytext=(0.26, 4.28),
                arrowprops=dict(arrowstyle="-|>", color=SUB, lw=0.9))
    ax.text(W - 0.24, 4.17, "time", ha="right", fontsize=5.4, color=SUB, style="italic")

    darrow(ax, cx, 4.08, 3.86)
    ax.text(cx + 0.10, 3.97, r"dictionary learning: $X\approx D\cdot W$",
            ha="left", fontsize=6.0, color=BLUE, va="center")

    # ============ (2) factorization ============
    my, mh = 3.24, 0.52
    purples = ["#ede9fe", "#c4b5fd", "#a78bfa", "#7c3aed", "#ddd6fe", "#8b5cf6"]
    golds = ["#fef3c7", "#fcd34d", "#f59e0b", "#fde68a"]
    greens = ["#dcfce7", "#86efac", "#22c55e", "#bbf7d0"]
    matgrid(ax, 0.42, my, 0.60, mh, 4, 4, purples)
    ax.text(0.72, my + mh + 0.04, r"$X$", ha="center", fontsize=7.5, color=INK)
    ax.text(0.72, my - 0.13, "events", ha="center", fontsize=4.9, color=SUB)
    ax.text(1.18, my + mh / 2, r"$\approx$", ha="center", va="center", fontsize=10, color=INK)
    matgrid(ax, 1.36, my, 0.34, mh, 2, 4, golds)
    ax.text(1.53, my + mh + 0.04, r"$D$", ha="center", fontsize=7.5, color=INK)
    ax.text(1.53, my - 0.13, "prototypes", ha="center", fontsize=4.9, color=SUB)
    ax.text(1.84, my + mh / 2, r"$\cdot$", ha="center", va="center", fontsize=10, color=INK)
    matgrid(ax, 2.02, my + mh * 0.30, 0.90, mh * 0.55, 6, 2, greens)
    ax.text(2.47, my + mh + 0.04, r"$W$", ha="center", fontsize=7.5, color=INK)
    ax.text(2.47, my - 0.13, "sparse codes", ha="center", fontsize=4.9, color=SUB)

    # ============ prototype cards ============
    cards = [("Coding beside LLM", 2.1),
             ("Multi-source research", 1.2),
             ("Task switching", 0.4),
             ("Lock screen", 0.1)]
    cy = 2.88; chh = 0.30; gap = 0.075; cxx = 0.30; cww = W - 0.60
    for name, lift in cards:
        col = lift_color(lift)
        rbox(ax, cxx, cy, cww, chh, fc="white", z=3, accent=col)
        ax.text(cxx + 0.16, cy + chh / 2, name, ha="left", va="center",
                fontsize=6.2, color=INK, zorder=5)
        # help-rate badge
        bw = 0.52
        ax.add_patch(FancyBboxPatch((cxx + cww - bw - 0.08, cy + 0.05), bw, chh - 0.10,
                     boxstyle="round,pad=0,rounding_size=0.05", fc=col, ec="none", zorder=5))
        ax.text(cxx + cww - bw / 2 - 0.08, cy + chh / 2, f"{lift:.1f}×",
                ha="center", va="center", fontsize=6.0, color="white",
                fontweight="bold", zorder=6)
        cy -= (chh + gap)
    ax.text(cx, cy + 0.02, "intent prototypes (SIMPL)  ·  lift = help rate",
            ha="center", fontsize=5.6, color=SUB, style="italic")

    darrow(ax, cx, cy - 0.14, cy - 0.40)
    ax.text(cx + 0.10, cy - 0.27, "inject to assistant", ha="left", fontsize=6.0,
            color=VIOLET, va="center")

    # ============ (3) proactive assistant ============
    by = cy - 0.42
    # new screen (left)
    rbox(ax, 0.30, by - 0.86, 0.86, 0.80, fc="#0f172a", ec="#0f172a", z=3)
    for i in range(4):
        ax.add_patch(Rectangle((0.42, by - 0.24 - i * 0.15), 0.55 - (i % 2) * 0.12, 0.055,
                     fc="#475569", ec="none", zorder=4))
    ax.text(0.73, by - 0.98, "new screen", ha="center", fontsize=5.4, color=SUB)
    rarrow(ax, 1.20, 1.46, by - 0.46)

    # assistant (mid)
    rbox(ax, 1.50, by - 0.86, 0.66, 0.80, fc="#eef2ff", ec=BLUE, z=3)
    ax.add_patch(Circle((1.83, by - 0.40), 0.16, fc="white", ec=BLUE, lw=1.1, zorder=4))
    ax.text(1.83, by - 0.40, "LLM", ha="center", va="center", fontsize=6.0,
            fontweight="bold", color=BLUE, zorder=5)
    ax.text(1.83, by - 0.98, "proactive\nassistant", ha="center", fontsize=5.2,
            color=SUB, linespacing=1.15)
    rarrow(ax, 2.20, 2.42, by - 0.28)
    rarrow(ax, 2.20, 2.42, by - 0.58)

    # outputs (right)
    rbox(ax, 2.46, by - 0.40, 0.86, 0.34, fc="#ecfdf5", ec=C_HI, z=3)
    ax.text(2.89, by - 0.23, "When: help?", ha="center", va="center",
            fontsize=5.8, color="#065f46", fontweight="bold", zorder=5)
    rbox(ax, 2.46, by - 0.80, 0.86, 0.34, fc="#eff6ff", ec=BLUE, z=3)
    ax.text(2.89, by - 0.63, "What: which?", ha="center", va="center",
            fontsize=5.8, color="#1e3a8a", fontweight="bold", zorder=5)

    fig.savefig(OUT / "fig_teaser.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig_teaser.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    print("saved fig_teaser (vertical single-column)")


if __name__ == "__main__":
    main()
