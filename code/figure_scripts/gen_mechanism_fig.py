#!/usr/bin/env python3
"""Earlier full-width mechanism figure (mining stage and reuse stage); not used in the camera-ready paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 6.2, "font.family": "sans-serif", "pdf.fonttype": 42,
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
})

INK = "#111827"
SUB = "#6b7280"
BORDER = "#e5e7eb"
BLUE = "#2563eb"
GREEN = "#059669"
AMBER = "#d97706"
VIOLET = "#7c3aed"
ARROW = "#94a3b8"


def card(ax, x, y, w, h, accent=None, fc="white", z=2):
    ax.add_patch(FancyBboxPatch((x + 0.03, y - 0.03), w, h,
                 boxstyle="round,pad=0,rounding_size=0.06",
                 fc="#0f172a", ec="none", alpha=0.08, zorder=z - 1))
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0,rounding_size=0.06",
                 fc=fc, ec=BORDER, lw=0.8, zorder=z))
    if accent:
        ax.add_patch(FancyBboxPatch((x, y + h - 0.06), w, 0.06,
                     boxstyle="round,pad=0,rounding_size=0.028",
                     fc=accent, ec="none", zorder=z + 1))


def arrow(ax, x0, y0, x1, y1, label=None, color=ARROW, fs=5.4, dy=0.10,
          lw=1.2, rad=0.0, z=4, lab_color=None):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                        color=color, lw=lw, zorder=z, shrinkA=1, shrinkB=1,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center",
                va="bottom", fontsize=fs, style="italic",
                color=lab_color or SUB, zorder=5)


def badge(ax, x, y, n, color, z=6):
    ax.add_patch(Circle((x, y), 0.105, fc=color, ec="white", lw=0.9, zorder=z))
    ax.text(x, y - 0.005, str(n), ha="center", va="center", fontsize=5.6,
            fontweight="bold", color="white", zorder=z + 1)


def pill(ax, x, y, text, fc, tc, fs=5.0, pad=0.06, z=5):
    w = 0.058 * len(text) + 2 * pad
    ax.add_patch(FancyBboxPatch((x, y - 0.10), w, 0.21,
                 boxstyle="round,pad=0,rounding_size=0.10",
                 fc=fc, ec="none", zorder=z))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=z + 1)
    return x + w


def stage_pill(ax, x, y, text, color):
    w = 0.072 * len(text) + 0.24
    ax.add_patch(FancyBboxPatch((x, y - 0.115), w, 0.25,
                 boxstyle="round,pad=0,rounding_size=0.125",
                 fc=color, ec="none", zorder=6))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=6.2,
            fontweight="bold", color="white", zorder=7)
    return x + w


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.38, 3.42))
    ax.set_xlim(0, 10.16)
    ax.set_ylim(0, 4.68)
    ax.axis("off")

    # ---- stage bands ----
    ax.add_patch(FancyBboxPatch((0.02, 2.26), 10.12, 2.38,
                 boxstyle="round,pad=0,rounding_size=0.08",
                 fc="#f5f8ff", ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 10.12, 1.86,
                 boxstyle="round,pad=0,rounding_size=0.08",
                 fc="#f4fbf6", ec="none", zorder=0))
    stage_pill(ax, 0.16, 4.48, "STAGE I · MINE", BLUE)
    ax.text(1.62, 4.48, r"one pass over the stream; labels optional ($\lambda_{cal}$)",
            fontsize=5.4, style="italic", color=SUB, va="center")
    stage_pill(ax, 0.16, 1.74, "STAGE II · REUSE", GREEN)
    ax.text(1.80, 1.74, "encoder & cards frozen; same LLM prompt as all baselines",
            fontsize=5.4, style="italic", color=SUB, va="center")

    # ================= STAGE I =================
    # (1) desktop stream
    card(ax, 0.18, 2.44, 1.92, 1.80, accent=BLUE)
    badge(ax, 0.18, 4.24, 1, BLUE)
    ax.text(0.34, 4.02, "Desktop decision points", fontsize=6.0,
            fontweight="bold", color=INK)
    events = [("#2563eb", "chrome | Gemini:RL"),
              ("#d97706", "PPT  | slides.pptx"),
              ("#059669", "Code | train.py"),
              ("#6b7280", "explorer | data_v2")]
    for i, (c, t) in enumerate(events):
        yy = 3.70 - i * 0.30
        ax.add_patch(Circle((0.44, yy), 0.036, fc=c, ec="none", zorder=4))
        ax.text(0.58, yy, t, fontsize=5.2, family="monospace", va="center",
                color="#374151")
    ax.text(1.14, 2.60, "app · window · history", ha="center",
            fontsize=4.9, style="italic", color=SUB)

    arrow(ax, 2.16, 3.36, 2.72, 3.36, "serialize\n+ embed", dy=0.12)
    ax.text(2.44, 3.14, r"$x\in\mathbb{R}^{1024}$", ha="center", fontsize=5.2,
            color=SUB)

    # (2) SIMPL encoder
    card(ax, 2.78, 2.44, 2.78, 1.80, accent=BLUE)
    badge(ax, 2.78, 4.24, 2, BLUE)
    ax.text(2.94, 4.02, "SIMPL encoder", fontsize=6.0, fontweight="bold",
            color=INK)
    ax.text(4.28, 4.02, "(mirror descent)", fontsize=5.2, style="italic",
            color=SUB)
    # simplex
    tx, ty, s = 2.96, 2.66, 1.22
    verts = np.array([[tx, ty], [tx + s, ty], [tx + s / 2, ty + s * 0.80]])
    ax.add_patch(Polygon(verts, closed=True, fc="#eff6ff", ec="#93c5fd",
                         lw=1.0, zorder=3))
    for f in (1 / 3, 2 / 3):
        for i in range(3):
            p0 = verts[i] + f * (verts[(i + 1) % 3] - verts[i])
            p1 = verts[i] + f * (verts[(i + 2) % 3] - verts[i])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#c7dbfe", lw=0.4,
                    zorder=3)
    bary = np.array([[.34, .33, .33], [.48, .19, .33], [.63, .10, .27],
                     [.77, .05, .18], [.87, .03, .10]])
    traj = bary @ verts
    ax.plot(traj[:, 0], traj[:, 1], "-", color="#dc2626", lw=1.0, zorder=4)
    ax.scatter(traj[:-1, 0], traj[:-1, 1], s=6, color="#dc2626", zorder=5)
    ax.annotate("", xy=traj[-1], xytext=traj[-2],
                arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=1.0),
                zorder=5)
    ax.scatter([traj[-1, 0]], [traj[-1, 1]], s=9, color="#991b1b", zorder=6)
    ax.text(tx + s / 2, 2.52, r"$\mathbf{w}$ on $\Delta^{K-1}$",
            ha="center", fontsize=5.4, color="#1d4ed8")
    # right column: one formula + one property line
    fx = 4.26
    ax.text(fx, 3.66, r"$T\times$ EG steps:", fontsize=5.2, color=SUB)
    ax.text(fx, 3.42,
            r"$\mathbf{w}\!\leftarrow\!\mathbf{w}\odot e^{-\eta D^{\top}(D\mathbf{w}-x)}$",
            fontsize=5.2, color=INK)
    ax.text(fx, 3.06, "64/64 alive", fontsize=5.2, color=SUB)
    ax.text(fx, 2.84, r"top-$k$ at inference", fontsize=5.2, color=SUB)

    arrow(ax, 5.62, 3.36, 6.14, 3.36, "mine\n+ name", dy=0.12)

    # (3) pattern cards (stack)
    badge(ax, 6.20, 4.24, 3, AMBER)
    ax.text(6.36, 4.02, "Auditable prototype cards", fontsize=6.0,
            fontweight="bold", color=INK)
    for off in (0.16, 0.08):
        ax.add_patch(FancyBboxPatch((6.20 + off, 2.52 + off), 2.16, 1.30,
                     boxstyle="round,pad=0,rounding_size=0.06",
                     fc="#fbfbfb", ec=BORDER, lw=0.7, zorder=2))
    card(ax, 6.20, 2.44, 2.16, 1.38, accent=AMBER, z=3)
    ax.text(6.34, 3.56, "#33  RL-paper talk w/ Gemini", fontsize=5.2,
            fontweight="bold", color=INK, zorder=5)
    px = pill(ax, 6.34, 3.26, "p=0.89", "#fef3c7", "#92400e")
    px = pill(ax, px + 0.07, 3.26, "lift 1.9×", "#fee2e2", "#991b1b")
    pill(ax, px + 0.07, 3.26, "supp 118", "#e0e7ff", "#3730a3")
    bx = 6.34
    for v, c in [(.65, "#2563eb"), (.17, "#059669"), (.13, "#d97706")]:
        bw = v * 1.72
        ax.add_patch(FancyBboxPatch((bx, 2.90), bw, 0.12,
                     boxstyle="round,pad=0,rounding_size=0.015", fc=c,
                     ec="none", zorder=5))
        bx += bw + 0.03
    ax.text(6.34, 2.66, "QA 65% · summarize 17% · coding 15%",
            fontsize=4.9, color=SUB, zorder=5)

    arrow(ax, 8.52, 3.36, 8.74, 3.36, color="#a78bfa")

    # (4) scale-up
    card(ax, 8.78, 2.44, 1.10, 1.80, accent=VIOLET)
    ax.text(9.33, 3.96, "Scaled", ha="center", fontsize=6.0,
            fontweight="bold", color=INK)
    ax.text(9.33, 3.62, "13,251 events\n17 users", ha="center", fontsize=5.2,
            color="#374151", linespacing=1.25)
    ax.text(9.33, 3.24, "$\\downarrow$", ha="center", fontsize=7,
            color=VIOLET)
    ax.text(9.33, 2.94, "16 themes\n× 256 protos", ha="center", fontsize=5.2,
            color="#374151", linespacing=1.25)
    ax.text(9.33, 2.60, "all LLM-named", ha="center", fontsize=4.9,
            style="italic", color=SUB)

    # ================= STAGE II =================
    # (5) new screen
    card(ax, 0.18, 0.22, 1.74, 1.24, accent=GREEN)
    badge(ax, 0.18, 1.46, 4, GREEN)
    ax.text(0.34, 1.24, "New screen (test)", fontsize=6.0, fontweight="bold",
            color=INK)
    ax.text(1.05, 0.84, "chrome | Gemini\npaper page", ha="center",
            fontsize=5.2, family="monospace", color="#374151",
            linespacing=1.35)
    ax.text(1.05, 0.40, "gold query hidden", ha="center", fontsize=4.9,
            style="italic", color=SUB)

    arrow(ax, 1.98, 0.84, 2.42, 0.84, "encode", dy=0.10)

    # (6) active cards
    card(ax, 2.48, 0.22, 1.90, 1.24, accent=GREEN)
    badge(ax, 2.48, 1.46, 5, GREEN)
    ax.text(2.64, 1.24, "Active cards (top-$k$)", fontsize=6.0,
            fontweight="bold", color=INK)
    ax.text(2.64, 0.90, "#33 RL-paper", fontsize=5.2,
            family="monospace", color="#374151")
    ax.text(4.24, 0.90, "0.82", fontsize=5.2, family="monospace",
            color=INK, ha="right", fontweight="bold")
    ax.add_patch(FancyBboxPatch((2.64, 0.70), 1.30, 0.09,
                 boxstyle="round,pad=0,rounding_size=0.015",
                 fc="#2563eb", ec="none", zorder=4))
    ax.text(2.64, 0.48, "#12 slides", fontsize=5.2, family="monospace",
            color="#6b7280")
    ax.text(4.24, 0.48, "0.10", fontsize=5.2, family="monospace",
            color="#6b7280", ha="right")
    ax.add_patch(FancyBboxPatch((2.64, 0.28), 0.19, 0.09,
                 boxstyle="round,pad=0,rounding_size=0.015",
                 fc="#93c5fd", ec="none", zorder=4))

    arrow(ax, 4.44, 0.84, 4.88, 0.84, "render", dy=0.10)

    # (7) ArchMemory
    card(ax, 4.94, 0.22, 2.50, 1.24, accent=AMBER, fc="#fffdf6")
    badge(ax, 4.94, 1.46, 6, AMBER)
    ax.text(5.10, 1.24, "intent block (prompt)", fontsize=6.0,
            fontweight="bold", color=INK)
    ax.text(6.86, 1.24, "(grounded-intent)", fontsize=4.9, style="italic",
            color=SUB)
    lines = ["nearest: [RL-paper talk] 82%",
             "P(help|mix) = 86% (prior)",
             "What: ground in CURRENT screen"]
    for i, t in enumerate(lines):
        ax.text(5.10, 0.94 - i * 0.24, t, fontsize=5.0, family="monospace",
                color="#374151")

    arrow(ax, 7.50, 0.84, 7.90, 0.84, "inject", dy=0.12)

    # (8) LLM + outputs
    card(ax, 7.96, 0.22, 0.86, 1.24, accent=GREEN)
    ax.text(8.39, 0.96, "LLM", ha="center", fontsize=6.8, fontweight="bold",
            color=INK)
    ax.text(8.39, 0.62, "matched\nprompt", ha="center", fontsize=4.9,
            style="italic", color=SUB, linespacing=1.25)

    arrow(ax, 8.86, 0.84, 8.98, 0.84)
    ax.text(9.03, 1.14, "When: Yes / No", fontsize=5.2, fontweight="bold",
            color=INK)
    ax.text(9.03, 0.90, r"Acc 67.3 $\rightarrow$ 88.4", fontsize=5.0,
            color=GREEN, fontweight="bold")
    ax.text(9.03, 0.62, "What: intent +", fontsize=5.2, fontweight="bold",
            color=INK)
    ax.text(9.03, 0.40, "grounded query", fontsize=5.2, fontweight="bold",
            color=INK)

    # cross-stage arrow through the inter-band gap
    a = FancyArrowPatch((7.28, 2.42), (6.50, 1.52), arrowstyle="-|>",
                        mutation_scale=9, color=AMBER, lw=1.3, zorder=4,
                        connectionstyle="arc3,rad=0.24")
    ax.add_patch(a)
    ax.text(7.40, 2.02, "nearest intent cards → prompt", fontsize=5.4,
            color="#92400e", ha="left", style="italic")

    fig.savefig(OUT / "fig_mechanism.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_mechanism.png", bbox_inches="tight", dpi=220)
    print("saved fig_mechanism")


if __name__ == "__main__":
    main()
