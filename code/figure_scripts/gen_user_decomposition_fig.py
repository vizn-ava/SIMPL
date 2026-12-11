#!/usr/bin/env python3
"""Prototype decomposition of user behavior: intent mixtures across users and the decomposition of one user's trajectory over time."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("SIMPL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figure_scripts"))
from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402
from gen_appendix_assets import CARD_EN  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
FIG = ROOT / "figures"

plt.rcParams.update({
    "font.size": 6.5, "axes.titlesize": 7.2, "pdf.fonttype": 42,
    "figure.dpi": 200,
})

N_USERS = 3
MIN_SHARE = 0.03
TOP_PER_USER = 5


def short(s: str, n: int = 26) -> str:
    s = str(s).replace("\\&", "&")
    return s if len(s) <= n else s[: n - 1] + "\u2026"


def _load():
    pool = load_pool()
    by: dict = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    for u in by:
        by[u] = sorted(by[u], key=lambda x: x["timestamp"])

    emb = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")
    base = PA / "ga_sae_official"
    meta = json.load(open(base / "meta.json", encoding="utf-8"))
    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(torch.load(base / "gasae_official.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    cards = json.load(open(base / "pattern_cards.json", encoding="utf-8"))

    def encode(sids):
        X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        with torch.no_grad():
            return model.encode(torch.from_numpy(X), sparsify=True).numpy()

    return by, encode, meta["n_proto"], cards


def main() -> None:
    by, encode, K, cards = _load()
    ranked = sorted(by, key=lambda u: -len(by[u]))
    alias = {u: f"U{i:02d}" for i, u in enumerate(ranked, 1)}
    users = ranked[:N_USERS]

    dists = {u: encode([s["sid"] for s in by[u]]).mean(0) for u in users}

    top_set = sorted({int(j) for u in users for j in np.argsort(-dists[u])[:TOP_PER_USER]})
    cmap = plt.get_cmap("tab20")
    color = {j: cmap(i % 20) for i, j in enumerate(top_set)}
    OTHER = "#d1d5db"

    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.26)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    for row, u in enumerate(users):
        d = dists[u]
        left = 0.0
        for j in np.argsort(-d):
            if d[j] < MIN_SHARE:
                break
            ax_a.barh(row, d[j], left=left, color=color.get(int(j), OTHER),
                      edgecolor="white", lw=0.4)
            if d[j] > 0.08:
                ax_a.text(left + d[j] / 2, row, f"{d[j]*100:.0f}%", ha="center",
                          va="center", fontsize=4.6, color="#111827")
            left += float(d[j])
        if left < 1.0:
            ax_a.barh(row, 1.0 - left, left=left, color=OTHER,
                      edgecolor="white", lw=0.4)
    ax_a.set_yticks(range(len(users)))
    ax_a.set_yticklabels([f"user {alias[u]}" for u in users], fontsize=6)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1)
    ax_a.set_xlabel("share of activity", fontsize=6)
    ax_a.set_title("(a) per-user intent decomposition", fontsize=7)
    for sp in ("top", "right", "left"):
        ax_a.spines[sp].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=color[j]) for j in top_set]
    labels = [short(CARD_EN.get(j, f"#{j}")) for j in top_set]
    ax_a.legend(handles, labels, fontsize=4.3, loc="upper center",
                bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False,
                handlelength=1.0, handleheight=1.0, labelspacing=0.3,
                columnspacing=0.8)

    u = users[0]
    W = encode([s["sid"] for s in by[u]])
    top1 = W.argmax(1)
    n = len(top1)
    for t in range(n):
        ax_b.axvspan(t, t + 1, ymin=0.62, ymax=1.0,
                     color=color.get(int(top1[t]), OTHER), lw=0)
    keep = [j for j in np.argsort(-dists[u]) if int(j) in top_set][:6]
    win = max(3, n // 40)
    kernel = np.ones(win) / win
    stack = np.zeros(n)
    xs = np.arange(n)
    for j in keep:
        series = W[:, j]
        smooth = np.convolve(series, kernel, mode="same")
        ax_b.fill_between(xs, stack * 0.58, (stack + smooth) * 0.58,
                          color=color.get(int(j), OTHER), lw=0, alpha=0.9)
        stack = stack + smooth
    ax_b.axhline(0.60, color="#9ca3af", lw=0.4)
    ax_b.text(0.01, 0.98, "top-1 intent", transform=ax_b.transAxes,
              fontsize=4.8, va="top", color="#374151")
    ax_b.text(0.01, 0.54, "intent mix (smoothed)", transform=ax_b.transAxes,
              fontsize=4.8, va="top", color="#374151")
    ax_b.set_xlim(0, n)
    ax_b.set_ylim(0, 1)
    ax_b.set_yticks([])
    ax_b.set_xlabel(f"decision points over time  (user {alias[u]})", fontsize=6)
    ax_b.set_title("(b) one trajectory decomposed into named intents", fontsize=7)
    for sp in ("top", "right", "left"):
        ax_b.spines[sp].set_visible(False)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_user_decomp.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_user_decomp.png", bbox_inches="tight", dpi=220)
    print("saved fig_user_decomp")


if __name__ == "__main__":
    main()
