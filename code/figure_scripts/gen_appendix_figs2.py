#!/usr/bin/env python3
"""Additional appendix figures: t-SNE landscape, dictionary similarity, reliability calibration, and raw-stream volunteer distribution."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def main():
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr_sids, te_sids = [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr_sids += [x["sid"] for x in ss[:cut]]
        te_sids += [x["sid"] for x in ss[cut:]]
    emb = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")

    def pack(sids):
        X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        y = np.array([sid2[s]["label"] for s in sids], float)
        return X, y

    X_tr, y_tr = pack(tr_sids)
    X_te, y_te = pack(te_sids)

    base = PA / "ga_sae_official"
    meta = json.load(open(base / "meta.json", encoding="utf-8"))
    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(torch.load(base / "gasae_official.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    cards = json.load(open(base / "pattern_cards.json", encoding="utf-8"))
    pj = np.zeros(meta["n_proto"])
    for c in cards["cards"]:
        pj[c["proto_id"]] = c["p_help"]

    with torch.no_grad():
        W_tr = model.encode(torch.from_numpy(X_tr), sparsify=True).numpy()
        W_te = model.encode(torch.from_numpy(X_te), sparsify=True).numpy()

    # ---------- 1. t-SNE landscape ----------
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
    Z = TSNE(n_components=2, perplexity=40, init="pca", random_state=0,
             max_iter=600).fit_transform(X_tr[idx])
    top1 = W_tr[idx].argmax(1)
    lift1 = pj[top1] / cards["base_rate"]
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.9))
    cm = plt.get_cmap("tab20")
    ax[0].scatter(Z[:, 0], Z[:, 1], c=[cm(t % 20) for t in top1], s=2, lw=0)
    ax[0].set_title("(a) colored by top-1 prototype (64)")
    ax[0].set_xticks([]); ax[0].set_yticks([])
    norm = matplotlib.colors.Normalize(vmin=0.2, vmax=2.0)
    sc = ax[1].scatter(Z[:, 0], Z[:, 1], c=lift1, cmap="RdYlGn", norm=norm, s=2, lw=0)
    ax[1].set_title("(b) colored by top-1 card lift")
    ax[1].set_xticks([]); ax[1].set_yticks([])
    fig.colorbar(sc, ax=ax[1], fraction=0.045, pad=0.02)
    save(fig, "fig_app_tsne")

    # ---------- 2. dictionary similarity ----------
    D = F.normalize(model.D.detach().cpu().T, dim=1).numpy()  # (K, d)
    S = np.abs(D @ D.T)
    from scipy.cluster.hierarchy import leaves_list, linkage
    order = leaves_list(linkage(1 - S, method="average"))
    Ss = S[order][:, order]
    off = S[~np.eye(len(S), dtype=bool)]
    fig, ax = plt.subplots(figsize=(3.2, 2.7))
    im = ax.imshow(Ss, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"$|d_i^\\top d_j|$, mean off-diag {off.mean():.2f}")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    save(fig, "fig_app_dictsim")
    print(f"offdiag mean={off.mean():.3f} max={off.max():.3f} >0.8: {(off > 0.8).sum() // 2}")

    # ---------- 3. reliability ----------
    p_mix_te = W_te @ pj
    bins = np.linspace(0, 1, 11)
    bi = np.clip(np.digitize(p_mix_te, bins) - 1, 0, 9)
    conf, acc, cnt = [], [], []
    for b in range(10):
        m = bi == b
        if m.sum() < 10:
            continue
        conf.append(p_mix_te[m].mean())
        acc.append(y_te[m].mean())
        cnt.append(int(m.sum()))
    conf, acc = np.array(conf), np.array(acc)
    ece = float(np.sum(np.array(cnt) / len(y_te) * np.abs(conf - acc)))
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
    ax[0].plot([0, 1], [0, 1], "--", c="gray", lw=0.8)
    ax[0].plot(conf, acc, "o-", color="#2563eb", ms=3.5)
    ax[0].set_xlabel("predicted $p_{\\mathrm{mix}}$ (bin mean)")
    ax[0].set_ylabel("empirical positive rate")
    ax[0].set_title(f"(a) Reliability, test (ECE {ece:.03f})")
    ax[1].hist(p_mix_te[y_te == 0], bins=30, alpha=0.6, color="#dc2626", label="label=No", density=True)
    ax[1].hist(p_mix_te[y_te == 1], bins=30, alpha=0.6, color="#059669", label="label=Yes", density=True)
    ax[1].set_xlabel("$p_{\\mathrm{mix}}$"); ax[1].set_ylabel("density")
    ax[1].legend(frameon=False)
    ax[1].set_title("(b) Score separation by true label")
    save(fig, "fig_app_reliability")
    print("ECE", ece)

    # ---------- 4. 28k volunteers ----------
    e28 = pd.read_parquet(PA / "emb28k_raw.parquet")
    ucol = "user" if "user" in e28.columns else ("user_id" if "user_id" in e28.columns else None)
    print("28k cols:", list(e28.columns)[:10], "n=", len(e28))
    if ucol:
        cnt = e28[ucol].value_counts()
        fig, ax = plt.subplots(figsize=(3.4, 1.9))
        ax.bar(range(len(cnt)), cnt.values, color="#93b4f2", width=0.7)
        ax.set_xticks(range(len(cnt)))
        ax.set_xticklabels([f"V{i+1:02d}" for i in range(len(cnt))], rotation=60, fontsize=5.5)
        ax.set_ylabel("raw events")
        ax.set_xlabel("volunteer")
        save(fig, "fig_app_28k")


if __name__ == "__main__":
    main()
