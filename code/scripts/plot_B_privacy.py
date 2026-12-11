"""Exploratory figures: behavioral fingerprinting."""
import sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_dict import load_dictionary
from sklearn.metrics.pairwise import cosine_similarity

FIGDIR = ROOT / "research" / "figures" / "B_privacy"
FIGDIR.mkdir(parents=True, exist_ok=True)
DICT_DIR = ROOT / "outputs" / "torch_dict"
SEG_FILE = ROOT / "outputs" / "segments_L64.csv"

for name in ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]:
    try:
        fp = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        if fp and "ttf" in fp.lower():
            plt.rcParams["font.family"] = name
            break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False

_, R = load_dictionary(DICT_DIR)
K, N = R.shape
segs = pd.read_csv(SEG_FILE).sort_values("segment_id").reset_index(drop=True)
assert len(segs) == N
lab_df = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
lab_map = dict(zip(lab_df["atom_id"], lab_df["label"]))

persons = segs["participant"].unique()
P = len(persons)
p2i = {p: i for i, p in enumerate(persons)}
labels = np.array([p2i[p] for p in segs["participant"]])

def build_hist(seg_idxs):
    v = R[:, seg_idxs].mean(axis=1)
    s = v.sum()
    return v / s if s > 0 else v

def rank1_acc(gallery_h, probe_h, g_lab, p_lab):
    sim = cosine_similarity(probe_h, gallery_h)
    pred = g_lab[sim.argmax(axis=1)]
    return (pred == p_lab).mean()

probe_ns = [1, 2, 3, 4, 5, 8, 12, 16]
means, stds = [], []
for n_probe in probe_ns:
    accs = []
    for seed in range(15):
        rng = np.random.default_rng(seed)
        gh, ph, gl, pl = [], [], [], []
        for p in persons:
            idx = np.where(labels == p2i[p])[0].copy()
            if len(idx) < n_probe + 2:
                continue
            rng.shuffle(idx)
            gh.append(build_hist(idx[n_probe:]))
            ph.append(build_hist(idx[:n_probe]))
            gl.append(p2i[p]); pl.append(p2i[p])
        if len(gh) < 3:
            continue
        accs.append(rank1_acc(np.stack(gh), np.stack(ph), np.array(gl), np.array(pl)))
    means.append(np.mean(accs))
    stds.append(np.std(accs))

means, stds = np.array(means), np.array(stds)
random_base = 1 / P

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.fill_between(probe_ns, means - stds, np.minimum(means + stds, 1.0),
                alpha=0.18, color="#1f77b4")
ax.plot(probe_ns, means, "o-", color="#1f77b4", lw=2.2, ms=7, label="Rank-1 识别率")
ax.axhline(random_base, ls="--", color="gray", lw=1.4, label=f"随机基线 ({random_base:.3f})")
ax.axhline(0.9, ls=":", color="#d62728", lw=1.2, alpha=0.7)
ax.set_xlabel("探针段数（每人用于查询的段数）", fontsize=12)
ax.set_ylabel("Rank-1 识别率", fontsize=12)
ax.set_title("仅凭少量行为历史即可高精度识别用户", fontsize=13)
ax.set_xticks(probe_ns)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)

for i, (n, m) in enumerate(zip(probe_ns, means)):
    if n in [1, 2, 3, 12]:
        ax.annotate(f"{m:.1%}", (n, m), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9.5, color="#1f77b4")
fig.tight_layout()
fig.savefig(FIGDIR / "B1_sample_curve.png", dpi=160)
plt.close()
print("B1 done")

scales = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
dp_accs = []
for scale in scales:
    accs = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        gh, ph, gl, pl = [], [], [], []
        for p in persons:
            idx = np.where(labels == p2i[p])[0].copy()
            if len(idx) < 4:
                continue
            rng.shuffle(idx)
            cut = max(1, len(idx) // 2)
            R_noisy = R + rng.laplace(0, scale, R.shape) if scale > 0 else R.copy()
            R_noisy = np.clip(R_noisy, 0, None)
            gh.append(build_hist(idx[:cut]))
            ph_v = R_noisy[:, idx[cut:]].mean(axis=1)
            s = ph_v.sum()
            ph.append(ph_v / s if s > 0 else ph_v)
            gl.append(p2i[p]); pl.append(p2i[p])
        accs.append(rank1_acc(np.stack(gh), np.stack(ph), np.array(gl), np.array(pl)))
    dp_accs.append(np.mean(accs))

mean_R_val = R.mean()

fig, ax1 = plt.subplots(figsize=(7, 4.5))
color_acc = "#1f77b4"
color_snr = "#ff7f0e"
ax1.plot(scales, dp_accs, "s-", color=color_acc, lw=2.2, ms=7, label="Rank-1 识别率")
ax1.axhline(random_base, ls="--", color="gray", lw=1.4, label=f"随机基线 ({random_base:.3f})")
ax1.set_xscale("symlog", linthresh=0.01)
ax1.set_xlabel("Laplace噪声尺度 λ（对数轴）", fontsize=12)
ax1.set_ylabel("Rank-1 识别率", fontsize=12, color=color_acc)
ax1.set_ylim(0, 1.05)
ax1.set_title("差分隐私需要极大噪声才能破坏行为指纹", fontsize=13)

for s, a in zip(scales, dp_accs):
    if s in [0.0, 0.05, 0.5]:
        ax1.annotate(f"λ={s}\n{a:.1%}", (s, a), textcoords="offset points",
                     xytext=(8, -18), fontsize=9, color=color_acc)

ax2 = ax1.twinx()
snr = [mean_R_val / (s + 1e-9) for s in scales]
ax2.plot(scales, snr, "^--", color=color_snr, lw=1.5, ms=6, alpha=0.7, label="信噪比(原始均值/λ)")
ax2.set_ylabel("信噪比（数据可用性代理指标）", fontsize=11, color=color_snr)
ax2.set_yscale("log")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper right")
ax1.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "B2_dp_tradeoff.png", dpi=160)
plt.close()
print("B2 done")

person_means = np.zeros((P, K))
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    person_means[p2i[p]] = R[:, idx].mean(axis=1)

between_var = np.var(person_means, axis=0)
within_var = np.zeros(K)
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    within_var += np.var(R[:, idx], axis=1)
within_var /= P
disc = between_var / (within_var + 1e-8)

top_n = 12
top_k = np.argsort(-disc)[:top_n]
top_disc = disc[top_k]
top_labels = [lab_map.get(k, f"#{k}")[:12] for k in top_k]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(range(top_n), top_disc[::-1],
               color=plt.cm.Blues(np.linspace(0.4, 0.85, top_n)))
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_labels[::-1], fontsize=10.5)
ax.set_xlabel("区分力（组间方差 / 组内方差）", fontsize=12)
ax.set_title("最有身份标识性的行为原子（Top-12）", fontsize=13)
for bar, val in zip(bars, top_disc[::-1]):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "B3_atom_discriminability.png", dpi=160)
plt.close()
print("B3 done")

def temporal_reid():
    gh, ph, gl, pl = [], [], [], []
    for p in persons:
        idx = np.where(labels == p2i[p])[0]
        if len(idx) < 4:
            continue
        cut = int(len(idx) * 0.6)
        gh.append(build_hist(idx[:cut]))
        ph.append(build_hist(idx[cut:]))
        gl.append(p2i[p]); pl.append(p2i[p])
    return rank1_acc(np.stack(gh), np.stack(ph), np.array(gl), np.array(pl))

def random_reid(seed=42):
    rng = np.random.default_rng(seed)
    gh, ph, gl, pl = [], [], [], []
    for p in persons:
        idx = np.where(labels == p2i[p])[0].copy()
        if len(idx) < 4:
            continue
        rng.shuffle(idx)
        cut = max(1, len(idx)//2)
        h1 = build_hist(idx[:cut])
        h2 = build_hist(idx[cut:])
        if np.isnan(h1).any() or np.isnan(h2).any():
            continue
        gh.append(h1); ph.append(h2)
        gl.append(p2i[p]); pl.append(p2i[p])
    if len(gh) < 2:
        return 0.0
    return rank1_acc(np.stack(gh), np.stack(ph), np.array(gl), np.array(pl))

acc_temporal = temporal_reid()
acc_random = np.mean([random_reid(s) for s in range(10)])
acc_chance = 1/P

categories = ["随机分割\n(理想场景)", "时序分割\n(真实攻击)", "随机猜测\n(基线)"]
values = [acc_random, acc_temporal, acc_chance]
colors = ["#1f77b4", "#d62728", "#aec7e8"]

fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(categories, values, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
            f"{val:.1%}", ha="center", fontsize=13, fontweight="bold")
ax.set_ylim(0, 1.1)
ax.set_ylabel("Rank-1 识别率", fontsize=12)
ax.set_title("即使跨越时间段，行为指纹依然有效", fontsize=13)
ax.axhline(acc_chance, ls="--", color="gray", lw=1.2, alpha=0.6)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "B4_temporal_vs_random.png", dpi=160)
plt.close()
print("B4 done")

print(f"\n[OK] 报告B 所有图片已保存到 {FIGDIR}")
