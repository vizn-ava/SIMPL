"""Exploratory figures: behavior state transitions."""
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

FIGDIR = ROOT / "research" / "figures" / "D_statemachine"
FIGDIR.mkdir(parents=True, exist_ok=True)
DICT_DIR = ROOT / "outputs" / "torch_dict"
SEG_FILE = ROOT / "outputs" / "segments_L64.csv"

for name in ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei"]:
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
lab_df = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
lab_map = dict(zip(lab_df["atom_id"], lab_df["label"]))
dominant = R.argmax(axis=0)

persons = segs["participant"].unique()
trans = np.zeros((K, K), dtype=float)
for p in persons:
    idx = segs.index[segs["participant"] == p].tolist()
    for a, b in zip(idx[:-1], idx[1:]):
        trans[dominant[a], dominant[b]] += 1

row_sum = trans.sum(axis=1, keepdims=True)
trans_prob = np.divide(trans, row_sum, out=np.zeros_like(trans), where=row_sum > 0)
self_trans = np.diag(trans_prob)
out_entropy = -(trans_prob * np.log(trans_prob + 1e-9)).sum(axis=1)
atom_freq = np.bincount(dominant, minlength=K) / N

top20 = np.argsort(-atom_freq)[:20]
sub_trans = trans_prob[np.ix_(top20, top20)]
top20_labels = [lab_map.get(k, f"#{k}")[:8] for k in top20]

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(sub_trans, cmap="hot_r", vmin=0, vmax=sub_trans.max())
ax.set_xticks(range(20))
ax.set_yticks(range(20))
ax.set_xticklabels(top20_labels, rotation=45, ha="right", fontsize=8.5)
ax.set_yticklabels(top20_labels, fontsize=8.5)
ax.set_title("行为原子转移概率矩阵（Top-20 活跃原子）\n行=来源，列=去向，颜色越深=转移概率越高", fontsize=12)
plt.colorbar(im, ax=ax, label="转移概率")

for i in range(20):
    if sub_trans[i, i] > 0.25:
        rect = plt.Rectangle((i-0.5, i-0.5), 1, 1, fill=False, edgecolor="#00bfff", lw=2)
        ax.add_patch(rect)

fig.tight_layout()
fig.savefig(FIGDIR / "D1_transition_matrix.png", dpi=150)
plt.close()
print("D1 done")

fig, ax = plt.subplots(figsize=(9, 6.5))
active_mask = atom_freq > 0.005
sc = ax.scatter(
    out_entropy[active_mask],
    self_trans[active_mask],
    s=atom_freq[active_mask] * 3000,
    c=atom_freq[active_mask],
    cmap="viridis", alpha=0.72, edgecolors="white", linewidth=0.8
)
plt.colorbar(sc, ax=ax, label="使用频率")

for k in range(K):
    if not active_mask[k]:
        continue
    lbl = lab_map.get(k, f"#{k}")[:10]
    if self_trans[k] > 0.28 or out_entropy[k] > 2.7:
        offset = (8, 5) if out_entropy[k] < 2.5 else (-5, 8)
        ax.annotate(lbl, (out_entropy[k], self_trans[k]),
                    fontsize=8.5, xytext=offset,
                    textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.8))

ax.axhline(0.25, ls="--", color="#d62728", lw=1.2, alpha=0.7, label="吸引子阈值(0.25)")
ax.axvline(2.7, ls="--", color="#1f77b4", lw=1.2, alpha=0.7, label="桥接阈值(熵>2.7)")

ax.text(1.2, 0.35, "吸引子\n（持续专注）", fontsize=10, color="#d62728", alpha=0.7)
ax.text(2.85, 0.05, "桥接态\n（转换枢纽）", fontsize=10, color="#1f77b4", alpha=0.7)
ax.text(1.2, 0.05, "普通过渡态", fontsize=9, color="gray", alpha=0.6)
ax.text(2.85, 0.35, "多功能态", fontsize=9, color="purple", alpha=0.6)

ax.set_xlabel("出度熵（越大=连接越多样，越像桥接）", fontsize=12)
ax.set_ylabel("自转移概率（越大=越容易持续，越像吸引子）", fontsize=12)
ax.set_title("行为原子的角色分布：吸引子 vs 桥接态\n（气泡大小=使用频率）", fontsize=13)
ax.legend(fontsize=10)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIGDIR / "D2_attractor_bridge.png", dpi=160)
plt.close()
print("D2 done")

trans_off = trans.copy()
np.fill_diagonal(trans_off, 0)
flat_idx = np.argsort(-trans_off.ravel())[:12]
pairs_i, pairs_j = np.unravel_index(flat_idx, (K, K))

pair_labels = []
pair_counts = []
pair_probs = []
for i, j in zip(pairs_i, pairs_j):
    src = lab_map.get(i, f"#{i}")[:10]
    dst = lab_map.get(j, f"#{j}")[:10]
    pair_labels.append(f"{src}\n→{dst}")
    pair_counts.append(int(trans[i, j]))
    pair_probs.append(trans_prob[i, j])

fig, ax = plt.subplots(figsize=(9, 5.5))
y_pos = range(len(pair_labels))
bars = ax.barh(list(y_pos), pair_counts,
               color=plt.cm.Oranges(np.linspace(0.4, 0.9, len(pair_labels))))
for bar, prob, cnt in zip(bars, pair_probs, pair_counts):
    ax.text(cnt + 0.2, bar.get_y() + bar.get_height()/2,
            f"{cnt}次  p={prob:.2f}", va="center", fontsize=8.5)
ax.set_yticks(list(y_pos))
ax.set_yticklabels(pair_labels[::-1][::-1], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("转移次数", fontsize=12)
ax.set_title("最频繁的跨原子行为转移（已去除自循环）", fontsize=13)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "D3_top_transitions.png", dpi=160)
plt.close()
print("D3 done")

preds, gts = [], []
for p in persons:
    idx = segs.index[segs["participant"] == p].tolist()
    for a, b in zip(idx[:-1], idx[1:]):
        preds.append(np.argmax(trans_prob[dominant[a]]))
        gts.append(dominant[b])
preds, gts = np.array(preds), np.array(gts)
top1 = (preds == gts).mean()

correct3 = sum(
    1 for a_idx, b_idx in [(segs.index[segs["participant"] == p].tolist()[i],
                             segs.index[segs["participant"] == p].tolist()[i+1])
                            for p in persons
                            for i in range(len(segs.index[segs["participant"] == p].tolist())-1)]
    if dominant[b_idx] in np.argsort(-trans_prob[dominant[a_idx]])[:3]
)
total = len(preds)
top3 = correct3 / total

random_top1 = 1 / K
freq = np.bincount(dominant, minlength=K) / N
majority_top1 = freq.max()
random_top3 = min(3 / K, 1.0)

categories = ["随机\nTop-1", "多数类\nTop-1", "Markov\nTop-1", "Markov\nTop-3"]
values = [random_top1, majority_top1, top1, top3]
colors = ["#aec7e8", "#ffbb78", "#1f77b4", "#d62728"]

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(categories, values, color=colors, width=0.55, edgecolor="white", lw=1.5)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
            f"{val:.1%}", ha="center", fontsize=12, fontweight="bold")
ax.set_ylim(0, min(top3 * 1.4, 1.0))
ax.set_ylabel("准确率", fontsize=12)
ax.set_title("Markov链行为预测 vs 基线方法", fontsize=13)
ax.grid(axis="y", alpha=0.3)

ax.annotate(f"较随机\n提升{top1/random_top1:.0f}×",
            xy=(2, top1), xytext=(2.4, top1 + 0.04),
            fontsize=9.5, color="#1f77b4",
            arrowprops=dict(arrowstyle="->", color="#1f77b4"))
fig.tight_layout()
fig.savefig(FIGDIR / "D4_markov_prediction.png", dpi=160)
plt.close()
print("D4 done")

print(f"\n[OK] 报告D 所有图片已保存到 {FIGDIR}")
