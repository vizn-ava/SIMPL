"""Per-person timeline: dominant-atom color band and atom activation heat map."""
import sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_dict import load_dictionary

FIGDIR = ROOT / "research" / "figures" / "timeline"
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

persons = segs["participant"].unique()
if len(sys.argv) > 1:
    target = sys.argv[1]
    if target not in persons:
        print(f"[!] {target} 不存在，可选：{persons.tolist()}")
        sys.exit(1)
    selected = target
else:
    seg_counts = segs.groupby("participant").size()
    selected = seg_counts.idxmax()

print(f"[*] 绘制人物：{selected}")

p_segs = segs[segs["participant"] == selected].sort_values("segment_id").reset_index(drop=True)
p_idx  = p_segs.index
p_R    = R[:, p_segs["segment_id"].values]   # [K, n_seg]
n_seg  = p_R.shape[1]

dominant = p_R.argmax(axis=0)

time_col = "start_time_first" if "start_time_first" in p_segs.columns else "start_time"
times = pd.to_datetime(p_segs[time_col])
day_labels = times.dt.strftime("%m/%d %H:%M").tolist()

cmap32 = plt.cm.get_cmap("tab20", K)
atom_colors = [cmap32(k) for k in range(K)]

fig = plt.figure(figsize=(max(14, n_seg * 0.4), 11))
gs  = fig.add_gridspec(3, 1, height_ratios=[1.2, 5, 1.2], hspace=0.08)

ax_bar  = fig.add_subplot(gs[0])
ax_heat = fig.add_subplot(gs[1])
ax_llm  = fig.add_subplot(gs[2])

# ───────────────────────────────────────────────────────────────
# ───────────────────────────────────────────────────────────────
for i, d in enumerate(dominant):
    ax_bar.barh(0, 1, left=i, height=0.8, color=atom_colors[d], edgecolor="white", lw=0.4)

step = max(1, n_seg // 30)
for i in range(0, n_seg, step):
    d = dominant[i]
    short = lab_map.get(d, f"#{d}")[:5]
    ax_bar.text(i + 0.5, 0, short, ha="center", va="center",
                fontsize=6.5, color="white",
                fontweight="bold", clip_on=True)

ax_bar.set_xlim(0, n_seg)
ax_bar.set_ylim(-0.5, 0.5)
ax_bar.set_yticks([])
ax_bar.set_xticks([])
ax_bar.set_title(f"志愿者 {selected} 的行为时序图（共 {n_seg} 段，每段32个事件≈约13分钟）",
                 fontsize=13, pad=6)

appeared = sorted(set(dominant.tolist()))
legend_patches = [
    mpatches.Patch(color=atom_colors[k],
                   label=f"#{k} {lab_map.get(k,'?')[:10]}")
    for k in appeared
]
ax_bar.legend(handles=legend_patches, loc="upper right",
              bbox_to_anchor=(1.0, 2.2),
              fontsize=7, ncol=max(1, len(appeared)//5),
              framealpha=0.85, title="行为原子图例")

# ───────────────────────────────────────────────────────────────
# ───────────────────────────────────────────────────────────────
atom_order = np.argsort(-p_R.mean(axis=1))
R_sorted = p_R[atom_order, :]

im = ax_heat.imshow(
    R_sorted,
    aspect="auto",
    cmap="YlOrRd",
    vmin=0,
    vmax=np.percentile(p_R, 97),
    interpolation="nearest"
)
ax_heat.set_yticks(range(K))
ylabels = [f"#{atom_order[k]:>2} {lab_map.get(atom_order[k], '?')[:12]}" for k in range(K)]
ax_heat.set_yticklabels(ylabels, fontsize=7.5)
ax_heat.set_xticks([])
ax_heat.set_ylabel("行为原子（按活跃度排序）", fontsize=10)
plt.colorbar(im, ax=ax_heat, label="激活强度", shrink=0.6, pad=0.01)

for i, d in enumerate(dominant):
    row = atom_order.tolist().index(d)
    ax_heat.plot(i, row, "w.", ms=2.5, alpha=0.6)

# ───────────────────────────────────────────────────────────────
# ───────────────────────────────────────────────────────────────
llm = p_segs["llm_ratio"].values if "llm_ratio" in p_segs.columns else np.zeros(n_seg)
ax_llm.fill_between(range(n_seg), llm, alpha=0.4, color="#1f77b4")
ax_llm.plot(range(n_seg), llm, color="#1f77b4", lw=1.2)
ax_llm.axhline(llm.mean(), ls="--", color="gray", lw=1, label=f"均值={llm.mean():.2f}")
ax_llm.set_xlim(0, n_seg)
ax_llm.set_ylim(0, 1.05)
ax_llm.set_ylabel("LLM使用率", fontsize=9)
ax_llm.legend(fontsize=8, loc="upper right")

tick_step = max(1, n_seg // 20)
tick_pos   = list(range(0, n_seg, tick_step))
tick_labs  = [day_labels[i] for i in tick_pos]
ax_llm.set_xticks(tick_pos)
ax_llm.set_xticklabels(tick_labs, rotation=35, ha="right", fontsize=7.5)
ax_llm.set_xlabel("时间（每格=1段≈13分钟）", fontsize=10)
ax_llm.grid(axis="y", alpha=0.3)

out_file = FIGDIR / f"timeline_{selected}.png"
fig.tight_layout()
fig.savefig(out_file, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] 已保存：{out_file}")

print("\n[*] 绘制所有人对比图 ...")
fig2, axes = plt.subplots(len(persons), 1,
                           figsize=(18, len(persons) * 0.9),
                           sharex=False)
if len(persons) == 1:
    axes = [axes]

for ax, p in zip(axes, sorted(persons)):
    sub = segs[segs["participant"] == p].sort_values("segment_id").reset_index(drop=True)
    sub_R = R[:, sub["segment_id"].values]
    dom   = sub_R.argmax(axis=0)
    ns    = len(dom)
    for i, d in enumerate(dom):
        ax.barh(0, 1, left=i, height=0.8,
                color=atom_colors[d], edgecolor="none")
    ax.set_xlim(0, ns)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([0])
    ax.set_yticklabels([p[:8]], fontsize=8)
    ax.set_xticks([])
    ax.text(ns + 0.5, 0, f"{ns}段", va="center", fontsize=7.5, color="gray")

fig2.suptitle("所有志愿者行为时序对比（颜色=主导行为原子，同色=同类行为）", fontsize=12, y=1.01)

fig2.legend(handles=legend_patches,
            loc="lower center", ncol=8,
            fontsize=7, bbox_to_anchor=(0.5, -0.05),
            title="行为原子图例", framealpha=0.9)

out2 = FIGDIR / "timeline_all_persons.png"
fig2.tight_layout()
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] 已保存：{out2}")
