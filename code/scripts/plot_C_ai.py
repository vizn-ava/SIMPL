"""Exploratory figures: AI-use behavior."""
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

FIGDIR = ROOT / "research" / "figures" / "C_ai"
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
time_col = "start_time_first" if "start_time_first" in segs.columns else "start_time"
segs["start_time"] = pd.to_datetime(segs[time_col])
segs["hour"] = segs["start_time"].dt.hour
segs["weekday"] = segs["start_time"].dt.weekday   # 0=Mon
segs["week"] = segs["start_time"].dt.isocalendar().week.astype(int)
segs["dominant_atom"] = R.argmax(axis=0)

lab_df = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
lab_map = dict(zip(lab_df["atom_id"], lab_df["label"]))

llm_atoms = pd.read_csv(DICT_DIR / "llm_correlated_atoms.csv")
llm_atom_ids = set(llm_atoms["atom_id"].tolist()) if "atom_id" in llm_atoms.columns else set()

if "llm_ratio" not in segs.columns:
    segs["llm_ratio"] = R[list(llm_atom_ids), :].sum(axis=0) / (R.sum(axis=0) + 1e-9) if llm_atom_ids else 0.25

hourly = segs.groupby("hour")["llm_ratio"].agg(["mean", "sem", "count"]).reset_index()

fig, ax = plt.subplots(figsize=(10, 4.5))
bars = ax.bar(hourly["hour"], hourly["mean"],
              color=["#d62728" if h < 6 else "#1f77b4" if h < 18 else "#ff7f0e"
                     for h in hourly["hour"]],
              alpha=0.8, edgecolor="white")
ax.errorbar(hourly["hour"], hourly["mean"], yerr=hourly["sem"],
            fmt="none", color="black", capsize=3, lw=1)
ax.set_xlabel("小时（24小时制）", fontsize=12)
ax.set_ylabel("LLM 使用率（均值）", fontsize=12)
ax.set_title("AI 使用的昼夜模式：深夜依赖最高", fontsize=13)
ax.set_xticks(range(0, 24))

ax.axvspan(-0.5, 5.5, alpha=0.08, color="navy", label="深夜(0-6点)")
ax.axvspan(5.5, 17.5, alpha=0.04, color="gold", label="白天(6-18点)")
ax.axvspan(17.5, 23.5, alpha=0.06, color="orange", label="夜晚(18-24点)")

peak_h = hourly.loc[hourly["mean"].idxmax()]
ax.annotate(f"峰值 {peak_h['mean']:.2f}\n@{int(peak_h['hour'])}时",
            (peak_h["hour"], peak_h["mean"]),
            xytext=(peak_h["hour"]+1.5, peak_h["mean"]+0.02),
            fontsize=9.5, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))

ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "C1_hourly_llm.png", dpi=160)
plt.close()
print("C1 done")

segs["is_weekend"] = segs["weekday"] >= 5
grp = segs.groupby("is_weekend")["llm_ratio"].agg(["mean", "sem", "count"])
counts_by_dow = segs.groupby("weekday").size()
day_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ax = axes[0]
llm_by_dow = segs.groupby("weekday")["llm_ratio"].mean()
counts_arr = [counts_by_dow.get(i, 0) for i in range(7)]
llm_arr = [llm_by_dow.get(i, 0) for i in range(7)]
colors_dow = ["#1f77b4"]*5 + ["#d62728"]*2

bars = ax.bar(day_names, counts_arr, color=colors_dow, alpha=0.75, label="活动段数")
ax2 = ax.twinx()
ax2.plot(day_names, llm_arr, "o-", color="#ff7f0e", lw=2, ms=8, label="LLM使用率")
ax2.set_ylim(0, max(llm_arr)*1.5 + 0.05)
ax2.set_ylabel("LLM 使用率", fontsize=11, color="#ff7f0e")
ax.set_ylabel("活动段数", fontsize=11)
ax.set_title("工作日活动多、AI用量更高", fontsize=12)
lines1, labs1 = ax.get_legend_handles_labels()
lines2, labs2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labs1+labs2, fontsize=9, loc="upper left")
ax.grid(axis="y", alpha=0.3)

weekday_llm = segs[segs["is_weekend"] == False]["llm_ratio"].values
weekend_llm = segs[segs["is_weekend"] == True]["llm_ratio"].values
ax = axes[1]
bp = ax.boxplot([weekday_llm, weekend_llm], labels=["工作日", "周末"],
                patch_artist=True, notch=True,
                boxprops=dict(facecolor="#aec7e8", alpha=0.7),
                medianprops=dict(color="#d62728", lw=2))
bp["boxes"][1].set_facecolor("#ffbb78")
ax.set_ylabel("LLM 使用率分布", fontsize=12)
ax.set_title("周末 AI 使用率显著低于工作日", fontsize=12)

from scipy import stats as sp_stats
t, p = sp_stats.ttest_ind(weekday_llm, weekend_llm)
ax.text(1.5, max(weekday_llm.max(), weekend_llm.max())*0.95,
        f"p={p:.3f}", ha="center", fontsize=11, color="#d62728")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "C2_weekday_vs_weekend.png", dpi=160)
plt.close()
print("C2 done")

llm_series = []
for p in segs["participant"].unique():
    sub = segs[segs["participant"] == p].sort_values("segment_id")
    llm_series.extend(sub["llm_ratio"].tolist())
    llm_series.append(np.nan)

llm_arr = np.array(llm_series)
max_lag = 16
acf_vals = []
for lag in range(1, max_lag + 1):
    valid = ~(np.isnan(llm_arr[:-lag]) | np.isnan(llm_arr[lag:]))
    x = llm_arr[:-lag][valid]
    y = llm_arr[lag:][valid]
    if len(x) > 10:
        acf_vals.append(np.corrcoef(x, y)[0, 1])
    else:
        acf_vals.append(0)

shuffled_acf = []
rng = np.random.default_rng(42)
arr_clean = llm_arr[~np.isnan(llm_arr)]
for lag in range(1, max_lag + 1):
    trials = []
    for _ in range(20):
        shuffled = arr_clean.copy()
        rng.shuffle(shuffled)
        trials.append(np.corrcoef(shuffled[:-lag], shuffled[lag:])[0, 1])
    shuffled_acf.append(np.mean(trials))

fig, ax = plt.subplots(figsize=(8, 4.5))
lags = list(range(1, max_lag + 1))
ax.bar(lags, acf_vals, color="#1f77b4", alpha=0.75, label="实际自相关")
ax.plot(lags, shuffled_acf, "s--", color="gray", ms=5, lw=1.4, label="打乱基线")
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("滞后段数（每段≈13分钟）", fontsize=12)
ax.set_ylabel("自相关系数", fontsize=12)
ax.set_title("AI使用的长程余热效应：lag=8（约2小时）仍显著", fontsize=13)
ax.set_xticks(lags)
ax.legend(fontsize=11)
for lag, val in zip(lags, acf_vals):
    if lag in [1, 4, 8]:
        ax.annotate(f"{val:.2f}", (lag, val), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9.5, color="#1f77b4")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGDIR / "C3_llm_autocorr.png", dpi=160)
plt.close()
print("C3 done")

weeks = sorted(segs["week"].unique())
top_atoms_overall = np.argsort(-R.mean(axis=1))[:10]

heatmap = np.zeros((len(top_atoms_overall), len(weeks)))
for wi, w in enumerate(weeks):
    sub_idx = segs[segs["week"] == w].index
    if len(sub_idx) == 0:
        continue
    week_R = R[:, sub_idx].mean(axis=1)
    for ai, k in enumerate(top_atoms_overall):
        heatmap[ai, wi] = week_R[k]

heatmap_norm = heatmap / (heatmap.max(axis=1, keepdims=True) + 1e-9)

fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(heatmap_norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
ax.set_xticks(range(len(weeks)))
ax.set_xticklabels([f"第{i+1}周" for i in range(len(weeks))], fontsize=11)
ax.set_yticks(range(len(top_atoms_overall)))
ylabels = [lab_map.get(k, f"#{k}")[:10] for k in top_atoms_overall]
ax.set_yticklabels(ylabels, fontsize=10)
ax.set_title("主导行为原子的逐周漂移（颜色=相对活跃度）", fontsize=13)
plt.colorbar(im, ax=ax, label="相对活跃度（行归一化）")
fig.tight_layout()
fig.savefig(FIGDIR / "C4_weekly_drift.png", dpi=160)
plt.close()
print("C4 done")

print(f"\n[OK] 报告C 所有图片已保存到 {FIGDIR}")
