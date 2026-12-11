"""Exploratory figures: behavior vocabulary of the early dictionary."""
import sys, warnings, json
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

FIGDIR = ROOT / "research" / "figures" / "A_vocab"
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
P = len(persons)
p2i = {p: i for i, p in enumerate(persons)}
labels = np.array([p2i[p] for p in segs["participant"]])

selected_segs = []
selected_persons = []
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    sel = idx[:min(10, len(idx))]
    selected_segs.extend(sel.tolist())
    selected_persons.extend([p2i[p]] * len(sel))

R_sub = R[:, selected_segs]   # [K, n_selected]
n_sel = len(selected_segs)

atom_order = np.argsort(-R.mean(axis=1))
R_sorted = R_sub[atom_order, :]

fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(R_sorted, aspect="auto", cmap="YlOrRd",
               vmin=0, vmax=np.percentile(R_sorted, 98))

cum = 0
boundaries = []
for p in persons:
    cnt = sum(1 for x in selected_persons if x == p2i[p])
    cum += cnt
    boundaries.append(cum)

for b in boundaries[:-1]:
    ax.axvline(b - 0.5, color="white", lw=1.5, alpha=0.8)

ax.set_yticks(range(K))
ylabels = [lab_map.get(atom_order[k], f"#{atom_order[k]}")[:10] for k in range(K)]
ax.set_yticklabels(ylabels, fontsize=6.5)
ax.set_xlabel("时间段（按用户分组，竖线为人员边界）", fontsize=11)
ax.set_title("行为原子激活矩阵全景：每列=一个时间段，每行=一个行为原子", fontsize=12)
plt.colorbar(im, ax=ax, label="激活强度", shrink=0.8)
fig.tight_layout()
fig.savefig(FIGDIR / "A1_R_heatmap.png", dpi=130)
plt.close()
print("A1 done")

person_usage = np.zeros((P, K))
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    person_usage[p2i[p]] = R[:, idx].mean(axis=1)

global_mean_per_atom = R.mean(axis=1)
user_coverage = np.array([(person_usage[:, k] > global_mean_per_atom[k]).sum() for k in range(K)])
atom_mean_usage = R.mean(axis=1)

fig, ax = plt.subplots(figsize=(9, 5.5))
scatter_colors = plt.cm.RdYlGn(user_coverage / P)
sc = ax.scatter(atom_mean_usage, user_coverage,
                s=atom_mean_usage * 2000 + 50,
                c=user_coverage, cmap="RdYlGn",
                vmin=0, vmax=P, alpha=0.75, edgecolors="white", lw=0.8)
plt.colorbar(sc, ax=ax, label="覆盖用户数")

for k in range(K):
    lbl = lab_map.get(k, f"#{k}")[:9]
    if user_coverage[k] >= P - 2 or user_coverage[k] <= 2:
        ax.annotate(lbl, (atom_mean_usage[k], user_coverage[k]),
                    fontsize=8, xytext=(5, 3), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.7))

ax.axhline(P * 0.6, ls="--", color="green", lw=1.3, alpha=0.7, label=f"共享阈值（60%用户={int(P*0.6)}人）")
ax.axhline(P * 0.25, ls="--", color="red", lw=1.3, alpha=0.7, label=f"专属阈值（≤25%用户={int(P*0.25)}人）")
ax.set_xlabel("全局平均激活强度", fontsize=12)
ax.set_ylabel("覆盖用户数（该原子显著激活的人数）", fontsize=12)
ax.set_title("行为原子的共享性分析：普适行为 vs 个人专属行为", fontsize=13)
ax.legend(fontsize=10)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIGDIR / "A2_shared_vs_personal.png", dpi=160)
plt.close()
print("A2 done")

atom_usage = R.mean(axis=1)
order = np.argsort(-atom_usage)
labels_ordered = [lab_map.get(k, f"#{k}")[:14] for k in order]
usage_ordered = atom_usage[order]
coverage_ordered = user_coverage[order]

cmap = plt.cm.get_cmap("RdYlGn")
bar_colors = [cmap(c / P) for c in coverage_ordered]

fig, ax = plt.subplots(figsize=(10, 9))
bars = ax.barh(range(K), usage_ordered[::-1], color=bar_colors[::-1], alpha=0.85)
ax.set_yticks(range(K))
ax.set_yticklabels(labels_ordered[::-1], fontsize=9)
ax.set_xlabel("平均激活强度（越高=全局越活跃）", fontsize=11)
ax.set_title("全部行为原子使用排名\n（颜色越绿=覆盖用户越广，越红=越个性化）", fontsize=12)

sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=plt.Normalize(0, P))
sm.set_array([])
plt.colorbar(sm, ax=ax, label="覆盖用户数", shrink=0.5)
fig.tight_layout()
fig.savefig(FIGDIR / "A3_atom_ranking.png", dpi=150)
plt.close()
print("A3 done")

coact_file = ROOT / "outputs" / "torch_dict" / "higher_order_coactivation.csv"
if coact_file.exists():
    coact = pd.read_csv(coact_file)
    top16 = np.argsort(-atom_usage)[:16]
    coact_mat = np.zeros((16, 16))
    coact_col = "co_count" if "co_count" in coact.columns else coact.columns[-1]
    atom_a_col = "atom_a" if "atom_a" in coact.columns else coact.columns[0]
    atom_b_col = "atom_b" if "atom_b" in coact.columns else coact.columns[1]
    t16 = set(top16.tolist())
    for _, row in coact.iterrows():
        a, b = int(row[atom_a_col]), int(row[atom_b_col])
        if a in t16 and b in t16:
            ai = top16.tolist().index(a)
            bi = top16.tolist().index(b)
            coact_mat[ai, bi] = row[coact_col]
            coact_mat[bi, ai] = row[coact_col]

    top16_labels = [lab_map.get(k, f"#{k}")[:9] for k in top16]
    fig, ax = plt.subplots(figsize=(9, 8))
    mask_diag = np.eye(16, dtype=bool)
    coact_disp = coact_mat.copy()
    coact_disp[mask_diag] = 0
    im = ax.imshow(coact_disp, cmap="Blues", aspect="auto")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.set_xticklabels(top16_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(top16_labels, fontsize=9)
    ax.set_title("跨域行为共激活矩阵（Top-16活跃原子）\n颜色越深=两种行为越常同框", fontsize=12)
    plt.colorbar(im, ax=ax, label="共激活次数")
    fig.tight_layout()
    fig.savefig(FIGDIR / "A4_coactivation_matrix.png", dpi=150)
    plt.close()
    print("A4 done")
else:
    print("A4 skipped (no coactivation file)")

print(f"\n[OK] 报告A 所有图片已保存到 {FIGDIR}")
