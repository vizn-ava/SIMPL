"""Masked-event reconstruction experiment (v2, event-level masking)."""
import sys, warnings
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_dict import load_dictionary

FIGDIR = ROOT / "research" / "figures" / "reconstruction"
FIGDIR.mkdir(parents=True, exist_ok=True)
DICT_DIR = ROOT / "outputs" / "torch_dict"

print("[*] 加载数据...")
X_raw = np.load(ROOT / "outputs" / "T_global_X_L64.npy").astype(np.float32)
N, L, d = X_raw.shape  # 884, 32, 1024
print(f"    X_raw: {N}段 × {L}事件 × {d}维 | 遮蔽单位=1个事件={d}维")

_, R_orig = load_dictionary(DICT_DIR)   # [32, 884]
D_pt = torch.load(DICT_DIR / "D_global.pth", weights_only=False)
D_np = D_pt.numpy()                     # [883, 32]
K = D_np.shape[1]

X_flat = X_raw.reshape(N, L * d)       # [884, 32768]
svd_dim = D_np.shape[0]
print(f"[*] 拟合SVD（dim={svd_dim}）...")
svd = TruncatedSVD(n_components=svd_dim, random_state=0)
T_full = svd.fit_transform(X_flat)      # [884, 883]

def project_partial(x, obs_idx):
    x_fill = np.zeros_like(x)
    obs_mean = x[obs_idx].mean(axis=0)  # [d]
    x_fill[obs_idx] = x[obs_idx]
    unk_idx = [i for i in range(L) if i not in list(obs_idx)]
    x_fill[unk_idx] = obs_mean
    t = svd.transform(x_fill.reshape(1, -1))[0]   # [883]
    return t

def dict_reconstruct_v3(x, obs_idx, lambda_sparse=0.0):
    from scipy.optimize import nnls
    obs_flat_cols = np.concatenate([np.arange(i*d, (i+1)*d) for i in obs_idx])
    A = DVt_full_np[:, obs_flat_cols]                  # [K, (L-k)*d]
    b = x[obs_idx].reshape(-1).astype(np.float32)      # [(L-k)*d]
    r_pos, _ = nnls(A.T, b)

    t_hat = D_np @ r_pos
    x_hat = svd.inverse_transform(t_hat.reshape(1,-1))[0].reshape(L, d)
    return x_hat, r_pos

def get_dominant_atom(r_vec):
    return int(np.argmax(r_vec))

global_mean_event = X_flat.mean(axis=0).reshape(L, d)  # [32, 1024]

print("[*] 预计算 D@Vt 映射矩阵...")
DVt_full_np = (D_np.T @ svd.components_).astype(np.float32)  # [K, L*d]
print(f"    DVt_full shape: {DVt_full_np.shape}")

mask_ks    = [3, 6, 10, 16, 22]
mask_ratios= [k/L for k in mask_ks]
n_test     = 60
n_seeds    = 3

methods = ["字典学习(v2修正)", "本段均值填充", "全局均值填充", "KNN段填充", "零填充"]
results_mse  = {m: [] for m in methods}
results_cos  = {m: [] for m in methods}
results_atom = {m: [] for m in methods}
results_rcos = {m: [] for m in methods}

print("\n[*] 开始实验...")
rng_sel = np.random.default_rng(0)
test_ids = rng_sel.choice(N, n_test, replace=False)

for ki, k in enumerate(mask_ks):
    mse_buf  = {m: [] for m in methods}
    cos_buf  = {m: [] for m in methods}
    atom_buf = {m: [] for m in methods}
    rcos_buf = {m: [] for m in methods}

    orig_dominant = R_orig.argmax(axis=0)

    for seg_id in test_ids:
        x_orig  = X_raw[seg_id]             # [32, 1024]
        orig_dom = int(orig_dominant[seg_id])

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            mask_idx = rng.choice(L, k, replace=False)
            obs_idx  = np.array([i for i in range(L) if i not in mask_idx])

            x_hat_A, r_A = dict_reconstruct_v3(x_orig, obs_idx)
            mse_A = np.mean((x_orig[mask_idx] - x_hat_A[mask_idx]) ** 2)
            cos_A = cosine_similarity(x_orig[mask_idx], x_hat_A[mask_idx]).diagonal().mean()
            dom_A = get_dominant_atom(r_A)
            r_orig_vec = R_orig[:, seg_id]
            rcos_A = float(cosine_similarity(r_A.reshape(1,-1), r_orig_vec.reshape(1,-1))[0,0])

            mse_buf["字典学习(v2修正)"].append(mse_A)
            cos_buf["字典学习(v2修正)"].append(cos_A)
            atom_buf["字典学习(v2修正)"].append(int(dom_A == orig_dom))
            rcos_buf["字典学习(v2修正)"].append(rcos_A)

            def record(name, x_hat, r_vec):
                mse  = np.mean((x_orig[mask_idx] - x_hat[mask_idx]) ** 2)
                cos  = cosine_similarity(x_orig[mask_idx], x_hat[mask_idx]).diagonal().mean()
                dom  = get_dominant_atom(r_vec)
                rcos = float(cosine_similarity(r_vec.reshape(1,-1), r_orig_vec.reshape(1,-1))[0,0])
                mse_buf[name].append(mse)
                cos_buf[name].append(cos)
                atom_buf[name].append(int(dom == orig_dom))
                rcos_buf[name].append(rcos)

            local_mean = x_orig[obs_idx].mean(axis=0)
            x_hat_B = x_orig.copy(); x_hat_B[mask_idx] = local_mean
            t_B = svd.transform(x_hat_B.reshape(1,-1))[0]
            r_B = np.maximum(D_np.T @ t_B, 0)
            record("本段均值填充", x_hat_B, r_B)

            x_hat_C = x_orig.copy(); x_hat_C[mask_idx] = global_mean_event[mask_idx]
            t_C = svd.transform(x_hat_C.reshape(1,-1))[0]
            r_C = np.maximum(D_np.T @ t_C, 0)
            record("全局均值填充", x_hat_C, r_C)

            t_obs_p = project_partial(x_orig, obs_idx)
            sims = cosine_similarity(t_obs_p.reshape(1,-1), T_full)[0]
            sims[seg_id] = -1
            knn_id = int(sims.argmax())
            x_hat_D = x_orig.copy(); x_hat_D[mask_idx] = X_raw[knn_id][mask_idx]
            t_D = svd.transform(x_hat_D.reshape(1,-1))[0]
            r_D = np.maximum(D_np.T @ t_D, 0)
            record("KNN段填充", x_hat_D, r_D)

            x_hat_E = x_orig.copy(); x_hat_E[mask_idx] = 0.0
            t_E = svd.transform(x_hat_E.reshape(1,-1))[0]
            r_E = np.maximum(D_np.T @ t_E, 0)
            record("零填充", x_hat_E, r_E)

    for m in methods:
        results_mse[m].append(np.mean(mse_buf[m]))
        results_cos[m].append(np.mean(cos_buf[m]))
        results_atom[m].append(np.mean(atom_buf[m]))
        results_rcos[m].append(np.mean(rcos_buf[m]))

    atom_str = "  ".join(f"{m[:4]}:{np.mean(atom_buf[m]):.2f}" for m in methods)
    print(f"  k={k:>2}({k/L:.0%})  原子一致性→ {atom_str}")

for name in ["Microsoft YaHei", "SimHei"]:
    try:
        fp = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        if fp and "ttf" in fp.lower():
            plt.rcParams["font.family"] = name
            break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False

colors  = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
markers = ["o", "s", "^", "D", "x"]
xs = [r * 100 for r in mask_ratios]

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

ax = axes[0]
for i, m in enumerate(methods):
    ax.plot(xs, results_mse[m], color=colors[i], marker=markers[i],
            lw=2, ms=7, label=m)
ax.set_xlabel("遮蔽率（%）", fontsize=12)
ax.set_ylabel("MSE（遮蔽位置，越低越好）", fontsize=12)
ax.set_title("像素级重构误差\n（遮蔽单位=整个事件，1024维）", fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
for i, m in enumerate(methods):
    ax.plot(xs, results_cos[m], color=colors[i], marker=markers[i],
            lw=2, ms=7, label=m)
ax.set_xlabel("遮蔽率（%）", fontsize=12)
ax.set_ylabel("余弦相似度（越高越好）", fontsize=12)
ax.set_title("语义保留度（余弦相似度）\n（遮蔽单位=整个事件）", fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[2]
for i, m in enumerate(methods):
    ax.plot(xs, results_atom[m], color=colors[i], marker=markers[i],
            lw=2.5, ms=8, label=m)
ax.axhline(1/K, ls="--", color="gray", lw=1.2, label=f"随机基线({1/K:.2f})")
ax.set_xlabel("遮蔽率（%）", fontsize=12)
ax.set_ylabel("主导原子一致率（越高越好）", fontsize=12)
ax.set_title("行为语义保留（原子一致性）\n主导行为是否猜对", fontsize=11)
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_ylim(0, 1.05)

ax = axes[3]
for i, m in enumerate(methods):
    ax.plot(xs, results_rcos[m], color=colors[i], marker=markers[i],
            lw=2.5, ms=8, label=m)
ax.axhline(1/K, ls="--", color="gray", lw=1.2, label=f"随机基线")
ax.set_xlabel("遮蔽率（%）", fontsize=12)
ax.set_ylabel("R向量余弦相似度（越高越好）", fontsize=12)
ax.set_title("★ 行为画像相似度（R向量余弦）★\n全32维激活分布的保留程度", fontsize=11)
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_ylim(0, 1.05)

fig.suptitle("遮蔽事件重构实验 v2（事件级遮蔽，整行1024维）", fontsize=14, fontweight="bold")
fig.tight_layout()
out = FIGDIR / "recon_v2_comparison.png"
fig.suptitle("遮蔽事件重构实验 v3（事件级遮蔽，损失在原始空间可观测位置计算）",
             fontsize=13, fontweight="bold")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n[OK] 图已保存：{out}")

for title, res in [("原子一致性", results_atom), ("R向量余弦相似度", results_rcos), ("余弦相似度(事件级)", results_cos)]:
    print(f"\n===== {title} =====")
    print(f"{'遮蔽率':>8}", end="")
    for m in methods: print(f"  {m[:6]:>8}", end="")
    print()
    for ki, ratio in enumerate(mask_ratios):
        print(f"{ratio:>7.0%} ", end="")
        for m in methods: print(f"  {res[m][ki]:>8.3f}", end="")
        print()
