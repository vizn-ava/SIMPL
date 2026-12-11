"""Masked-event reconstruction experiment comparing reconstruction methods."""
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
# X_raw: [884, 32, 1024]
N, L, d = X_raw.shape
print(f"    X_raw: {N}段 × {L}事件 × {d}维")

_, R_orig = load_dictionary(DICT_DIR)          # R: [32, 884]
D_pt  = torch.load(DICT_DIR / "D_global.pth", weights_only=False)   # [svd_dim, K]
D_np  = D_pt.numpy()                           # [883, 32]
K     = D_np.shape[1]

X_flat = X_raw.reshape(N, L * d)              # [884, 32768]
svd_dim = D_np.shape[0]                        # 883
print(f"[*] 拟合SVD（dim={svd_dim}）...")
svd = TruncatedSVD(n_components=svd_dim, random_state=0)
T_full = svd.fit_transform(X_flat)

def mask_events(x, k, contiguous=False, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    if contiguous:
        start = rng.integers(0, L - k)
        idx = np.arange(start, start + k)
    else:
        idx = rng.choice(L, k, replace=False)
    x_m = x.copy()
    x_m[idx] = 0.0
    return x_m, idx

def svd_project(x_flat):
    return svd.transform(x_flat.reshape(1, -1))[0]

def svd_inverse(t):
    return svd.inverse_transform(t.reshape(1, -1))[0]

def dict_reconstruct(x_masked_flat, lambda_sparse=0.3, n_iter=300, lr=0.05):
    t_obs = svd_project(x_masked_flat)                 # [883]
    r = torch.zeros(K, requires_grad=True)
    D_t = torch.from_numpy(D_np).float()               # [883, K]
    t_t = torch.from_numpy(t_obs).float()              # [883]

    opt = torch.optim.Adam([r], lr=lr)
    for _ in range(n_iter):
        r_pos = torch.nn.functional.softplus(r)
        recon = D_t @ r_pos                            # [883]
        loss  = ((recon - t_t) ** 2).sum() + lambda_sparse * r_pos.sum()
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        r_pos  = torch.nn.functional.softplus(r).numpy()
        t_hat  = D_np @ r_pos                          # [883]
    x_hat = svd_inverse(t_hat)                        # [32768]
    return x_hat.reshape(L, d)

def eval_reconstruction(x_orig, x_hat, mask_idx):
    orig_m = x_orig[mask_idx]                          # [k, d]
    hat_m  = x_hat[mask_idx]
    mse    = np.mean((orig_m - hat_m) ** 2)
    cos    = cosine_similarity(orig_m, hat_m).diagonal().mean()
    return mse, cos

mask_ratios = [0.1, 0.2, 0.3, 0.5, 0.7]
mask_ks     = [max(1, int(L * r)) for r in mask_ratios]
n_test      = 80
n_seeds     = 3

global_mean_vec = X_flat.mean(axis=0).reshape(L, d)   # [32, 1024]

methods = ["字典学习重构", "本段均值填充", "全局均值填充", "KNN填充", "零填充"]
results = {m: {"mse": [], "cos": []} for m in methods}

print("\n[*] 开始实验（随机遮蔽模式）...")
for ki, k in enumerate(mask_ks):
    ratio = mask_ratios[ki]
    mse_list = {m: [] for m in methods}
    cos_list  = {m: [] for m in methods}

    rng_sel = np.random.default_rng(0)
    test_ids = rng_sel.choice(N, n_test, replace=False)

    for seg_id in test_ids:
        x_orig = X_raw[seg_id]                         # [32, 1024]
        t_orig_full = T_full[seg_id]

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            x_m, midx = mask_events(x_orig, k, contiguous=False, rng=rng)
            x_m_flat = x_m.reshape(-1)

            x_hat_A = dict_reconstruct(x_m_flat)
            mA, cA = eval_reconstruction(x_orig, x_hat_A, midx)
            mse_list["字典学习重构"].append(mA)
            cos_list["字典学习重构"].append(cA)

            obs_idx = [i for i in range(L) if i not in midx]
            local_mean = x_m[obs_idx].mean(axis=0) if obs_idx else np.zeros(d)
            x_hat_B = x_m.copy()
            x_hat_B[midx] = local_mean
            mB, cB = eval_reconstruction(x_orig, x_hat_B, midx)
            mse_list["本段均值填充"].append(mB)
            cos_list["本段均值填充"].append(cB)

            x_hat_C = x_m.copy()
            x_hat_C[midx] = global_mean_vec[midx]
            mC, cC = eval_reconstruction(x_orig, x_hat_C, midx)
            mse_list["全局均值填充"].append(mC)
            cos_list["全局均值填充"].append(cC)

            t_obs_proj = svd_project(x_m_flat)
            sims = cosine_similarity(t_obs_proj.reshape(1, -1), T_full)[0]
            sims[seg_id] = -1
            knn_id = sims.argmax()
            x_hat_D = x_m.copy()
            x_hat_D[midx] = X_raw[knn_id][midx]
            mD, cD = eval_reconstruction(x_orig, x_hat_D, midx)
            mse_list["KNN填充"].append(mD)
            cos_list["KNN填充"].append(cD)

            mE, cE = eval_reconstruction(x_orig, x_m, midx)
            mse_list["零填充"].append(mE)
            cos_list["零填充"].append(cE)

    for m in methods:
        results[m]["mse"].append(np.mean(mse_list[m]))
        results[m]["cos"].append(np.mean(cos_list[m]))

    print(f"  遮蔽率 {ratio:.0%}（k={k}）："
          f"  字典={np.mean(mse_list['字典学习重构']):.4f}"
          f"  均值={np.mean(mse_list['本段均值填充']):.4f}"
          f"  KNN={np.mean(mse_list['KNN填充']):.4f}")

print("\n[*] 连续块遮蔽实验...")
results_cont = {m: [] for m in methods[:3]}

for ki, k in enumerate(mask_ks):
    mse_list_c = {m: [] for m in methods[:3]}
    rng_sel = np.random.default_rng(1)
    test_ids = rng_sel.choice(N, min(40, N), replace=False)

    for seg_id in test_ids:
        x_orig = X_raw[seg_id]
        for seed in range(2):
            rng = np.random.default_rng(seed + 10)
            x_m, midx = mask_events(x_orig, k, contiguous=True, rng=rng)
            x_m_flat = x_m.reshape(-1)
            obs_idx = [i for i in range(L) if i not in midx]
            local_mean = x_m[obs_idx].mean(axis=0) if obs_idx else np.zeros(d)
            global_m_v = global_mean_vec[midx]

            x_hat_A = dict_reconstruct(x_m_flat)
            mse_list_c["字典学习重构"].append(eval_reconstruction(x_orig, x_hat_A, midx)[0])
            x_hat_B = x_m.copy(); x_hat_B[midx] = local_mean
            mse_list_c["本段均值填充"].append(eval_reconstruction(x_orig, x_hat_B, midx)[0])
            x_hat_C = x_m.copy(); x_hat_C[midx] = global_m_v
            mse_list_c["全局均值填充"].append(eval_reconstruction(x_orig, x_hat_C, midx)[0])

    for m in methods[:3]:
        results_cont[m].append(np.mean(mse_list_c[m]))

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

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

ax = axes[0]
for i, m in enumerate(methods):
    ax.plot([r*100 for r in mask_ratios], results[m]["mse"],
            color=colors[i], marker=markers[i], lw=2, ms=7, label=m)
ax.set_xlabel("遮蔽率（%）", fontsize=12)
ax.set_ylabel("MSE（遮蔽位置）", fontsize=12)
ax.set_title("重构误差 vs 遮蔽率\n（随机遮蔽模式）", fontsize=12)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1]
for i, m in enumerate(methods):
    ax.plot([r*100 for r in mask_ratios], results[m]["cos"],
            color=colors[i], marker=markers[i], lw=2, ms=7, label=m)
ax.set_xlabel("遮蔽率（%）", fontsize=12)
ax.set_ylabel("余弦相似度（遮蔽位置）", fontsize=12)
ax.set_title("语义保留度 vs 遮蔽率\n（随机遮蔽模式）", fontsize=12)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[2]
x = np.arange(len(mask_ratios))
w = 0.2
for i, m in enumerate(methods[:3]):
    ax.bar(x + i*w - w, results[m]["mse"], w, label=f"{m}（随机）",
           color=colors[i], alpha=0.75)
    ax.bar(x + i*w - w + w*3.2, results_cont[m], w, label=f"{m}（连续块）",
           color=colors[i], alpha=0.4, hatch="//")
ax.set_xticks(x + w/2)
ax.set_xticklabels([f"{r:.0%}" for r in mask_ratios], fontsize=10)
ax.set_xlabel("遮蔽率", fontsize=12)
ax.set_ylabel("MSE", fontsize=12)
ax.set_title("随机遮蔽 vs 连续块遮蔽\n（MSE越低越好）", fontsize=12)
ax.legend(fontsize=7.5, ncol=2)
ax.grid(axis="y", alpha=0.3)

fig.suptitle("遮蔽事件重构实验：字典学习 vs 基线方法", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(FIGDIR / "recon_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\n[OK] 图已保存：{FIGDIR}/recon_comparison.png")

print("\n===== 结果汇总（随机遮蔽，MSE） =====")
print(f"{'遮蔽率':>8}", end="")
for m in methods:
    print(f"  {m[:6]:>8}", end="")
print()
for ki, ratio in enumerate(mask_ratios):
    print(f"{ratio:>7.0%} ", end="")
    for m in methods:
        print(f"  {results[m]['mse'][ki]:>8.4f}", end="")
    print()
