"""Reconstruction experiment comparing classical methods."""
import sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import OrthogonalMatchingPursuit, Lasso
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import nnls

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_dict import load_dictionary

FIGDIR = ROOT / "research" / "figures" / "reconstruction"
FIGDIR.mkdir(parents=True, exist_ok=True)
DICT_DIR = ROOT / "outputs" / "torch_dict"

for name in ["Microsoft YaHei", "SimHei"]:
    try:
        fp = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        if fp and "ttf" in fp.lower():
            plt.rcParams["font.family"] = name
            break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False

print("[*] 加载数据...", flush=True)
X_raw = np.load(ROOT / "outputs" / "T_global_X_L64.npy").astype(np.float32)
N, L, d = X_raw.shape
print(f"    {N}段 × {L}事件 × {d}维", flush=True)

_, R_orig = load_dictionary(DICT_DIR)
D_np = plt.imread  # placeholder, replaced below
import torch
D_np = torch.load(DICT_DIR / "D_global.pth", weights_only=False).numpy()  # [883, K]
K = D_np.shape[1]

X_flat = X_raw.reshape(N, L * d)
print("[*] 拟合SVD...", flush=True)
svd = TruncatedSVD(n_components=D_np.shape[0], random_state=0)
T_full = svd.fit_transform(X_flat)

print("[*] 预计算 D@Vt...", flush=True)
DVt = (D_np.T @ svd.components_).astype(np.float32)  # [K, L*d]
global_mean_event = X_flat.mean(axis=0).reshape(L, d)

def recon_nnls(x, obs_idx):
    cols = np.concatenate([np.arange(i*d, (i+1)*d) for i in obs_idx])
    A = DVt[:, cols].T          # [(L-k)*d, K]
    b = x[obs_idx].reshape(-1) # [(L-k)*d]
    r, _ = nnls(A, b)
    t = D_np @ r
    return svd.inverse_transform(t.reshape(1,-1))[0].reshape(L, d), r

def recon_omp(x, obs_idx, n_nonzero=6):
    cols = np.concatenate([np.arange(i*d, (i+1)*d) for i in obs_idx])
    A = DVt[:, cols].T          # [(L-k)*d, K]
    b = x[obs_idx].reshape(-1)
    omp = OrthogonalMatchingPursuit(n_nonzero_coefs=n_nonzero, fit_intercept=False)
    omp.fit(A, b)
    r = np.maximum(omp.coef_, 0)
    t = D_np @ r
    return svd.inverse_transform(t.reshape(1,-1))[0].reshape(L, d), r

def recon_lasso(x, obs_idx, alpha=1e-5):
    cols = np.concatenate([np.arange(i*d, (i+1)*d) for i in obs_idx])
    A = DVt[:, cols].T
    b = x[obs_idx].reshape(-1)
    lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=2000, positive=True)
    lasso.fit(A, b)
    r = lasso.coef_
    t = D_np @ r
    return svd.inverse_transform(t.reshape(1,-1))[0].reshape(L, d), r

def recon_local_mean(x, obs_idx, mask_idx):
    local_mean = x[obs_idx].mean(axis=0)
    x_hat = x.copy(); x_hat[mask_idx] = local_mean
    t = svd.transform(x_hat.reshape(1,-1))[0]
    r = np.maximum(D_np.T @ t, 0)
    return x_hat, r

def recon_global_mean(x, obs_idx, mask_idx):
    x_hat = x.copy(); x_hat[mask_idx] = global_mean_event[mask_idx]
    t = svd.transform(x_hat.reshape(1,-1))[0]
    r = np.maximum(D_np.T @ t, 0)
    return x_hat, r

def recon_interp(x, obs_idx, mask_idx):
    x_hat = x.copy()
    for mi in mask_idx:
        prev = [o for o in obs_idx if o < mi]
        nxt  = [o for o in obs_idx if o > mi]
        if prev and nxt:
            p, n = max(prev), min(nxt)
            alpha = (mi - p) / (n - p)
            x_hat[mi] = (1 - alpha) * x[p] + alpha * x[n]
        elif prev:
            x_hat[mi] = x[max(prev)]
        elif nxt:
            x_hat[mi] = x[min(nxt)]
    t = svd.transform(x_hat.reshape(1,-1))[0]
    r = np.maximum(D_np.T @ t, 0)
    return x_hat, r

def recon_knn(x, obs_idx, mask_idx, seg_id):
    cols = np.concatenate([np.arange(i*d, (i+1)*d) for i in obs_idx])
    t_p = svd.transform(x.reshape(1,-1))[0]
    sims = cosine_similarity(t_p.reshape(1,-1), T_full)[0]
    sims[seg_id] = -1
    knn_id = int(sims.argmax())
    x_hat = x.copy(); x_hat[mask_idx] = X_raw[knn_id][mask_idx]
    t = svd.transform(x_hat.reshape(1,-1))[0]
    r = np.maximum(D_np.T @ t, 0)
    return x_hat, r

def evaluate(x_orig, x_hat, r_hat, r_orig_vec, mask_idx):
    mse  = np.mean((x_orig[mask_idx] - x_hat[mask_idx]) ** 2)
    cos  = cosine_similarity(x_orig[mask_idx], x_hat[mask_idx]).diagonal().mean()
    atom = int(r_hat.argmax() == r_orig_vec.argmax())
    rcos = float(cosine_similarity(r_hat.reshape(1,-1), r_orig_vec.reshape(1,-1))[0,0])
    return mse, cos, atom, rcos

mask_ks     = [3, 6, 10, 16, 22]
mask_ratios = [k/L for k in mask_ks]
n_test = 60
n_seeds = 3

methods = ["NNLS字典", "OMP字典", "LASSO字典", "线性插值", "本段均值", "全局均值", "KNN段"]
metrics = ["mse", "cos", "atom", "rcos"]
results = {m: {k: [] for k in metrics} for m in methods}

print("[*] 开始实验...", flush=True)
rng_sel = np.random.default_rng(0)
test_ids = rng_sel.choice(N, n_test, replace=False)

for ki, k in enumerate(mask_ks):
    buf = {m: {met: [] for met in metrics} for m in methods}
    for seg_id in test_ids:
        x_orig = X_raw[seg_id]
        r_orig_vec = R_orig[:, seg_id]
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            mask_idx = rng.choice(L, k, replace=False)
            obs_idx  = np.array([i for i in range(L) if i not in mask_idx])
            def rec(name, x_hat, r_hat):
                v = evaluate(x_orig, x_hat, r_hat, r_orig_vec, mask_idx)
                for i, met in enumerate(metrics):
                    buf[name][met].append(v[i])
            xA, rA = recon_nnls(x_orig, obs_idx)
            rec("NNLS字典", xA, rA)
            xB, rB = recon_omp(x_orig, obs_idx)
            rec("OMP字典", xB, rB)
            xC, rC = recon_lasso(x_orig, obs_idx)
            rec("LASSO字典", xC, rC)
            xD, rD = recon_interp(x_orig, list(obs_idx), list(mask_idx))
            rec("线性插值", xD, rD)
            xE, rE = recon_local_mean(x_orig, obs_idx, mask_idx)
            rec("本段均值", xE, rE)
            xF, rF = recon_global_mean(x_orig, obs_idx, mask_idx)
            rec("全局均值", xF, rF)
            xG, rG = recon_knn(x_orig, obs_idx, mask_idx, seg_id)
            rec("KNN段", xG, rG)
    for m in methods:
        for met in metrics:
            results[m][met].append(np.mean(buf[m][met]))
    print(f"  k={k:>2}({k/L:.0%})  NNLS:{np.mean(buf['NNLS字典']['atom']):.3f}"
          f"  OMP:{np.mean(buf['OMP字典']['atom']):.3f}"
          f"  LASSO:{np.mean(buf['LASSO字典']['atom']):.3f}"
          f"  插值:{np.mean(buf['线性插值']['atom']):.3f}"
          f"  均值:{np.mean(buf['本段均值']['atom']):.3f}", flush=True)

colors  = ["#d62728","#e377c2","#ff7f0e","#2ca02c","#1f77b4","#9467bd","#8c564b"]
markers = ["o","D","s","^","v","P","X"]
xs = [r*100 for r in mask_ratios]
metric_names = {"mse":"MSE（越低越好）","cos":"事件余弦相似度（越高越好）",
                "atom":"原子一致性（越高越好）","rcos":"R向量余弦相似度（越高越好）"}

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for ai, (met, title) in enumerate(metric_names.items()):
    ax = axes[ai]
    for i, m in enumerate(methods):
        ax.plot(xs, results[m][met], color=colors[i], marker=markers[i],
                lw=2, ms=7, label=m)
    if met == "atom":
        ax.axhline(1/K, ls="--", color="gray", lw=1.2, label=f"随机({1/K:.2f})")
    ax.set_xlabel("遮蔽率（%）", fontsize=11)
    ax.set_ylabel(title, fontsize=10)
    ax.set_title(f"{'★ ' if met=='atom' else ''}{title}", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    if met in ("atom","rcos","cos"):
        ax.set_ylim(0, 1.05)

fig.suptitle("遮蔽事件重构：经典算法全面对比（事件级整块遮蔽，1024维/个）",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIGDIR / "recon_classic_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

for met, title in metric_names.items():
    print(f"\n===== {title} =====")
    print(f"{'遮蔽率':>7}", end="")
    for m in methods: print(f"  {m[:5]:>7}", end="")
    print()
    for ki, ratio in enumerate(mask_ratios):
        print(f"{ratio:>6.0%} ", end="")
        for m in methods: print(f"  {results[m][met][ki]:>7.3f}", end="")
        print()
print(f"\n[OK] 图已保存：{FIGDIR}/recon_classic_comparison.png")
