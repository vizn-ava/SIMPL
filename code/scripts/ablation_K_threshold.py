"""K ablation (16-512) of the early dictionary with a relative-threshold sparsity measure."""
import sys, json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[1]

for name in ["Microsoft YaHei", "SimHei"]:
    try:
        fp = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        if fp and "ttf" in fp.lower():
            plt.rcParams["font.family"] = name; break
    except Exception: pass
plt.rcParams["axes.unicode_minus"] = False

FIGDIR = ROOT / "research" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

print("[*] 加载数据...", flush=True)
X_raw = np.load(ROOT / "outputs" / "T_global_X_L64.npy").astype(np.float32)
N, L, d = X_raw.shape
X_flat = X_raw.reshape(N, L * d)

SVD_DIM = 883
print(f"[*] SVD (dim={SVD_DIM})...", flush=True)
svd = TruncatedSVD(n_components=SVD_DIM, random_state=0)
T = svd.fit_transform(X_flat).astype(np.float32)
T_norm = float(np.linalg.norm(T, "fro"))

def train_dict(K, epochs=4000, lr=0.02, lam_sparse=0.3, lam_usage=0.05, seed=0):
    torch.manual_seed(seed)
    T_t = torch.from_numpy(T)
    D = nn.Parameter(torch.randn(SVD_DIM, K) * 0.1)
    R = nn.Parameter(torch.randn(K, N).abs() * 0.1)
    opt = torch.optim.Adam([D, R], lr=lr)
    for ep in range(epochs):
        R_pos = torch.nn.functional.softplus(R)
        recon = ((T_t - (D @ R_pos).T) ** 2).mean()
        sparse = R_pos.mean()
        atom_use = R_pos.mean(dim=1)
        usage = ((atom_use - atom_use.mean()) ** 2).mean()
        loss = recon + lam_sparse * sparse + lam_usage * usage
        opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 1000 == 0:
            print(f"  K={K:4d} ep{ep+1}: recon={recon.item():.4f}", flush=True)
    with torch.no_grad():
        R_np = torch.nn.functional.softplus(R).numpy()  # [K, N]
        D_np = D.detach().numpy()
        T_hat = (D_np @ R_np).T
        rel_err = float(np.linalg.norm(T - T_hat, "fro") / T_norm)
    return rel_err, D_np, R_np

def thr_sparsity(R_np, thresh=0.1):
    col_max = R_np.max(axis=0, keepdims=True)   # [1, N]
    col_max = np.maximum(col_max, 1e-8)
    frac_inactive = (R_np < thresh * col_max).mean()
    return float(frac_inactive)

K_LIST = [16, 32, 64, 128, 512]
results = []

for K in K_LIST:
    print(f"\n[*] 训练 K={K}...", flush=True)
    rel_err, D_np, R_np = train_dict(K)
    sp_01 = thr_sparsity(R_np, 0.01)
    sp_05 = thr_sparsity(R_np, 0.05)
    sp_10 = thr_sparsity(R_np, 0.10)
    sp_20 = thr_sparsity(R_np, 0.20)
    nnz_strict = float((R_np > 1e-4).mean())
    results.append({
        "K": K, "rel_err": rel_err,
        "sp_01": sp_01, "sp_05": sp_05, "sp_10": sp_10, "sp_20": sp_20,
        "nnz_strict": nnz_strict,
        "R": R_np
    })
    print(f"  → rel_err={rel_err:.4f}  sp@1%={sp_01:.3f}  sp@5%={sp_05:.3f}  sp@10%={sp_10:.3f}  sp@20%={sp_20:.3f}", flush=True)

print(f"\n{'K':>5}  {'rel_err':>9}  {'sp@1%':>7}  {'sp@5%':>7}  {'sp@10%':>8}  {'sp@20%':>8}")
print("-" * 60)
for r in results:
    print(f"K={r['K']:>4}  {r['rel_err']:>9.4f}  {r['sp_01']:>7.3f}  {r['sp_05']:>7.3f}  {r['sp_10']:>8.3f}  {r['sp_20']:>8.3f}")

THRESH = 0.10
print(f"\n[*] 选定阈值 = {THRESH*100:.0f}% of segment max", flush=True)

ks     = [r["K"] for r in results]
errs   = [r["rel_err"] for r in results]
spars  = [r[f"sp_{int(THRESH*100):02d}"] for r in results]
labels = [str(k) for k in ks]
colors = ["#c0392b" if k==16 else "#1a365d" if k==32 else "#B8AC8C" for k in ks]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

ax = axes[0]
bars = ax.bar(labels, errs, color=colors, edgecolor="#fff", linewidth=1.5, width=0.6)
ax.set_xlabel("字典大小 K", fontsize=12)
ax.set_ylabel("相对重构误差（越低越好）", fontsize=11)
ax.set_title("不同 K 值的重构误差", fontsize=12, fontweight="bold")
ax.set_ylim(0, max(errs)*1.2)
for bar, v in zip(bars, errs):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f"{v:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color=bar.get_facecolor() if isinstance(bar.get_facecolor(), str) else "black")
k32_err = errs[ks.index(32)]
ax.axhline(k32_err, ls="--", color="#1a365d", lw=1.5, label=f"K=32基准({k32_err:.3f})")
ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)

ax = axes[1]
bars2 = ax.bar(labels, [s*100 for s in spars], color=colors, edgecolor="#fff", linewidth=1.5, width=0.6)
ax.set_xlabel("字典大小 K", fontsize=12)
ax.set_ylabel(f"稀疏度（R值 < {int(THRESH*100)}% × 段内最大值 的比例）", fontsize=10)
ax.set_title(f"不同 K 值的稀疏性（阈值={int(THRESH*100)}% 相对阈值）", fontsize=12, fontweight="bold")
ax.set_ylim(0, max(s*100 for s in spars)*1.3)
for bar, v in zip(bars2, [s*100 for s in spars]):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.5, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color="#c0392b" if v < 5 else "#1a365d")
ax.grid(axis="y", alpha=0.3)

from matplotlib.patches import Patch
legend_elems = [Patch(color="#c0392b", label="K=16（新增）"),
                Patch(color="#1a365d", label="K=32（当前选择★）"),
                Patch(color="#B8AC8C", label="其他对比")]
fig.legend(handles=legend_elems, loc="lower center", ncol=3, fontsize=10,
           bbox_to_anchor=(0.5, -0.05))
fig.suptitle(f"超参数消融：字典大小 K（L=32固定）· 阈值稀疏度={int(THRESH*100)}%相对阈值",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out = FIGDIR / "ablation_K_thresh.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n[OK] 图已保存: {out}", flush=True)

print("\n[HTML数据]")
for r in results:
    sp = r[f"sp_{int(THRESH*100):02d}"]
    print(f"  K={r['K']:>4}: rel_err={r['rel_err']:.3f}, sp@{int(THRESH*100)}%={sp:.3f} ({sp*100:.1f}%)")
