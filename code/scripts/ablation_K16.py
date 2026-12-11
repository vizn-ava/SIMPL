"""K=16 ablation of the early segment-level dictionary, compared with K=32/64/128/512 (reconstruction error and sparsity)."""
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
print(f"    {N}段 × {L}事件 × {d}维", flush=True)

SVD_DIM = 883
print(f"[*] 拟合SVD (dim={SVD_DIM})...", flush=True)
svd = TruncatedSVD(n_components=SVD_DIM, random_state=0)
T = svd.fit_transform(X_flat).astype(np.float32)  # [N, SVD_DIM]
T_norm = float(np.linalg.norm(T, "fro"))

def train_dict(K, epochs=5000, lr=0.02, lam_sparse=0.3, lam_usage=0.05, seed=0):
    torch.manual_seed(seed)
    T_t = torch.from_numpy(T)  # [N, SVD_DIM]
    D = nn.Parameter(torch.randn(SVD_DIM, K) * 0.1)
    R = nn.Parameter(torch.randn(K, N).abs() * 0.1)
    opt = torch.optim.Adam([D, R], lr=lr)

    for ep in range(epochs):
        R_pos = torch.nn.functional.softplus(R)
        T_hat = D @ R_pos       # [SVD_DIM, N] → [N, SVD_DIM] after T
        recon = ((T_t - T_hat.T) ** 2).mean()
        sparse = R_pos.mean()
        atom_use = R_pos.mean(dim=1)
        usage = ((atom_use - atom_use.mean()) ** 2).mean()
        loss = recon + lam_sparse * sparse + lam_usage * usage
        opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 1000 == 0:
            print(f"  K={K} ep{ep+1}: recon={recon.item():.4f} sparse={sparse.item():.4f}", flush=True)

    with torch.no_grad():
        R_pos = torch.nn.functional.softplus(R).numpy()
        D_np  = D.detach().numpy()
        T_hat = (D_np @ R_pos).T
        rel_err = float(np.linalg.norm(T - T_hat, "fro") / T_norm)
        nnz = float((R_pos > 1e-4).mean())
    return rel_err, nnz, D_np, R_pos

print("\n[*] 训练 K=16 字典...", flush=True)
rel16, nnz16, D16, R16 = train_dict(16)
print(f"    K=16 → rel_err={rel16:.4f}, nnz_ratio={nnz16:.4f}", flush=True)

compare_dir = ROOT / "outputs" / "_compare"
existing = {}
for tag in ["K32", "K64", "K128", "K512"]:
    mf = compare_dir / tag / "dict_train_meta.json"
    if mf.exists():
        m = json.load(open(mf, encoding="utf-8"))
        existing[tag] = {"K": m["rank"], "rel_err": m["rel_err"], "nnz": m["R_nnz_ratio"]}

main_meta = ROOT / "outputs" / "torch_dict" / "dict_train_meta.json"
if main_meta.exists():
    m = json.load(open(main_meta, encoding="utf-8"))
    existing["K32(主)"] = {"K": 32, "rel_err": m["rel_err"], "nnz": m["R_nnz_ratio"]}

all_results = [
    {"tag": "K=16（新）", "K": 16, "rel_err": rel16, "nnz": nnz16, "is_new": True},
]
for tag, v in existing.items():
    all_results.append({"tag": f"K={v['K']}", "K": v["K"], "rel_err": v["rel_err"], "nnz": v["nnz"], "is_new": False})

seen_k = {}
for r in all_results:
    k = r["K"]
    if k not in seen_k or r["rel_err"] < seen_k[k]["rel_err"]:
        seen_k[k] = r
all_results = sorted(seen_k.values(), key=lambda x: x["K"])

print(f"\n{'K':>6}  {'rel_err':>10}  {'nnz_ratio':>10}  {'稀疏性':>10}")
print("-" * 50)
for r in all_results:
    marker = " ★" if r["K"] == 32 else ("  ← 新增" if r["K"] == 16 else "")
    print(f"K={r['K']:>4}  {r['rel_err']:>10.4f}  {r['nnz']:>10.4f}{marker}")

ks      = [r["K"] for r in all_results]
errs    = [r["rel_err"] for r in all_results]
nnzs    = [r["nnz"] for r in all_results]
colors  = ["#e17055" if r["K"] == 16 else "#6c5ce7" if r["K"] == 32 else "#b2bec3"
           for r in all_results]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

bars1 = ax1.bar([str(k) for k in ks], errs, color=colors, edgecolor="#fff", linewidth=1.5, width=0.6)
ax1.set_xlabel("字典原子数 K", fontsize=12)
ax1.set_ylabel("相对重构误差（越低越好）", fontsize=11)
ax1.set_title("不同 K 值的重构误差对比", fontsize=12, fontweight="bold")
ax1.set_ylim(0, max(errs) * 1.2)
for bar, v in zip(bars1, errs):
    ax1.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.3f}",
             ha="center", va="bottom", fontsize=10, fontweight="bold",
             color=bar.get_facecolor())
ax1.axhline(errs[[r["K"] for r in all_results].index(32)], ls="--",
            color="#6c5ce7", lw=1.5, label="K=32基准")
ax1.legend(fontsize=10); ax1.grid(axis="y", alpha=0.3)

bars2 = ax2.bar([str(k) for k in ks], [1-v for v in nnzs],
                color=colors, edgecolor="#fff", linewidth=1.5, width=0.6)
ax2.set_xlabel("字典原子数 K", fontsize=12)
ax2.set_ylabel("R稀疏度（零值比例，越高越稀疏）", fontsize=11)
ax2.set_title("不同 K 值的稀疏性对比", fontsize=12, fontweight="bold")
ax2.set_ylim(0, 0.12)
for bar, v in zip(bars2, [1-v for v in nnzs]):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.001, f"{v:.3f}",
             ha="center", va="bottom", fontsize=10, fontweight="bold",
             color=bar.get_facecolor() if v > 0.001 else "#636e72")
ax2.grid(axis="y", alpha=0.3)

from matplotlib.patches import Patch
legend_elems = [Patch(color="#e17055", label="K=16（新增）"),
                Patch(color="#6c5ce7", label="K=32（当前选择 ★）"),
                Patch(color="#b2bec3", label="其他对比")]
fig.legend(handles=legend_elems, loc="lower center", ncol=3, fontsize=10,
           bbox_to_anchor=(0.5, -0.06))

fig.suptitle("超参数消融：字典大小 K 的选择依据（L=32固定）",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out = FIGDIR / "ablation_K_comparison.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n[OK] 图已保存：{out}")
