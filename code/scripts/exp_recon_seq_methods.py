"""Masked-event recovery with sequence models (non-dictionary methods)."""
import sys, warnings, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.optimize import nnls
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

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
            plt.rcParams["font.family"] = name; break
    except Exception: pass
plt.rcParams["axes.unicode_minus"] = False

print("[*] 加载数据...", flush=True)
X_raw = np.load(ROOT / "outputs" / "T_global_X_L64.npy").astype(np.float32)
N, L, d = X_raw.shape
print(f"    {N}段 × {L}事件 × {d}维", flush=True)

_, R_orig = load_dictionary(DICT_DIR)
D_np = torch.load(DICT_DIR / "D_global.pth", weights_only=False).numpy()
K = D_np.shape[1]
X_flat = X_raw.reshape(N, L * d)

print("[*] 拟合SVD...", flush=True)
svd = TruncatedSVD(n_components=D_np.shape[0], random_state=0)
svd.fit(X_flat)
DVt = (D_np.T @ svd.components_).astype(np.float32)

def recon_spline(x, obs_idx, mask_idx):
    x_hat = x.copy()
    if len(obs_idx) < 2:
        x_hat[mask_idx] = x[obs_idx].mean(axis=0)
        return x_hat
    for dim in range(d):
        try:
            cs = CubicSpline(obs_idx, x[obs_idx, dim], bc_type='not-a-knot')
            x_hat[mask_idx, dim] = cs(mask_idx)
        except Exception:
            x_hat[mask_idx, dim] = x[obs_idx, dim].mean()
    return x_hat

def recon_attention(x, obs_idx, mask_idx, temperature=3.0):
    x_hat = x.copy()
    for mi in mask_idx:
        dists = np.array([(mi - oi)**2 for oi in obs_idx], dtype=float)
        weights = np.exp(-dists / (temperature**2))
        weights /= weights.sum()
        x_hat[mi] = (weights[:, None] * x[obs_idx]).sum(axis=0)
    return x_hat

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)
    def forward(self, x): return x + self.pe[:x.size(1)]

class MiniMAE(nn.Module):
    def __init__(self, d_in=1024, d_model=512, nhead=8, n_enc=3, n_dec=2):
        super().__init__()
        self.proj_in  = nn.Linear(d_in, d_model)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_enc  = PositionalEncoding(d_model, max_len=64)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=1024,
                                               dropout=0.1, batch_first=True, norm_first=True)
        self.encoder  = nn.TransformerEncoder(enc_layer, num_layers=n_enc)
        dec_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=1024,
                                               dropout=0.1, batch_first=True, norm_first=True)
        self.decoder  = nn.TransformerEncoder(dec_layer, num_layers=n_dec)
        self.proj_out = nn.Linear(d_model, d_in)

    def forward(self, x, mask_b=None):
        # x: [B, L, d_in]
        tok = self.proj_in(x)           # [B, L, d_model]
        if mask_b is not None:
            tok[mask_b] = self.mask_tok.expand_as(tok)[mask_b]
        tok = self.pos_enc(tok)
        enc = self.encoder(tok)
        dec = self.decoder(enc)
        return self.proj_out(dec)       # [B, L, d_in]

print("[*] 训练 Transformer MAE（数据单元=事件embedding，28K tokens）...", flush=True)
device = "cpu"
model = MiniMAE(d_in=d, d_model=512, nhead=8, n_enc=3, n_dec=2).to(device)
opt   = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5)

split = int(N * 0.8)
X_train = torch.from_numpy(X_raw[:split]).to(device)   # [split, L, d]
print(f"    训练集：{split}段 × {L}事件 = {split*L}个事件tokens", flush=True)

rng_train = np.random.default_rng(42)
EPOCHS = 150
BS = 16

sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
for ep in range(EPOCHS):
    model.train()
    perm = rng_train.permutation(split)
    ep_loss = []
    k_ep = rng_train.integers(3, 17)
    for start in range(0, split, BS):
        idx_b = perm[start:start+BS]
        xb = X_train[idx_b]           # [B, L, d]
        B_cur = xb.size(0)
        mask_b = torch.zeros(B_cur, L, dtype=torch.bool)
        for bi in range(B_cur):
            mi = rng_train.choice(L, k_ep, replace=False)
            mask_b[bi, mi] = True
        xb_hat = model(xb, mask_b)
        loss = F.mse_loss(xb_hat[mask_b], xb[mask_b])
        opt.zero_grad(); loss.backward(); opt.step()
        ep_loss.append(loss.item())
    sched.step()
    if (ep+1) % 30 == 0:
        print(f"  Epoch {ep+1:>3}/{EPOCHS}  loss={np.mean(ep_loss):.6f}", flush=True)

model.eval()
print("[*] MAE训练完成，开始评估...", flush=True)

def get_r(x_hat):
    t = svd.transform(x_hat.reshape(1, -1))[0]
    return np.maximum(D_np.T @ t, 0)

def evaluate(x_orig, x_hat, mask_idx, r_orig_vec):
    mse  = float(np.mean((x_orig[mask_idx] - x_hat[mask_idx])**2))
    cos  = float(cosine_similarity(x_orig[mask_idx], x_hat[mask_idx]).diagonal().mean())
    r_h  = get_r(x_hat)
    atom = int(r_h.argmax() == r_orig_vec.argmax())
    rcos = float(cosine_similarity(r_h.reshape(1,-1), r_orig_vec.reshape(1,-1))[0,0])
    def thresh(r):
        rt = r.copy(); rt[rt < rt.mean() + rt.std()] = 0; return rt
    t1 = thresh(r_h); t2 = thresh(r_orig_vec)
    tcos = (0.0 if (t1.sum()==0 or t2.sum()==0) else
            float(cosine_similarity(t1.reshape(1,-1), t2.reshape(1,-1))[0,0]))
    return mse, cos, atom, rcos, tcos

mask_ks = [3, 6, 10, 16, 22]
mask_ratios = [k/L for k in mask_ks]
n_test = 60
methods = ["样条插值", "注意力插值", "Transformer MAE", "NNLS字典"]
metrics = ["mse", "cos", "atom", "rcos", "tcos"]
results = {m: {met: [] for met in metrics} for m in methods}

rng_sel = np.random.default_rng(0)
test_ids = rng_sel.choice(N, n_test, replace=False)

for k in mask_ks:
    buf = {m: {met: [] for met in metrics} for m in methods}
    for seg_id in test_ids:
        x_orig = X_raw[seg_id]
        r_orig_vec = R_orig[:, seg_id]
        for seed in range(3):
            rng2 = np.random.default_rng(seed)
            mask_idx = rng2.choice(L, k, replace=False)
            obs_idx  = np.array([i for i in range(L) if i not in mask_idx])

            xS1 = recon_spline(x_orig, obs_idx, mask_idx)
            v = evaluate(x_orig, xS1, mask_idx, r_orig_vec)
            for i, met in enumerate(metrics): buf["样条插值"][met].append(v[i])

            xS2 = recon_attention(x_orig, obs_idx, mask_idx)
            v = evaluate(x_orig, xS2, mask_idx, r_orig_vec)
            for i, met in enumerate(metrics): buf["注意力插值"][met].append(v[i])

            # S3 Transformer MAE
            with torch.no_grad():
                xt = torch.from_numpy(x_orig).unsqueeze(0)  # [1, L, d]
                xt_m = xt.clone(); xt_m[0, mask_idx] = 0.0
                xhat_t = model(xt_m)[0].numpy()             # [L, d]
            v = evaluate(x_orig, xhat_t, mask_idx, r_orig_vec)
            for i, met in enumerate(metrics): buf["Transformer MAE"][met].append(v[i])

            # D NNLS
            cols = np.concatenate([np.arange(i*d,(i+1)*d) for i in obs_idx])
            A = DVt[:, cols].T; b = x_orig[obs_idx].reshape(-1)
            r_h, _ = nnls(A, b)
            t_h = D_np @ r_h
            xD = svd.inverse_transform(t_h.reshape(1,-1))[0].reshape(L, d)
            v = evaluate(x_orig, xD, mask_idx, r_orig_vec)
            for i, met in enumerate(metrics): buf["NNLS字典"][met].append(v[i])

    for m in methods:
        for met in metrics:
            results[m][met].append(np.mean(buf[m][met]))
    print(f"  k={k:>2}({k/L:.0%})  "
          + "  ".join(f"{m[:4]}:{results[m]['atom'][-1]:.3f}" for m in methods), flush=True)

colors  = ["#2ca02c", "#ff7f0e", "#9467bd", "#d62728"]
markers = ["^", "s", "P", "o"]
xs = [r * 100 for r in mask_ratios]

metric_labels = [("cos","事件余弦相似度"), ("atom","原子一致性"),
                 ("rcos","R向量余弦"), ("tcos","阈值R余弦(σ截断)")]

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for ai, (met, title) in enumerate(metric_labels):
    ax = axes[ai]
    for i, m in enumerate(methods):
        ls = "-" if m == "NNLS字典" else "--"
        lw = 2.5 if m == "NNLS字典" else 1.8
        ax.plot(xs, results[m][met], color=colors[i], marker=markers[i],
                lw=lw, ls=ls, ms=7, label=m)
    ax.set_xlabel("遮蔽率（%）", fontsize=11)
    ax.set_ylabel(title, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    if met != "mse": ax.set_ylim(0, 1.05)

fig.suptitle("遮蔽事件恢复：序列方法 vs 字典学习方法（实线=字典，虚线=序列方法）",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIGDIR / "recon_seq_vs_dict.png", dpi=150, bbox_inches="tight")
plt.close()

for met, title in metric_labels:
    print(f"\n===== {title} =====")
    print(f"{'遮蔽率':>7}", end="")
    for m in methods: print(f"  {m[:6]:>8}", end="")
    print()
    for ki, ratio in enumerate(mask_ratios):
        print(f"{ratio:>6.0%} ", end="")
        for m in methods: print(f"  {results[m][met][ki]:>8.3f}", end="")
        print()
print(f"\n[OK] 图已保存：{FIGDIR}/recon_seq_vs_dict.png")
