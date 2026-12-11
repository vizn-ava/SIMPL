"""Next-segment atom prediction from the previous k segments."""
import sys, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_dict import load_dictionary

FIGDIR = ROOT / "research" / "figures" / "prediction"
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
_, R = load_dictionary(DICT_DIR)     # [K, N]
K, N = R.shape
D_np = torch.load(DICT_DIR / "D_global.pth", weights_only=False).numpy()  # [svd_dim, K]

X_raw = np.load(ROOT / "outputs" / "T_global_X_L64.npy").astype(np.float32)
_, L, d = X_raw.shape
X_flat = X_raw.reshape(N, L * d)

print("[*] 拟合SVD...", flush=True)
svd = TruncatedSVD(n_components=D_np.shape[0], random_state=0)
svd.fit(X_flat)

segs = pd.read_csv(ROOT / "outputs" / "segments_L64.csv").sort_values("segment_id").reset_index(drop=True)
lab_df = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
lab_map = dict(zip(lab_df["atom_id"], lab_df["label"]))
persons = segs["participant"].unique()
p2i = {p: i for i, p in enumerate(persons)}
labels = np.array([p2i[p] for p in segs["participant"]])
dominant = R.argmax(axis=0)

print(f"    K={K}, N={N}, persons={len(persons)}, L={L}, d={d}", flush=True)

def r_to_x(r_vec):
    t = D_np @ r_vec                          # [svd_dim]
    return svd.inverse_transform(t.reshape(1, -1))[0].reshape(L, d)

def build_sequences(k_history):
    X_list, yr_list, yd_list, yx_list, sid_list = [], [], [], [], []
    for p in persons:
        idx = np.where(labels == p2i[p])[0]
        if len(idx) <= k_history:
            continue
        for t in range(k_history, len(idx)):
            hist_idx = idx[t - k_history : t]
            tgt_idx  = idx[t]
            X_list.append(R[:, hist_idx].T.reshape(-1))
            yr_list.append(R[:, tgt_idx])
            yd_list.append(int(dominant[tgt_idx]))
            yx_list.append(X_raw[tgt_idx])
            sid_list.append(tgt_idx)
    return (np.array(X_list, dtype=np.float32),
            np.array(yr_list, dtype=np.float32),
            np.array(yd_list, dtype=np.int32),
            np.array(yx_list, dtype=np.float32),
            np.array(sid_list, dtype=np.int32))

trans = np.zeros((K, K), dtype=float)
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    for a, b in zip(idx[:-1], idx[1:]):
        trans[dominant[a], dominant[b]] += 1
row_sum = trans.sum(axis=1, keepdims=True)
trans_prob = np.divide(trans, row_sum, out=np.zeros_like(trans), where=row_sum > 0)

class BehaviorLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, n_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
    def forward(self, x):
        # x: [batch, seq_len, input_dim]
        out, _ = self.lstm(x)
        return self.relu(self.fc(out[:, -1, :]))   # [batch, output_dim]

k_values = [1, 2, 3, 5, 8]
methods_pred = ["持久性预测", "移动平均", "Markov链", "岭回归", "LSTM", "字典加权预测", "随机猜"]
colors  = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8B0000","#aec7e8"]
markers = ["o","s","^","D","P","*","x"]

res_top1 = {m: [] for m in methods_pred}
res_top3 = {m: [] for m in methods_pred}
res_rcos = {m: [] for m in methods_pred}
res_xcos = {m: [] for m in methods_pred}

print("[*] 开始预测实验...", flush=True)

for k in k_values:
    X_all, yr_all, yd_all, yx_all, _ = build_sequences(k)
    n_total = len(X_all)
    if n_total < 20:
        print(f"  k={k}: 样本不足，跳过", flush=True)
        for m in methods_pred:
            for res in [res_top1, res_top3, res_rcos, res_xcos]:
                res[m].append(np.nan)
        continue

    split = int(n_total * 0.8)
    X_train, X_test   = X_all[:split], X_all[split:]
    yr_train, yr_test = yr_all[:split], yr_all[split:]
    yd_train, yd_test = yd_all[:split], yd_all[split:]
    yx_test           = yx_all[split:]
    n_test = len(X_test)

    def eval_pred(yr_pred_list, rx_pred_list=None):
        yr_pred = np.array(yr_pred_list)
        top1 = (yr_pred.argmax(axis=1) == yd_test).mean()
        top3 = np.mean([yd_test[i] in yr_pred[i].argsort()[-3:]
                        for i in range(n_test)])
        rcos = np.mean([cosine_similarity(yr_pred[i:i+1], yr_test[i:i+1])[0,0]
                        for i in range(n_test)])
        if rx_pred_list is not None:
            rx_pred = np.array(rx_pred_list)   # [n_test, L, d]
            xcos_per = [cosine_similarity(rx_pred[i], yx_test[i]).diagonal().mean()
                        for i in range(n_test)]
            xcos = float(np.mean(xcos_per))
        else:
            rx_pred_fallback = np.array([r_to_x(yr_pred[i]) for i in range(n_test)])
            xcos_per = [cosine_similarity(rx_pred_fallback[i], yx_test[i]).diagonal().mean()
                        for i in range(n_test)]
            xcos = float(np.mean(xcos_per))
        return top1, top3, rcos, xcos

    def record(m, t1, t3, rc, xc):
        res_top1[m].append(t1); res_top3[m].append(t3)
        res_rcos[m].append(rc); res_xcos[m].append(xc)

    p1 = [X_test[i][-K:] for i in range(n_test)]
    record("持久性预测", *eval_pred(p1))

    p2 = [X_test[i].reshape(k, K).mean(axis=0) for i in range(n_test)]
    record("移动平均", *eval_pred(p2))

    p3 = []
    for i in range(n_test):
        last_dom = int(X_test[i][-K:].argmax())
        p3.append(trans_prob[last_dom])
    record("Markov链", *eval_pred(p3))

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, yr_train)
    p4 = np.maximum(ridge.predict(X_test), 0)
    record("岭回归", *eval_pred(p4))

    # P5. LSTM
    device = "cpu"
    model = BehaviorLSTM(K, 64, K).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X_tr_t = torch.from_numpy(X_train.reshape(-1, k, K))
    y_tr_t = torch.from_numpy(yr_train)
    for epoch in range(80):
        model.train()
        perm = np.random.permutation(len(X_tr_t))
        for i in range(0, len(perm), 32):
            idx_b = perm[i:i+32]
            pred = model(X_tr_t[idx_b])
            loss = ((pred - y_tr_t[idx_b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        p5 = model(torch.from_numpy(X_test.reshape(-1, k, K))).numpy()
    record("LSTM", *eval_pred(p5))

    lam = 0.5
    p6_r, p6_x = [], []
    for i in range(n_test):
        hist_r = X_test[i].reshape(k, K)
        weights = np.array([np.exp(-lam * (k - 1 - j)) for j in range(k)])
        weights /= weights.sum()
        r_pred = (weights[:, None] * hist_r).sum(axis=0)
        r_pred = np.maximum(r_pred, 0)
        x_pred = r_to_x(r_pred)
        p6_r.append(r_pred)
        p6_x.append(x_pred)
    record("字典加权预测", *eval_pred(p6_r, p6_x))

    rng = np.random.default_rng(42)
    p7 = [np.eye(K)[rng.integers(K)] for _ in range(n_test)]
    record("随机猜", *eval_pred(p7))

    print(f"  k={k}: 字典={res_top1['字典加权预测'][-1]:.3f}"
          f"  Markov={res_top1['Markov链'][-1]:.3f}"
          f"  均值={res_top1['移动平均'][-1]:.3f}"
          f"  LSTM={res_top1['LSTM'][-1]:.3f}"
          f"  (xcos字典={res_xcos['字典加权预测'][-1]:.3f})", flush=True)

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
plot_data = [("Top-1 主导原子准确率", res_top1),
             ("Top-3 准确率", res_top3),
             ("R向量余弦相似度", res_rcos),
             ("事件embedding余弦（X级别）", res_xcos)]

for ai, (title, res) in enumerate(plot_data):
    ax = axes[ai]
    for i, m in enumerate(methods_pred):
        vals = [v for v in res[m] if not np.isnan(v)]
        ks   = [k_values[j] for j, v in enumerate(res[m]) if not np.isnan(v)]
        lw = 2.5 if m == "字典加权预测" else 1.8
        ls = "-" if m == "字典加权预测" else "--"
        ax.plot(ks, vals, color=colors[i], marker=markers[i],
                lw=lw, ls=ls, ms=7, label=m)
    ax.set_xlabel("历史窗口大小 k（段数）", fontsize=11)
    ax.set_ylabel(title, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_xticks(k_values)

fig.suptitle("行为预测实验：字典学习 vs 经典序列方法（实线=字典，虚线=其他）",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIGDIR / "prediction_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

for title, res in [("Top-1准确率", res_top1), ("R余弦", res_rcos), ("X余弦", res_xcos)]:
    print(f"\n===== {title} =====")
    print(f"{'方法':>12}", end="")
    for k in k_values: print(f"  k={k}", end="")
    print()
    for m in methods_pred:
        print(f"{m:>12}", end="")
        for v in res[m]: print(f"  {v:.3f}" if not np.isnan(v) else "   N/A", end="")
        print()
print(f"\n[OK] 图已保存：{FIGDIR}/prediction_comparison.png")
