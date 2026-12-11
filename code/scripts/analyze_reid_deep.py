"""Extended re-identification analysis: temporal split, history-length sensitivity, and related checks."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_dict import load_dictionary

DICT_DIR = ROOT / "outputs" / "torch_dict"
SEG_FILE = ROOT / "outputs" / "segments_L64.csv"

_, R = load_dictionary(DICT_DIR)   # [K, N]
K, N = R.shape
segs = pd.read_csv(SEG_FILE).sort_values("segment_id").reset_index(drop=True)
assert len(segs) == N

persons = segs["participant"].unique().tolist()
P = len(persons)
p2i = {p: i for i, p in enumerate(persons)}
labels = np.array([p2i[p] for p in segs["participant"]])

def build_hist(seg_idxs):
    v = R[:, seg_idxs].mean(axis=1)
    s = v.sum()
    return v / s if s > 0 else v

def rank1_accuracy(gallery_hists, probe_hists, gallery_labels, probe_labels):
    sim = cosine_similarity(probe_hists, gallery_hists)
    pred = gallery_labels[sim.argmax(axis=1)]
    return (pred == probe_labels).mean()

print("=" * 60)
print("1. 时序分割重识别（前60%=档案库，后40%=探针）")
print("=" * 60)
gallery_h, probe_h, g_lab, p_lab = [], [], [], []
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    if len(idx) < 4:
        continue
    cut = int(len(idx) * 0.6)
    gallery_h.append(build_hist(idx[:cut]))
    probe_h.append(build_hist(idx[cut:]))
    g_lab.append(p2i[p])
    p_lab.append(p2i[p])

G = np.stack(gallery_h); PB = np.stack(probe_h)
g_lab = np.array(g_lab); p_lab = np.array(p_lab)
acc_temporal = rank1_accuracy(G, PB, g_lab, p_lab)
print(f"  时序分割 rank-1: {acc_temporal:.3f}  (随机基线 {1/len(g_lab):.3f})")

print("\n" + "=" * 60)
print("2. 最少需要多少段历史才能识别（rank-1 vs #segments）")
print("=" * 60)
for n_probe in [1, 2, 3, 5, 8, 12, 16]:
    accs = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        gh, ph, gl, pl = [], [], [], []
        for p in persons:
            idx = np.where(labels == p2i[p])[0]
            if len(idx) < n_probe + 2:
                continue
            rng.shuffle(idx)
            gh.append(build_hist(idx[n_probe:]))
            ph.append(build_hist(idx[:n_probe]))
            gl.append(p2i[p]); pl.append(p2i[p])
        if len(gh) < 3:
            continue
        a = rank1_accuracy(np.stack(gh), np.stack(ph), np.array(gl), np.array(pl))
        accs.append(a)
    print(f"  probe={n_probe:>2} 段: rank-1 = {np.mean(accs):.3f} ± {np.std(accs):.3f}")

print("\n" + "=" * 60)
print("3. 哪个原子最有区分力（方差分析：组间/组内方差比）")
print("=" * 60)
person_means = np.zeros((P, K))
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    person_means[p2i[p]] = R[:, idx].mean(axis=1)

grand_mean = person_means.mean(axis=0)
between_var = np.var(person_means, axis=0)
within_var = np.zeros(K)
for p in persons:
    idx = np.where(labels == p2i[p])[0]
    within_var += np.var(R[:, idx], axis=1)
within_var /= P

discriminability = between_var / (within_var + 1e-8)
top_atoms = np.argsort(-discriminability)[:10]

lab_df = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
lab_map = dict(zip(lab_df["atom_id"], lab_df["label"]))

print("  排名 | 原子 | 区分力(组间/组内方差比) | 标签")
for rank, k in enumerate(top_atoms, 1):
    print(f"  {rank:>2}  | #{k:>2} | {discriminability[k]:.3f}  | {lab_map.get(k,'?')}")

print("\n" + "=" * 60)
print("4. 差分隐私噪声 vs 识别率（Laplace噪声加到R上）")
print("=" * 60)
def split_reid(noise_scale=0.0, n_seeds=5):
    accs = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        gh, ph, gl, pl = [], [], [], []
        for p in persons:
            idx = np.where(labels == p2i[p])[0].copy()
            rng.shuffle(idx)
            cut = max(1, len(idx) // 2)
            if len(idx) < 4:
                continue
            R_noisy = R + rng.laplace(0, noise_scale, R.shape) if noise_scale > 0 else R
            gh.append(build_hist(idx[:cut]))
            ph_vec = R_noisy[:, idx[cut:]].mean(axis=1)
            s = ph_vec.sum()
            ph.append(ph_vec / s if s > 0 else ph_vec)
            gl.append(p2i[p]); pl.append(p2i[p])
        a = rank1_accuracy(np.stack(gh), np.stack(ph), np.array(gl), np.array(pl))
        accs.append(a)
    return np.mean(accs)

print(f"  {'噪声尺度':>10} | rank-1")
for scale in [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
    acc = split_reid(scale)
    bar = "#" * int(acc * 30)
    print(f"  {scale:>10.2f} | {acc:.3f}  {bar}")

print("\n  随机基线:", round(1/P, 3))

out = ROOT / "outputs" / "_compare" / "reid_deep.txt"
print(f"\n[OK] 结果已打印（可重定向保存到 {out}）")
