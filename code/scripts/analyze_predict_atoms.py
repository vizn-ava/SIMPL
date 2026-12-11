"""Baseline next-segment prediction of the dominant atom with a first-order Markov chain; also writes the transition matrix."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_dict import load_dictionary

DICT_DIR = ROOT / "outputs" / "torch_dict"
SEG_FILE = ROOT / "outputs" / "segments_L64.csv"

_, R = load_dictionary(DICT_DIR)   # [K, N]
K, N = R.shape
segs = pd.read_csv(SEG_FILE).sort_values("segment_id").reset_index(drop=True)
assert len(segs) == N

lab_df = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
lab_map = dict(zip(lab_df["atom_id"], lab_df["label"]))

dominant = R.argmax(axis=0)

print("=" * 60)
print("1. 一阶 Markov 链：主导原子转移矩阵")
print("=" * 60)

persons = segs["participant"].unique()
trans = np.zeros((K, K), dtype=float)
for p in persons:
    idx = segs.index[segs["participant"] == p].tolist()
    for a, b in zip(idx[:-1], idx[1:]):
        trans[dominant[a], dominant[b]] += 1

row_sum = trans.sum(axis=1, keepdims=True)
trans_prob = np.divide(trans, row_sum, where=row_sum > 0)

self_trans = np.diag(trans_prob)
print("\n  高自转移原子（吸引子状态，≥0.3）：")
for k in np.argsort(-self_trans):
    if self_trans[k] < 0.3:
        break
    print(f"    #{k:>2} P(自→自)={self_trans[k]:.3f}  {lab_map.get(k,'?')}")

out_entropy = -(trans_prob * np.log(trans_prob + 1e-9)).sum(axis=1)
print("\n  高出度多样性原子（桥接状态，序列熵最大）：")
for k in np.argsort(-out_entropy)[:5]:
    print(f"    #{k:>2} 出度熵={out_entropy[k]:.3f}  {lab_map.get(k,'?')}")

print("\n" + "=" * 60)
print("2. 预测准确率：用前一段主导原子 → 预测当前段")
print("=" * 60)

preds, gts = [], []
for p in persons:
    idx = segs.index[segs["participant"] == p].tolist()
    for a, b in zip(idx[:-1], idx[1:]):
        preds.append(np.argmax(trans_prob[dominant[a]]))
        gts.append(dominant[b])

preds = np.array(preds); gts = np.array(gts)
top1 = (preds == gts).mean()

correct3 = 0
total = 0
for p in persons:
    idx = segs.index[segs["participant"] == p].tolist()
    for a, b in zip(idx[:-1], idx[1:]):
        top3 = np.argsort(-trans_prob[dominant[a]])[:3]
        if dominant[b] in top3:
            correct3 += 1
        total += 1
top3_acc = correct3 / total if total > 0 else 0

random_top1 = 1/K
freq = np.bincount(dominant, minlength=K) / N
majority_top1 = freq.max()

print(f"\n  Markov top-1 准确率: {top1:.3f}")
print(f"  Markov top-3 准确率: {top3_acc:.3f}")
print(f"  随机基线 (top-1):    {random_top1:.3f}")
print(f"  多数类基线 (top-1):  {majority_top1:.3f}")

print("\n" + "=" * 60)
print("3. 最可能的跨原子转移（非自循环，高频转移对）")
print("=" * 60)
trans_off = trans.copy()
np.fill_diagonal(trans_off, 0)
top_pairs = np.unravel_index(np.argsort(-trans_off.ravel())[:10], (K, K))
print("  排名 | 来源 → 去向 | 次数 | 转移概率")
for rank, (i, j) in enumerate(zip(*top_pairs), 1):
    print(f"  {rank:>2}  | #{i:>2}→#{j:>2} | {int(trans[i,j]):>4} | {trans_prob[i,j]:.3f}"
          f"  [{lab_map.get(i,'?')}] → [{lab_map.get(j,'?')}]")

print("\n[OK] 序列预测分析完成")
