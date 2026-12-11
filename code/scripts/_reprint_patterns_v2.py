"""Reprints key mining results with the v2 hierarchical labels and compares them with the old labels."""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DICT_DIR = ROOT / "outputs" / "torch_dict"

new_lab = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
new_map = dict(zip(new_lab["atom_id"].astype(int), new_lab["label"]))

old_lab = pd.read_csv(DICT_DIR / "atom_single_labeled.csv")
old_map = dict(zip(old_lab["atom_id"].astype(int), old_lab["label"]))

def nl(k): return new_map.get(int(k), f"#{k}")
def ol(k): return old_map.get(int(k), f"#{k}")

print("=" * 70)
print("  新旧标签对比（仅变化较大的原子）")
print("=" * 70)
for k in sorted(new_map):
    n, o = new_map[k], old_map.get(k, "?")
    if n != o:
        print(f"  原子{k:>3}: 旧=[{o}]")
        print(f"         新=[{n}]")
print()

print("=" * 70)
print("  通行原子 Top-10（v2 标签）")
print("=" * 70)
shared = pd.read_csv(DICT_DIR / "patterns_shared_atoms.csv")
for _, r in shared.head(10).iterrows():
    k = int(r["atom_id"])
    print(f"  原子{k:>3} | 覆盖{int(r['n_participants'])}人 {int(r['n_segments'])}段 | {nl(k)}")
print()

print("=" * 70)
print("  显著因果对 Top-15（p<0.05, cond_lift>=1.2, dir>=0.3）v2 标签")
print("=" * 70)
caus = pd.read_csv(DICT_DIR / "causal_directional.csv")
strong = caus[
    (caus["p_value"] < 0.05) &
    (caus["cond_lift"] >= 1.2) &
    (caus["dir_score"] >= 0.3)
].sort_values("cond_lift", ascending=False)
for _, r in strong.head(15).iterrows():
    a, b = int(r["from_atom"]), int(r["to_atom"])
    print(f"  [{nl(a)}] -> [{nl(b)}]")
    print(f"       lift={r['cond_lift']:.2f}  dir={r['dir_score']:.2f}  p={r['p_value']:.3f}  覆盖{int(r['n_participants'])}人")
print()

print("=" * 70)
print("  高频共激活对 Top-10（v2 标签）")
print("=" * 70)
ho = pd.read_csv(DICT_DIR / "higher_order_coactivation.csv")
ho2 = ho.sort_values("n_participants", ascending=False)
for _, r in ho2.head(10).iterrows():
    a, b = int(r["atom_a"]), int(r["atom_b"])
    print(f"  [{nl(a)}] + [{nl(b)}]")
    print(f"       共现{int(r['co_count'])}段  覆盖{int(r['n_participants'])}人")
print()

out_lines = ["=== 用 v2 分层标签重新解读关键现象 ===\n"]
out_lines.append("--- 显著因果链（Top-20）---")
for _, r in strong.head(20).iterrows():
    a, b = int(r["from_atom"]), int(r["to_atom"])
    out_lines.append(
        f"  [{nl(a)}] -> [{nl(b)}]  lift={r['cond_lift']:.2f} p={r['p_value']:.3f} 覆盖{int(r['n_participants'])}人"
    )
out_lines.append("\n--- 高频共激活（Top-20）---")
for _, r in ho2.head(20).iterrows():
    a, b = int(r["atom_a"]), int(r["atom_b"])
    out_lines.append(f"  [{nl(a)}] + [{nl(b)}]  ({int(r['n_participants'])}人 {int(r['co_count'])}段)")

out_path = ROOT / "outputs" / "_compare" / "patterns_v2_labels.txt"
out_path.parent.mkdir(exist_ok=True)
out_path.write_text("\n".join(out_lines), encoding="utf-8")
print(f"已保存 -> {out_path}")
