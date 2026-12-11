"""Replaces the old label column in output CSVs with the v2 hierarchical labels (in place)."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DICT_DIR = ROOT / "outputs" / "torch_dict"

v2 = pd.read_csv(DICT_DIR / "atom_labels_v2.csv", encoding="utf-8-sig")
v2_map = dict(zip(v2["atom_id"].astype(int), v2["label"]))

def patch(path: Path, col_map: dict):
    df = pd.read_csv(path)
    changed = False
    for id_col, lab_col in col_map.items():
        if id_col in df.columns and lab_col in df.columns:
            df[lab_col] = df[id_col].apply(lambda x: v2_map.get(int(x), str(x)))
            changed = True
            print(f"  更新 {path.name}: [{id_col}] -> [{lab_col}]")
    if changed:
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  已保存 {path.name}")
    return df

print("=== 用 v2 分层标签更新所有输出文件 ===\n")

# causal_directional.csv
patch(DICT_DIR / "causal_directional.csv", {
    "from_atom": "label_from",
    "to_atom":   "label_to",
})

# higher_order_coactivation.csv
patch(DICT_DIR / "higher_order_coactivation.csv", {
    "atom_a": "label_a",
    "atom_b": "label_b",
})

# person_signature_atoms.csv
df_sig = pd.read_csv(DICT_DIR / "person_signature_atoms.csv")
if "atom_id" in df_sig.columns and "label" in df_sig.columns:
    df_sig["label"] = df_sig["atom_id"].apply(lambda x: v2_map.get(int(x), str(x)))
    df_sig.to_csv(DICT_DIR / "person_signature_atoms.csv", index=False, encoding="utf-8-sig")
    print("  更新 person_signature_atoms.csv: [atom_id] -> [label]")
    print(f"  已保存 person_signature_atoms.csv")

for fname in ["atom_report.csv", "atom_report_top5.csv"]:
    p = DICT_DIR / fname
    if p.exists():
        df = pd.read_csv(p)
        if "atom_id" in df.columns:
            df["label_v2"] = df["atom_id"].apply(lambda x: v2_map.get(int(x), str(x)))
            df.to_csv(p, index=False, encoding="utf-8-sig")
            print(f"  已为 {fname} 添加 label_v2 列")

p = DICT_DIR / "atom_single_labeled.csv"
if p.exists():
    df = pd.read_csv(p)
    if "atom_id" in df.columns:
        df["label"] = df["atom_id"].apply(lambda x: v2_map.get(int(x), str(x)))
        df.to_csv(p, index=False, encoding="utf-8-sig")
        print("  已更新 atom_single_labeled.csv label 列为 v2")

print("\n=== 最终 v2 标签全表 ===")
for k in sorted(v2_map):
    print(f"  原子{k:>3}: {v2_map[k]}")
