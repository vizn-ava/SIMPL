"""Exploratory search for co-activated or consecutive atoms from different specific domains."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LIVE = ROOT / "outputs" / "torch_dict"
CMP = ROOT / "outputs" / "_compare"
OUT = []

SPECIFIC = [
    ("金融", ["金融", "投资", "证券", "财务", "研报", "股", "基金", "理财"]),
    ("医药", ["医药", "医学", "生物", "临床", "药", "产业数据"]),
    ("硬件", ["电路", "电子", "硬件", "芯片", "PCB", "嵌入式"]),
    ("编程", ["代码", "编程", "Python", "调试", "开发", "工程", "脚本"]),
    ("演示", ["PPT", "演示", "幻灯", "汇报"]),
    ("数据", ["表格", "Excel", "数据分析", "数据处理", "可视化", "统计"]),
    ("学术", ["学术", "文献", "科研", "论文", "研读", "研究"]),
]
GENERIC = ["文档", "办公", "多任务", "协同", "智能", "AI", "大模型", "信息", "文件", "编辑"]


def domain(label: str):
    for name, kws in SPECIFIC:
        if any(k in label for k in kws):
            return name
    return None


def cfg_dir(tag):
    if tag == "K32":
        return LIVE
    return CMP / tag


def load_labels(d):
    df = pd.read_csv(d / "atom_single_labeled.csv")
    return dict(zip(df["atom_id"], df["label"]))


def dump(tag):
    d = cfg_dir(tag)
    if not (d / "atom_single_labeled.csv").exists():
        return
    lab = load_labels(d)
    dom = {i: domain(str(l)) for i, l in lab.items()}
    OUT.append(f"\n================= {tag} =================")

    co = d / "higher_order_coactivation.csv"
    if co.exists():
        df = pd.read_csv(co)
        rows = []
        for _, r in df.iterrows():
            a, b = int(r["atom_a"]), int(r["atom_b"])
            da, db = dom.get(a), dom.get(b)
            if da and db and da != db:
                rows.append((da, db, lab.get(a, a), lab.get(b, b),
                             int(r["co_count"]), int(r["n_participants"])))
        rows.sort(key=lambda x: (-x[5], -x[4]))
        OUT.append("--- 跨领域【共激活】（同段一起出现，想不到为何一起干）---")
        for da, db, la, lb, c, p in rows[:10]:
            OUT.append(f"[{da}×{db}] {la} ＋ {lb} | {c}次 跨{p}人")

    ca = d / "causal_directional.csv"
    if ca.exists():
        df = pd.read_csv(ca)
        if "p_value" in df.columns:
            df = df[df["p_value"] < 0.1]
        rows = []
        for _, r in df.iterrows():
            a, b = int(r["from_atom"]), int(r["to_atom"])
            da, db = dom.get(a), dom.get(b)
            if da and db and da != db:
                rows.append((da, db, lab.get(a, a), lab.get(b, b),
                             float(r["cond_lift"]), float(r.get("dir_score", 0)),
                             float(r["p_value"]), int(r["n_participants"])))
        rows.sort(key=lambda x: -x[4])
        OUT.append("--- 跨领域【先后/因果】（A 之后竟然常接 B）---")
        for da, db, la, lb, lift, dr, p, pp in rows[:10]:
            OUT.append(f"[{da}→{db}] {la} → {lb} | lift={lift:.2f} dir={dr:.2f} p={p:.3f} 跨{pp}人")


def main():
    for tag in ["K32", "K64", "K128", "L8_K64", "L8_K128", "L16_K64"]:
        dump(tag)
    (CMP / "surprising.txt").write_text("\n".join(OUT), encoding="utf-8")
    print("[saved]", CMP / "surprising.txt")


if __name__ == "__main__":
    main()
