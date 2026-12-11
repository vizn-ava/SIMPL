#!/usr/bin/env python3
"""Exploratory check of whether enough held-out domain combinations exist for a compositional evaluation."""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

DOMAINS = {
    "金融财务": ["财务", "研报", "金融", "成本", "报表", "股票", "投资", "预算", "会计", "财报", "营收", "利润"],
    "电路硬件": ["电路", "PCB", "硬件", "仿真", "元件", "电压", "芯片", "电子", "布线", "原理图", "焊", "电阻"],
    "编程开发": ["代码", "Python", "VSCode", "调试", "编程", "脚本", "函数", "程序", "git", "编译", "报错", "算法"],
    "生物医药": ["生物", "医药", "基因", "蛋白", "医疗", "药物", "细胞", "临床", "疾病", "病", "分子"],
    "学术研究": ["论文", "文献", "研究", "arxiv", "paper", "学术", "期刊", "引用", "综述", "实验"],
    "数据处理": ["数据", "分析", "清洗", "统计", "dataframe", "可视化", "图表", "建模", "回归"],
    "文档演示": ["PPT", "PowerPoint", "演示", "幻灯", "报告撰写", "汇报"],
}


def label_domains(text: str) -> set:
    t = str(text)
    return {d for d, kws in DOMAINS.items() if any(k in t for k in kws)}


def main():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    events = load_all_events()
    key2sum = events.set_index("event_key")["event_summary"].to_dict()

    seg_domains = []
    for sid in range(len(segs)):
        keys = json.loads(segs.iloc[sid]["event_keys"])
        text = " ".join(str(key2sum.get(k, "")) for k in keys)
        seg_domains.append(label_domains(text))

    n = len(seg_domains)
    ndom = Counter(len(s) for s in seg_domains)
    dom_count = Counter()
    pair_count = Counter()
    pair_persons = {}
    for i, s in enumerate(seg_domains):
        for d in s:
            dom_count[d] += 1
        for a, b in combinations(sorted(s), 2):
            pair_count[(a, b)] += 1
            pair_persons.setdefault((a, b), set()).add(segs.iloc[i]["participant"])

    print("=" * 60)
    print(f"组合泛化数据诊断（{n} 段）")
    print("=" * 60)
    print("\n每段专业领域数分布：")
    for k in sorted(ndom):
        print(f"  {k} 个领域: {ndom[k]} 段 ({ndom[k]/n*100:.0f}%)")

    print("\n各专业领域出现段数：")
    for d, c in dom_count.most_common():
        print(f"  {d:<8} {c} 段")

    print("\n领域二元组合频次（可作 held-out 的候选，按段数排序）：")
    print(f"  {'组合':<20}{'段数':>6}{'跨人数':>8}")
    for (a, b), c in pair_count.most_common(15):
        npp = len(pair_persons[(a, b)])
        flag = " ← 可 held-out" if c >= 15 and npp >= 4 else ""
        print(f"  {a}+{b:<12}{c:>6}{npp:>8}{flag}")

    usable = [(p, c) for p, c in pair_count.items()
              if c >= 15 and len(pair_persons[p]) >= 4]
    print(f"\n[判断] 可 held-out 的领域组合（≥15段 & ≥4人）：{len(usable)} 个")
    if usable:
        print("  -> 组合泛化实验数据可行 [OK]")
    else:
        print("  -> 组合样本不足，方向需调整 [!]（可放宽领域定义或改用其他组合单位）")

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"seg": i, "domains": "|".join(sorted(s))} for i, s in enumerate(seg_domains)]) \
        .to_csv(out / "seg_domains.csv", index=False, encoding="utf-8-sig")
    print(f"\n[OK] 段领域标签 -> {out / 'seg_domains.csv'}")


if __name__ == "__main__":
    main()
