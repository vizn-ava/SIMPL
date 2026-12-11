#!/usr/bin/env python3
"""Exploratory compositional-generalization check with held-out domain combinations."""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

DOMAINS = {
    "金融财务": ["财务", "研报", "金融", "成本", "报表", "股票", "投资", "预算", "会计", "财报", "营收", "利润"],
    "电路硬件": ["电路", "PCB", "硬件", "仿真", "元件", "电压", "芯片", "电子", "布线", "原理图", "焊", "电阻"],
    "编程开发": ["代码", "Python", "VSCode", "调试", "编程", "脚本", "函数", "程序", "git", "编译", "报错", "算法"],
    "生物医药": ["生物", "医药", "基因", "蛋白", "医疗", "药物", "细胞", "临床", "疾病", "分子"],
    "学术研究": ["论文", "文献", "研究", "arxiv", "paper", "学术", "期刊", "引用", "综述"],
    "数据处理": ["数据", "分析", "清洗", "统计", "dataframe", "可视化", "图表", "建模", "回归"],
    "文档演示": ["PPT", "PowerPoint", "演示", "幻灯", "汇报"],
}
DOM_LIST = list(DOMAINS)


def label_matrix(segs, key2sum):
    Y = np.zeros((len(segs), len(DOM_LIST)), int)
    for sid in range(len(segs)):
        keys = json.loads(segs.iloc[sid]["event_keys"])
        text = " ".join(str(key2sum.get(k, "")) for k in keys)
        for j, d in enumerate(DOM_LIST):
            if any(k in text for k in DOMAINS[d]):
                Y[sid, j] = 1
    return Y


def eval_repr(name, Xr, Y, combos, min_seg=30):
    f1s, combo_names = [], []
    for (ai, bi), cnt in combos:
        both = (Y[:, ai] == 1) & (Y[:, bi] == 1)
        if both.sum() < min_seg:
            continue
        test = np.where(both)[0]
        train = np.where(~both)[0]
        if Y[train, ai].sum() < 10 or Y[train, bi].sum() < 10:
            continue
        clf = MultiOutputClassifier(LogisticRegression(max_iter=1000, C=0.5))
        clf.fit(Xr[train], Y[train])
        pred = np.array(clf.predict(Xr[test]))
        f1 = f1_score(Y[test][:, [ai, bi]], pred[:, [ai, bi]], average="macro", zero_division=0)
        f1s.append(f1)
        combo_names.append(f"{DOM_LIST[ai]}+{DOM_LIST[bi]}")
    return float(np.mean(f1s)) if f1s else 0.0, len(f1s), combo_names


def main():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    events = load_all_events()
    key2sum = events.set_index("event_key")["event_summary"].to_dict()
    Y = label_matrix(segs, key2sum)
    print(f"[*] {N} 段, 领域标签矩阵 {Y.shape}, 各领域正样本 {Y.sum(0).tolist()}", flush=True)

    pair_cnt = Counter()
    for i in range(N):
        act = np.where(Y[i] == 1)[0]
        for a, b in combinations(act.tolist(), 2):
            pair_cnt[(a, b)] += 1
    combos = pair_cnt.most_common()

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    emb = X.mean(1)                                            # (N,1024)
    pca = PCA(n_components=128, random_state=0).fit_transform(emb)
    R16384 = torch.load(OUTPUT_ROOT / "sae_event_topk_K16384" / "R_global.pth",
                        map_location="cpu", weights_only=True).numpy().T   # (N,16384)
    R_classic = torch.load(OUTPUT_ROOT / "torch_dict" / "R_global.pth",
                           map_location="cpu", weights_only=True).numpy().T  # (N,32)

    reps = {
        "raw_emb(1024)": emb,
        "PCA(128)": pca,
        "classic_dict(32)": R_classic,
        "SAE_K16384": R16384,
    }

    print("\n" + "=" * 60)
    print("组合泛化：held-out 组合的领域识别 macro-F1（越高越好）")
    print("=" * 60)
    results = {}
    for name, Xr in reps.items():
        f1, nc, cnames = eval_repr(name, Xr, Y, combos)
        results[name] = {"macro_f1": round(f1, 3), "n_combos": nc}
        print(f"  {name:<20} F1={f1:.3f}  (held-out 组合数={nc})")

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    (out / "composition_gen.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out / 'composition_gen.json'}")
    print("解读：F1 越高=该表示越能把没见过的组合拆成已知领域=组合泛化越强")


if __name__ == "__main__":
    main()
