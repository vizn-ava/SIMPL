#!/usr/bin/env python3
"""Exploratory feasibility check of an event-level multi-facet task."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

DOMS = ["金融财务", "电路硬件", "编程开发", "生物医药", "学术研究", "数据处理", "文档演示"]
OPS = ["浏览阅读", "编辑撰写", "编码调试", "检索搜索", "数据分析", "配置操作", "沟通协作", "其他"]
MODEL = "qwen-plus"

TOOL_MAP = [
    (("code.exe", "pycharm", "idea", "studio", "jupyter"), "IDE"),
    (("excel",), "表格"),
    (("chrome", "msedge", "firefox", "google"), "浏览器"),
    (("powerpnt", "wpp"), "演示"),
    (("winword", "wps", "word"), "文档"),
    (("acrobat", "pdf", "foxit"), "PDF"),
    (("cmd", "powershell", "terminal", "conhost"), "终端"),
    (("wechat", "qq", "feishu", "dingtalk", "telegram"), "通讯"),
    (("explorer",), "文件管理"),
    (("notepad", "notepad++", "typora", "obsidian"), "笔记"),
]


def tool_of(app: str) -> str:
    a = str(app).lower()
    for keys, name in TOOL_MAP:
        if any(k in a for k in keys):
            return name
    return "其他"


def _client():
    from openai import OpenAI
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("需要 DASHSCOPE_API_KEY")
    return OpenAI(api_key=key, base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL))


def label_batch(args):
    bid, items, client = args           # items: list[(row_idx, summary)]
    lines = "\n".join(f"{i}: {str(s)[:160]}" for i, (_, s) in enumerate(items))
    prompt = (
        "你是桌面行为标注员。下面是多条用户行为事件摘要（每行一条，格式 i: 摘要）。\n"
        f"对每条：domain 从 {DOMS} 中选 0-2 个（无明显专业领域给空数组）；"
        f"op 从 {OPS} 中选 1 个。\n"
        '只输出 JSON 数组，如 [{"i":0,"domain":["金融财务"],"op":"编辑撰写"}]。\n\n'
        + lines
    )
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=1200)
            t = (r.choices[0].message.content or "").strip()
            m = re.search(r"\[.*\]", t, re.DOTALL)
            arr = json.loads(m.group()) if m else []
            out = {}
            for o in arr:
                i = int(o.get("i", -1))
                if 0 <= i < len(items):
                    doms = [d for d in (o.get("domain") or []) if d in DOMS]
                    op = o.get("op") if o.get("op") in OPS else "其他"
                    out[items[i][0]] = (doms, op)
            return bid, out
        except Exception:
            continue
    return bid, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sample", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=10)
    args = ap.parse_args()

    ev = load_all_events().reset_index(drop=True)
    ev["tool"] = ev["app_name"].map(tool_of)
    n_all = len(ev)
    print(f"[*] 全量事件 {n_all}；工具分布(客观)：", dict(Counter(ev['tool']).most_common()), flush=True)
    print(f"[*] AI 事件占比(客观)：{ev['is_llm_event'].mean():.2%}", flush=True)

    rng = np.random.default_rng(0)
    idx = []
    for p, g in ev.groupby("participant"):
        k = max(1, int(args.n_sample * len(g) / n_all))
        idx += rng.choice(g.index.to_numpy(), size=min(k, len(g)), replace=False).tolist()
    idx = sorted(idx)
    print(f"[*] 抽样 {len(idx)} 事件 → LLM 标注（{args.batch}/批）...", flush=True)

    client = _client()
    batches = [idx[i:i + args.batch] for i in range(0, len(idx), args.batch)]
    tasks = [(b, [(i, ev.loc[i, "event_summary"]) for i in batch], client)
             for b, batch in enumerate(batches)]
    lab = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(label_batch, t): t[0] for t in tasks}
        done = 0
        for fu in as_completed(futs):
            _, out = fu.result()
            lab.update(out)
            done += 1
            if done % 50 == 0:
                print(f"    {done}/{len(batches)} 批", flush=True)
    print(f"[*] 标注成功 {len(lab)}/{len(idx)} 事件", flush=True)

    rows = []
    for i in idx:
        if i not in lab:
            continue
        doms, op = lab[i]
        rows.append({"row": i, "participant": ev.loc[i, "participant"],
                     "tool": ev.loc[i, "tool"], "is_llm": bool(ev.loc[i, "is_llm_event"]),
                     "domains": "|".join(doms), "op": op})
    df = pd.DataFrame(rows)
    out_dir = OUTPUT_ROOT / "eval_fair"
    df.to_csv(out_dir / "e9_event_facets_sample.csv", index=False, encoding="utf-8-sig")

    has_dom = df["domains"] != ""
    print("\n" + "=" * 64)
    print("E9 诊断报告（事件级多元组合任务）")
    print("=" * 64)
    print(f"\n1) 领域覆盖率：{has_dom.mean():.1%} 的事件有明确领域"
          f"（{int(has_dom.sum())}/{len(df)}）")
    dd = df[has_dom].copy()
    dd["dom1"] = dd["domains"].str.split("|").str[0]
    print("   领域边际：", dict(Counter(dd["dom1"]).most_common()))
    print("   操作边际：", dict(Counter(df["op"]).most_common()))

    grid = Counter(zip(dd["dom1"], dd["tool"]))
    gp = {}
    for (d, t), c in grid.items():
        gp[(d, t)] = (c, dd[(dd.dom1 == d) & (dd.tool == t)]["participant"].nunique())
    holdable = {k: v for k, v in gp.items() if v[0] >= 30 and v[1] >= 3}
    print(f"\n2) 领域×工具 占据格子：{len(gp)}；可 held-out（样本内≥30事件 & ≥3人，"
          f"全量约≥{30 * n_all // len(df)}）：{len(holdable)}")
    for (d, t), (c, np_) in sorted(holdable.items(), key=lambda x: -x[1][0])[:14]:
        print(f"     {d}×{t:<6} {c:>4}事件/{np_}人")
    tri = Counter(zip(dd["dom1"], dd["tool"], dd["is_llm"]))
    tri_hold = sum(1 for c in tri.values() if c >= 20)
    print(f"   领域×工具×AI 三元格子：{len(tri)}，其中 ≥20 事件：{tri_hold}")

    from sklearn.metrics import normalized_mutual_info_score as nmi
    le_d = pd.factorize(dd["dom1"])[0]
    le_t = pd.factorize(dd["tool"])[0]
    le_o = pd.factorize(dd["op"])[0]
    nmi_dt = nmi(le_d, le_t)
    nmi_do = nmi(le_d, le_o)
    print(f"\n3) facet 独立性：NMI(领域,工具)={nmi_dt:.3f}  NMI(领域,操作)={nmi_do:.3f}"
          f"  （越低越独立；>0.6 则组合退化）")

    verdict = (has_dom.mean() >= 0.35 and len(holdable) >= 10 and nmi_dt < 0.6)
    print(f"\n[判定] 事件级组合任务：{'GO —— 数据可行' if verdict else 'NO-GO/需调整'}")

    meta = {"n_labeled": len(df), "domain_coverage": round(float(has_dom.mean()), 3),
            "n_cells_dom_tool": len(gp), "n_holdable": len(holdable),
            "n_tri_cells": len(tri), "n_tri_holdable": tri_hold,
            "nmi_dom_tool": round(float(nmi_dt), 3), "nmi_dom_op": round(float(nmi_do), 3),
            "go": bool(verdict)}
    (out_dir / "e9_diagnosis.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] -> {out_dir / 'e9_diagnosis.json'}")


if __name__ == "__main__":
    main()
