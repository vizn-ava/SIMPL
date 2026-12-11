#!/usr/bin/env python3
"""Diagnoses evaluation-pool versus raw-stream time ranges under two split definitions."""
from __future__ import annotations

import io
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_ROOT  # noqa: E402
from proagent.data import load_pool, select_samples  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

NAME_MAP = {}
for line in open(DATA_ROOT / "volunteer_id_map.csv",
                 encoding="utf-8-sig").read().splitlines()[1:]:
    _, old, new = line.split(",")
    NAME_MAP[old] = new

pool = load_pool()
sel500 = select_samples(pool, 500, 0)
ev = load_all_events()
ev["ts"] = pd.to_datetime(ev["start_time"].str.replace("T", " ").str[:19])

by_user = defaultdict(list)
for s in pool:
    by_user[s["user"]].append(s)

print(f"{'用户':<14}{'池样本':>7}{'池最早':>12}{'池最晚':>7}{'库事件':>8}{'A:训练期事件':>10}{'A:训练AI':>8}")
rows = []
for user, ss in sorted(by_user.items(), key=lambda kv: -len(kv[1])):
    vol = NAME_MAP.get(user)
    tss = sorted(s["timestamp"] for s in ss)
    t0, t1 = tss[0][:16].replace("T", " "), tss[-1][5:10]
    if vol is None:
        print(f"{user:<14}{len(ss):>7}{t0:>12}{t1:>7}{'无库':>8}")
        continue
    sub = ev[ev["participant"] == vol]
    cut = pd.Timestamp(tss[0].replace("T", " ")[:19])
    tr = sub[sub["ts"] < cut]
    rows.append((user, vol, len(ss), cut, len(sub), len(tr), int(tr["is_llm_event"].sum())))
    print(f"{user:<14}{len(ss):>7}{t0:>12}{t1:>7}{len(sub):>8}{len(tr):>10}{int(tr['is_llm_event'].sum()):>8}")

tot_tr = sum(r[5] for r in rows)
tot_ai = sum(r[6] for r in rows)
print(f"\n切法A 合计：训练期事件 {tot_tr}（AI {tot_ai}）/ 库总 {len(ev)}")

print("\n切法C 候选（全局日期；训练=cutoff前全部事件；评测=池中 cutoff 后样本）")
print(f"{'cutoff':<8}{'训练事件':>9}{'训练AI':>8}{'池样本(后)':>10}{'正':>6}{'负':>6}{'500抽样中(后)':>12}{'正':>6}")
for day in ["2025-12-05", "2025-12-08", "2025-12-10", "2025-12-12", "2025-12-15"]:
    cut = pd.Timestamp(day)
    tr = ev[ev["ts"] < cut]
    post = [s for s in pool if s["timestamp"].replace("T", " ") >= day]
    post_pos = sum(s["label"] for s in post)
    post500 = [s for s in sel500 if s["timestamp"].replace("T", " ") >= day]
    p500_pos = sum(s["label"] for s in post500)
    print(f"{day[5:]:<8}{len(tr):>9}{int(tr['is_llm_event'].sum()):>8}{len(post):>10}{post_pos:>6}"
          f"{len(post) - post_pos:>6}{len(post500):>12}{p500_pos:>6}")

print("\n切法C(12-10) 每用户训练期：")
cut = pd.Timestamp("2025-12-10")
for user, ss in sorted(by_user.items(), key=lambda kv: -len(kv[1])):
    vol = NAME_MAP.get(user)
    if vol is None:
        continue
    sub = ev[(ev["participant"] == vol) & (ev["ts"] < cut)]
    n_post = sum(1 for s in ss if s["timestamp"].replace("T", " ") >= "2025-12-10")
    print(f"  {user:<14} 训练事件{len(sub):>6} AI{int(sub['is_llm_event'].sum()):>5} | 评测样本(后){n_post:>5}")
