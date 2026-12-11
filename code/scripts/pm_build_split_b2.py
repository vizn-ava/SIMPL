#!/usr/bin/env python3
"""Materializes the LOUO split for the pattern-rule memory (official test user held out)."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_ROOT, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_official_split, load_pool  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

TEST_USER_OLD = "P10"
NAME_MAP = {}
for line in open(DATA_ROOT / "volunteer_id_map.csv",
                 encoding="utf-8-sig").read().splitlines()[1:]:
    _, old, new = line.split(",")
    NAME_MAP[old] = new
TEST_VOL = NAME_MAP[TEST_USER_OLD]

ev = load_all_events()
train = ev[ev["participant"] != TEST_VOL]
train_keys = train["event_key"].tolist()

pool = load_pool()
r3 = []
for s in pool:
    if s["label"] != 1 or s["user"] == TEST_USER_OLD:
        continue
    vol = NAME_MAP.get(s["user"])
    if vol is None:
        continue
    r3.append({"event_key": f"{vol}:{s['current']['event_id']}",
               "intent": s["intent"], "user": s["user"]})

test_sids = [s["sid"] for s in load_official_split("test")]

split = {
    "version": "b2",
    "definition": {
        "train": "28k 库中除官方 test 用户（P10）外全部事件（LOUO）",
        "r3_labels": "非 test 用户的池内正例官方意图标注",
        "eval": "官方 test split 293 条（P10）",
    },
    "test_user": {"old": TEST_USER_OLD, "vol": TEST_VOL},
    "train": {
        "n_events": len(train_keys),
        "n_ai": int(train["is_llm_event"].sum()),
        "n_users": int(train["participant"].nunique()),
        "event_keys": train_keys,
    },
    "r3_labels": r3,
    "eval": {"n": len(test_sids), "sids": test_sids},
}
out = OUTPUT_ROOT / "proagent" / "split_b2.json"
json.dump(split, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(f"写入 {out}")
print(f"训练: {len(train_keys)} 事件, AI {split['train']['n_ai']}, {split['train']['n_users']} 用户")
print(f"R3 标签: {len(r3)} 条（意图分布 top6）")
from collections import Counter
for k, v in Counter(x["intent"] for x in r3).most_common(6):
    print(f"   {k}: {v}")
print(f"评测: {len(test_sids)} 条")

emb = pd.read_parquet(OUTPUT_ROOT / "event_embeddings.parquet", columns=["event_key"])
have = set(emb["event_key"])
miss_train = sum(1 for k in train_keys if k not in have)
test_samples = load_official_split("test")
hist_keys = {f"{TEST_VOL}:{e['event_id']}" for s in test_samples
             for e in (s["history"] + [s["current"]])}
miss_eval = sum(1 for k in hist_keys if k not in have)
print(f"嵌入覆盖: 训练缺 {miss_train}/{len(train_keys)}, 评测上下文缺 {miss_eval}/{len(hist_keys)}")
