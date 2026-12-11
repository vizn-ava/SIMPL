#!/usr/bin/env python3
"""Recency rules R0/S0: burstiness of AI use in the training streams."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402

H = 3
W = 5
RULES = OUTPUT_ROOT / "proagent" / "pm_rules_b2.json"

split = json.load(open(OUTPUT_ROOT / "proagent" / "split_b2.json", encoding="utf-8"))
train_keys = set(split["train"]["event_keys"])

emb = pd.read_parquet(OUTPUT_ROOT / "event_embeddings_v2.parquet",
                      columns=["event_key", "participant", "start_time", "is_llm_event"])
tr = emb[emb["event_key"].isin(train_keys)].copy()

rows = []
for p, g in tr.groupby("participant"):
    g = g.sort_values("start_time")
    ai = g["is_llm_event"].to_numpy().astype(bool)
    n = len(ai)
    if n < 20:
        continue
    fut = np.zeros(n, bool)
    for d in range(1, H + 1):
        fut[:-d] |= ai[d:]
    recent = np.zeros(n, bool)
    for d in range(0, W):
        if d == 0:
            recent |= ai
        else:
            recent[d:] |= ai[:-d]
    m1, m0 = recent, ~recent
    if m1.sum() >= 10 and m0.sum() >= 10:
        rows.append({"user": p, "n": n,
                     "p_ai_given_recent": float(fut[m1].mean()), "n_recent": int(m1.sum()),
                     "p_ai_given_cold": float(fut[m0].mean()), "n_cold": int(m0.sum()),
                     "base": float(fut.mean())})

df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
pooled_r = float(np.average(df["p_ai_given_recent"], weights=df["n_recent"]))
pooled_c = float(np.average(df["p_ai_given_cold"], weights=df["n_cold"]))
pooled_b = float(np.average(df["base"], weights=df["n"]))
n_users_r = int((df["p_ai_given_recent"] > df["base"]).sum())
n_users_c = int((df["p_ai_given_cold"] < df["base"]).sum())
print(f"\n汇总: base={pooled_b:.3f}  recent→{pooled_r:.3f} ({n_users_r}/{len(df)}用户同向)  "
      f"cold→{pooled_c:.3f} ({n_users_c}/{len(df)}用户同向)")

data = json.load(open(RULES, encoding="utf-8"))
data["rules"] = [r for r in data["rules"] if r["type"] not in ("R0", "S0")]
data["rules"].insert(0, {
    "rule_id": "R0-recency", "type": "R0", "atoms": [],
    "n": int(df["n_recent"].sum()), "trigger": round(pooled_r, 4),
    "base": round(pooled_b, 4), "lift": round(pooled_r / pooled_b, 2),
    "p": 0.0, "cross_user": n_users_r,
    "intent_dist": {}, "window": W, "horizon": H,
    "desc": "session continuation: user interacted with an AI assistant within the last few events",
})
data["rules"].insert(1, {
    "rule_id": "S0-cold", "type": "S0", "atoms": [],
    "n": int(df["n_cold"].sum()), "trigger": round(pooled_c, 4),
    "base": round(pooled_b, 4), "lift": round(pooled_c / pooled_b, 2),
    "p": 0.0, "cross_user": n_users_c,
    "intent_dist": {}, "window": W, "horizon": H,
    "desc": "cold context: no AI interaction in the recent events",
})
json.dump(data, open(RULES, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"R0/S0 已写入 {RULES}")
