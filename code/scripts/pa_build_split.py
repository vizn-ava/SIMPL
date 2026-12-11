#!/usr/bin/env python3
"""Materializes the train/evaluation split for the pattern-memory experiments."""
from __future__ import annotations

import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_ROOT, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

CUTOFF = "2025-12-10 00:00:00"
SEED = 0
N_POS = N_NEG = 250
EXCLUDE_USERS = {"P15"}

NAME_MAP = {}
for line in open(DATA_ROOT / "volunteer_id_map.csv",
                 encoding="utf-8-sig").read().splitlines()[1:]:
    _, old, new = line.split(",")
    NAME_MAP[old] = new


def main():
    cut = pd.Timestamp(CUTOFF)

    ev = load_all_events()
    ev["ts"] = pd.to_datetime(ev["start_time"].str.replace("T", " ").str[:19])
    train = ev[ev["ts"] < cut]
    train_keys = train["event_key"].tolist()
    per_user_train = {
        p: {"n_events": int(len(g)), "n_ai": int(g["is_llm_event"].sum())}
        for p, g in train.groupby("participant")
    }

    pool = load_pool()
    cand = [s for s in pool
            if s["user"] not in EXCLUDE_USERS
            and pd.Timestamp(s["timestamp"].replace("T", " ")[:19]) >= cut]
    pos = sorted([s for s in cand if s["label"] == 1], key=lambda s: s["sid"])
    neg = sorted([s for s in cand if s["label"] == 0], key=lambda s: s["sid"])
    rng = random.Random(SEED)
    eval_sel = sorted(rng.sample(pos, N_POS) + rng.sample(neg, N_NEG), key=lambda s: s["sid"])
    eval_sids = [s["sid"] for s in eval_sel]

    by_user = defaultdict(lambda: {"pos": 0, "neg": 0})
    for s in eval_sel:
        by_user[s["user"]]["pos" if s["label"] else "neg"] += 1

    cold_users = []
    for user in by_user:
        vol = NAME_MAP.get(user)
        info = per_user_train.get(vol, {"n_events": 0, "n_ai": 0})
        if info["n_events"] == 0:
            cold_users.append(user)

    split = {
        "version": "v1",
        "cutoff": CUTOFF,
        "seed": SEED,
        "definition": {
            "train": "28k 库 start_time < cutoff 的全部事件（SAE/规则/命名/意图自标唯一数据源）",
            "eval": f"6000 池 current 时间 >= cutoff 且非排除用户，分层抽 {N_POS}正+{N_NEG}负（seed {SEED}）",
            "excluded_users": sorted(EXCLUDE_USERS),
            "cold_users": sorted(cold_users),
        },
        "train": {
            "n_events": len(train_keys),
            "n_ai": int(train["is_llm_event"].sum()),
            "per_user": per_user_train,
            "event_keys": train_keys,
        },
        "eval": {
            "n": len(eval_sids),
            "n_pos": N_POS,
            "per_user": {u: dict(c) for u, c in sorted(by_user.items())},
            "sids": eval_sids,
        },
    }

    out = OUTPUT_ROOT / "proagent" / "split_v1.json"
    json.dump(split, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"写入 {out}")
    print(f"训练期: {len(train_keys)} 事件（AI {split['train']['n_ai']}）, "
          f"{len(per_user_train)} 用户")
    print(f"评测集: {len(eval_sids)} 条（候选 正{len(pos)}/负{len(neg)}）")
    print(f"{'用户':<14}{'评测正':>6}{'评测负':>6}{'训练事件':>9}{'训练AI':>7}")
    for user, c in sorted(by_user.items(), key=lambda kv: -(kv[1]['pos'] + kv[1]['neg'])):
        vol = NAME_MAP.get(user)
        info = per_user_train.get(vol, {"n_events": 0, "n_ai": 0})
        cold = "  <- 冷启动(仅共性规则)" if info["n_events"] == 0 else ""
        print(f"{user:<14}{c['pos']:>6}{c['neg']:>6}{info['n_events']:>9}{info['n_ai']:>7}{cold}")


if __name__ == "__main__":
    main()
