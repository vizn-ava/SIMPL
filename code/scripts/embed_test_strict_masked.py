#!/usr/bin/env python3
"""Strict-masked embeddings for the test fold (train-clean / test-masked protocol)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from embed_28k_unified import embed_df, load_env_key  # noqa: E402
from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

SRC = OUTPUT_ROOT / "proagent" / "sample_embeddings_masked.parquet"
DST = OUTPUT_ROOT / "proagent" / "emb_test_strict_masked.parquet"


def strict(t: str) -> str:
    t = t.replace("[AI]", " ")
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t


def main():
    emb = pd.read_parquet(SRC).set_index("sid")
    pool = load_pool()
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    te = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        te += [x["sid"] for x in ss[int(len(ss) * 0.7):] if x["sid"] in emb.index]

    rows = []
    n_changed = 0
    for sid in te:
        t0 = str(emb.loc[sid, "embed_text"])
        t1 = strict(t0)
        if t1 != t0:
            n_changed += 1
        rows.append({"sid": sid, "user": "", "timestamp": "", "label": 0,
                     "intent": "", "embed_text": t1})
    print(f"test={len(rows)}  含[AI]占位而被删改的={n_changed}", flush=True)

    import httpx
    from openai import OpenAI
    client = OpenAI(api_key=load_env_key(),
                    base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=120))
    embed_df(pd.DataFrame(rows), DST, client, "text-embedding-v3", 1024, 10)
    print("STRICT_EMBED_DONE", flush=True)


if __name__ == "__main__":
    main()
