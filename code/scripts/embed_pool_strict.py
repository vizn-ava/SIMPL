#!/usr/bin/env python3
"""Strict-masked embeddings for the full pool (AI placeholders deleted before re-embedding)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from embed_28k_unified import embed_df, load_env_key  # noqa: E402
from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
SRC = PA / "sample_embeddings_masked.parquet"
TEST_DONE = PA / "emb_test_strict_masked.parquet"
TMP = PA / "emb_train_strict_masked.parquet"
DST = PA / "sample_embeddings_strict.parquet"


def strict(t: str) -> str:
    t = t.replace("[AI]", " ")
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t


def main():
    src = pd.read_parquet(SRC).set_index("sid")
    done = pd.read_parquet(TEST_DONE).set_index("sid")

    todo_rows = []
    reuse = {}
    for sid in src.index:
        t1 = strict(str(src.loc[sid, "embed_text"]))
        if sid in done.index and str(done.loc[sid, "embed_text"]) == t1:
            reuse[sid] = np.asarray(done.loc[sid, "embedding"], np.float32)
        else:
            todo_rows.append({"sid": sid, "user": src.loc[sid, "user"],
                              "timestamp": src.loc[sid, "timestamp"],
                              "label": int(src.loc[sid, "label"]),
                              "intent": src.loc[sid, "intent"],
                              "embed_text": t1})
    print(f"total={len(src)} reuse={len(reuse)} to_embed={len(todo_rows)}",
          flush=True)

    if todo_rows:
        import httpx
        from openai import OpenAI
        client = OpenAI(api_key=load_env_key(),
                        base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                        http_client=httpx.Client(trust_env=False, timeout=120))
        embed_df(pd.DataFrame(todo_rows), TMP, client, "text-embedding-v3", 1024, 10)
        fresh = pd.read_parquet(TMP).set_index("sid")
    else:
        fresh = pd.DataFrame()

    out = []
    for sid in src.index:
        if sid in reuse:
            vec = reuse[sid]
        else:
            vec = np.asarray(fresh.loc[sid, "embedding"], np.float32)
        out.append({"sid": sid, "user": src.loc[sid, "user"],
                    "timestamp": src.loc[sid, "timestamp"],
                    "label": int(src.loc[sid, "label"]),
                    "intent": src.loc[sid, "intent"],
                    "embed_text": strict(str(src.loc[sid, "embed_text"])),
                    "embedding": vec.tolist(),
                    "embed_model": "text-embedding-v3", "embed_dim": 1024})
    pd.DataFrame(out).to_parquet(DST, index=False)
    print(f"saved {len(out)} -> {DST}", flush=True)
    print("STRICT_POOL_DONE", flush=True)


if __name__ == "__main__":
    main()
