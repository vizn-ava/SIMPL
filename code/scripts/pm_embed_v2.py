#!/usr/bin/env python3
"""Re-embeds raw-stream events with the v2 text ([app] window title | summary)."""
from __future__ import annotations

import io
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    DATA_ROOT, DB_FILENAME, EMBED_DIMENSIONS, EMBED_MODEL, OUTPUT_ROOT, VOLUNTEER_PREFIX,
)

OUT = OUTPUT_ROOT / "event_embeddings_v2.parquet"


def load_events_with_title() -> pd.DataFrame:
    frames = []
    for d in sorted(p for p in DATA_ROOT.iterdir()
                    if p.is_dir() and p.name.startswith(VOLUNTEER_PREFIX)):
        db = d / DB_FILENAME
        if not db.exists():
            continue
        con = sqlite3.connect(db)
        df = pd.read_sql_query(
            "SELECT id, start_time, app_name, window_title, is_llm_event, "
            "COALESCE(event_summary,'') AS event_summary FROM events "
            "ORDER BY start_time ASC, id ASC", con)
        con.close()
        df.insert(0, "participant", d.name)
        df["event_key"] = df["participant"] + ":" + df["id"].astype(int).astype(str)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_text(r) -> str:
    app = str(r["app_name"] or "?")
    title = str(r["window_title"] or "").strip()[:80]
    summ = str(r["event_summary"] or "").strip()[:300]
    return f"[{app}] {title} | {summ}"


def main():
    ev = load_events_with_title()
    ev["embed_text"] = ev.apply(build_text, axis=1)
    print(f"事件 {len(ev)}", flush=True)

    cached = None
    if OUT.exists():
        cached = pd.read_parquet(OUT)
        done = set(cached["event_key"])
        print(f"缓存 {len(done)} 条", flush=True)
        pending = ev[~ev["event_key"].isin(done)].reset_index(drop=True)
    else:
        pending = ev
    if pending.empty:
        print("已全部完成")
        return

    from openai import OpenAI
    client = OpenAI(api_key=os.environ["DASHSCOPE_API_KEY"].strip(),
                    base_url=os.environ.get("DASHSCOPE_BASE_URL",
                                            "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    texts = pending["embed_text"].tolist()
    vecs: list[np.ndarray] = []
    t0 = time.time()
    B = 10

    def checkpoint():
        part = pending.iloc[: len(vecs)].copy()
        part["embedding"] = [v.tolist() for v in vecs]
        merged = pd.concat([cached, part], ignore_index=True) if cached is not None else part
        merged.to_parquet(OUT, index=False)

    for i in range(0, len(texts), B):
        batch = texts[i:i + B]
        for attempt in range(5):
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, input=batch,
                                                dimensions=EMBED_DIMENSIONS,
                                                encoding_format="float")
                vecs.extend(np.asarray(d.embedding, dtype=np.float32)
                            for d in sorted(resp.data, key=lambda x: x.index))
                break
            except Exception as e:
                if attempt == 4:
                    checkpoint()
                    raise
                time.sleep(2 ** attempt)
        if len(vecs) % 2000 < B or len(vecs) >= len(texts):
            checkpoint()
            el = time.time() - t0
            print(f"  {len(vecs)}/{len(texts)} | {el:.0f}s | "
                  f"剩余约 {el / max(len(vecs), 1) * (len(texts) - len(vecs)):.0f}s", flush=True)
    print(f"完成 → {OUT}")


if __name__ == "__main__":
    main()
