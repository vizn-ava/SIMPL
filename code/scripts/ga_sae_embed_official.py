#!/usr/bin/env python3
"""Serializes the 6,000 ProAgentBench samples with the official context template and embeds them."""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, EMBED_DIMENSIONS, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool, render_history, render_screen_content  # noqa: E402

OUT = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"


def build_context_text(sample: dict) -> str:
    cur = sample["current"]
    app = str(cur.get("app_name") or "?")
    window = str(cur.get("window_title") or "?")[:120]
    screen = (cur.get("event_summary") or "").strip()[:200]
    shots = render_screen_content(cur, max_shots=4, max_chars=400)
    if shots and "no screenshot" not in shots:
        screen = (screen + " | " + shots.replace("\n", " "))[:200]
    recent = render_history(sample["history"])[:1500]
    text = (
        f"App: {app}\n"
        f"Window: {window}\n"
        f"Screen: {screen}\n"
        f"Recent activity:\n{recent}"
    )
    return text[:6000]


def text_hash(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="text-embedding-v3",
                    help="text-embedding-v3 或 text-embedding-v4")
    ap.add_argument("--dim", type=int, default=EMBED_DIMENSIONS)
    ap.add_argument("--batch", type=int, default=10)
    args = ap.parse_args()

    pool = load_pool()
    rows = []
    for s in pool:
        t = build_context_text(s)
        rows.append({
            "sid": s["sid"],
            "user": s["user"],
            "timestamp": s["timestamp"],
            "label": int(s["label"]),
            "intent": s.get("intent") or "",
            "embed_text": t,
            "text_hash": text_hash(t),
            "text_len": len(t),
        })
    df = pd.DataFrame(rows)
    print(f"样本 {len(df)} | 文本长度 med={df['text_len'].median():.0f} "
          f"p90={df['text_len'].quantile(0.9):.0f}", flush=True)
    print("--- 样例文本 ---")
    print(df.iloc[0]["embed_text"][:500])
    print("---------------", flush=True)

    cached = None
    if OUT.exists():
        cached = pd.read_parquet(OUT)
        done = set(zip(cached["sid"], cached["text_hash"]))
        print(f"缓存 {len(cached)} 条", flush=True)
        mask = [((r.sid, r.text_hash) not in done) for r in df.itertuples()]
        pending = df.loc[mask].reset_index(drop=True)
    else:
        pending = df
    if pending.empty:
        print(f"已全部完成 → {OUT}")
        return

    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("需要 DASHSCOPE_API_KEY")
    import httpx
    from openai import OpenAI
    http = httpx.Client(trust_env=False, timeout=120.0)
    client = OpenAI(
        api_key=key,
        base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
        http_client=http,
    )

    texts = pending["embed_text"].tolist()
    vecs: list[np.ndarray] = []
    t0 = time.time()
    B = args.batch

    def checkpoint():
        part = pending.iloc[: len(vecs)].copy()
        part["embedding"] = [v.tolist() for v in vecs]
        part["embed_model"] = args.model
        part["embed_dim"] = args.dim
        merged = pd.concat([cached, part], ignore_index=True) if cached is not None else part
        merged = merged.drop_duplicates(subset=["sid"], keep="last")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(OUT, index=False)

    for i in range(0, len(texts), B):
        batch = texts[i:i + B]
        for attempt in range(6):
            try:
                kwargs = dict(model=args.model, input=batch, encoding_format="float")
                kwargs["dimensions"] = args.dim
                resp = client.embeddings.create(**kwargs)
                vecs.extend(
                    np.asarray(d.embedding, dtype=np.float32)
                    for d in sorted(resp.data, key=lambda x: x.index)
                )
                break
            except Exception as e:
                print(f"  retry {attempt+1}: {e}", flush=True)
                if attempt == 5:
                    checkpoint()
                    raise
                time.sleep(2 ** attempt)
        if len(vecs) % 200 < B or len(vecs) >= len(texts):
            checkpoint()
            el = time.time() - t0
            print(f"  {len(vecs)}/{len(texts)} | {el:.0f}s | "
                  f"剩余约 {el / max(len(vecs), 1) * (len(texts) - len(vecs)):.0f}s",
                  flush=True)
    checkpoint()
    print(f"完成 → {OUT}  n={len(pd.read_parquet(OUT))}")


if __name__ == "__main__":
    main()
