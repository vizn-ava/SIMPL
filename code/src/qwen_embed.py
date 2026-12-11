"""Qwen / DashScope text embeddings (OpenAI-compatible API) with a disk cache."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from config import (
    DASHSCOPE_BASE_URL,
    EMBED_BATCH_SIZE,
    EMBED_DIMENSIONS,
    EMBED_MODEL,
    EMBED_TEXT_FIELDS,
    OUTPUT_ROOT,
)


def _build_client() -> OpenAI:
    import httpx
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "请设置环境变量 DASHSCOPE_API_KEY（可复制 .env.example 为 .env，勿提交 Git）"
        )
    base_url = os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL).strip()
    http = httpx.Client(trust_env=False, timeout=120.0)
    return OpenAI(api_key=api_key, base_url=base_url, http_client=http)


def event_to_text(row: pd.Series, fields: tuple[str, ...] = EMBED_TEXT_FIELDS) -> str:
    parts = []
    for f in fields:
        if f == "app_name" and f in row:
            parts.append(f"[{row[f]}]")
        elif f in row and pd.notna(row[f]) and str(row[f]).strip():
            parts.append(str(row[f]).strip())
    return " ".join(parts) if parts else "(empty)"


def embed_texts(
    texts: list[str],
    *,
    model: str = EMBED_MODEL,
    dimensions: int = EMBED_DIMENSIONS,
    batch_size: int = EMBED_BATCH_SIZE,
    max_retries: int = 5,
    show_progress: bool = True,
) -> np.ndarray:
    client = _build_client()
    all_vecs: list[list[float]] = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, total=n_batches, desc="Embedding", file=sys.stdout)

    for i in iterator:
        batch = texts[i : i + batch_size]
        for attempt in range(max_retries):
            try:
                resp = client.embeddings.create(
                    model=model,
                    input=batch,
                    dimensions=dimensions,
                    encoding_format="float",
                )
                data_sorted = sorted(resp.data, key=lambda x: x.index)
                all_vecs.extend([d.embedding for d in data_sorted])
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                tqdm.write(f"[embed] 重试 {attempt + 1}/{max_retries}: {e}, 等待 {wait}s")
                time.sleep(wait)

    return np.asarray(all_vecs, dtype=np.float32)


def embed_events_dataframe(
    events_df: pd.DataFrame,
    cache_path: Path | None = None,
    force_refresh: bool = False,
    checkpoint_every: int = 50,
) -> pd.DataFrame:
    if cache_path is None:
        cache_path = OUTPUT_ROOT / "event_embeddings.parquet"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    df = events_df.drop_duplicates(subset=["event_key"]).copy()
    df["embed_text"] = df.apply(event_to_text, axis=1)

    done_keys: set[str] = set()
    done_rows: list[pd.DataFrame] = []

    if cache_path.exists() and not force_refresh:
        cached = pd.read_parquet(cache_path)
        done_keys = set(cached["event_key"].tolist())
        done_rows.append(cached)
        print(f"缓存已有 {len(done_keys)} 条，跳过", flush=True)

    pending = df[~df["event_key"].isin(done_keys)].copy()
    if pending.empty:
        print(f"Embedding 已全部完成: {cache_path}", flush=True)
        return pd.concat(done_rows, ignore_index=True)

    keys = pending["event_key"].tolist()
    texts = pending["embed_text"].tolist()
    print(
        f"待 Embedding: {len(texts)} 条（模型 {EMBED_MODEL}, dim={EMBED_DIMENSIONS}）",
        flush=True,
    )

    batch_size = EMBED_BATCH_SIZE
    client = _build_client()
    n_batches = (len(texts) + batch_size - 1) // batch_size
    new_parts: list[pd.DataFrame] = []
    buf_keys: list[str] = []
    buf_texts: list[str] = []
    buf_vecs: list[np.ndarray] = []

    def _flush_buffer():
        nonlocal buf_keys, buf_texts, buf_vecs, done_rows, new_parts
        if not buf_keys:
            return
        part = pending[pending["event_key"].isin(buf_keys)].copy()
        part["embedding"] = [v.tolist() for v in buf_vecs]
        new_parts.append(part)
        done_rows.append(part)
        merged = pd.concat(done_rows, ignore_index=True)
        merged.to_parquet(cache_path, index=False)
        tqdm.write(f"  已写入缓存 {len(merged)} 条 → {cache_path}")
        buf_keys, buf_texts, buf_vecs = [], [], []

    for bi, start in enumerate(tqdm(range(0, len(texts), batch_size), total=n_batches, desc="Embedding")):
        batch = texts[start : start + batch_size]
        batch_keys = keys[start : start + batch_size]
        for attempt in range(5):
            try:
                resp = client.embeddings.create(
                    model=EMBED_MODEL,
                    input=batch,
                    dimensions=EMBED_DIMENSIONS,
                    encoding_format="float",
                )
                data_sorted = sorted(resp.data, key=lambda x: x.index)
                for k, d in zip(batch_keys, data_sorted):
                    buf_keys.append(k)
                    buf_vecs.append(np.asarray(d.embedding, dtype=np.float32))
                break
            except Exception as e:
                if attempt == 4:
                    _flush_buffer()
                    raise
                wait = 2 ** attempt
                tqdm.write(f"[embed] 重试: {e}, 等待 {wait}s")
                time.sleep(wait)

        if (bi + 1) % checkpoint_every == 0:
            _flush_buffer()

    _flush_buffer()
    result = pd.concat(done_rows, ignore_index=True)
    print(f"Embedding 完成，共 {len(result)} 条: {cache_path}", flush=True)
    return result
