#!/usr/bin/env python3
"""Embeds the raw-stream events and the 6,000 benchmark samples with one reduced template."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

RAW_DIR = Path(r"<PROJECT_ROOT>")
OUT28 = OUTPUT_ROOT / "proagent" / "emb28k_raw.parquet"
OUT6K = OUTPUT_ROOT / "proagent" / "emb6000_reduced.parquet"
HIST_WINDOW_SEC = 300
HIST_MAX = 20


def _hhmmss(ts: str) -> str:
    m = re.search(r"(\d{2}:\d{2}:\d{2})", ts)
    return m.group(1) if m else ts[:8]


def _parse_ts(ts) -> datetime | None:
    if not ts:
        return None
    ts = str(ts).strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts[:26], fmt)
        except ValueError:
            continue
    return None


def build_text(app: str, window: str, hist_lines: list[str]) -> str:
    hist = "\n".join(hist_lines) if hist_lines else "(no activity records in the past 5 minutes)"
    return (f"App: {app or '?'}\n"
            f"Window: {(window or '?')[:120]}\n"
            f"Recent activity:\n{hist}")[:4000]


def hist_line(ts: str, app: str, title: str, dur: float) -> str:
    return f"- [{_hhmmss(ts)}] app={app or '?'} | title={(title or '?')[:60]} | duration={int(dur)}s"


def load_raw_rows() -> list[dict]:
    id_map = {}
    import csv
    for row in csv.DictReader(open(RAW_DIR / "volunteer_id_map.csv", encoding="utf-8-sig")):
        id_map[row["new_name"]] = row["old_name"]

    rows = []
    for f in sorted(RAW_DIR.glob("志愿者*.json")):
        d = json.load(open(f, encoding="utf-8"))
        vol_name = d["metadata"]["participant_name"]
        old = id_map.get(vol_name, vol_name)
        evs = []
        for e in d["events"]:
            c = (e.get("content") or [{}])[0]
            t0, t1 = _parse_ts(e.get("start_time")), _parse_ts(e.get("end_time"))
            if t0 is None:
                continue
            dur = (t1 - t0).total_seconds() if t1 else 0.0
            is_llm = e.get("is_llm_event")
            evs.append({
                "eid": e.get("event_id"),
                "t": t0,
                "ts": e.get("start_time", ""),
                "app": c.get("application") or "",
                "win": c.get("window") or "",
                "dur": max(dur, 0.0),
                "label": 1 if (is_llm is True or str(is_llm) == "True") else 0,
            })
        evs.sort(key=lambda x: x["t"])
        for i, e in enumerate(evs):
            hist = []
            j = i - 1
            while j >= 0 and len(hist) < HIST_MAX:
                p = evs[j]
                if (e["t"] - p["t"]).total_seconds() > HIST_WINDOW_SEC:
                    break
                hist.append(hist_line(p["ts"], p["app"], p["win"], p["dur"]))
                j -= 1
            hist.reverse()
            rows.append({
                "sid": f"raw_{e['eid']}",
                "user": old,
                "timestamp": e["t"].isoformat(),
                "label": e["label"],
                "intent": "",
                "embed_text": build_text(e["app"], e["win"], hist),
            })
    return rows


def load_bench_rows() -> list[dict]:
    rows = []
    for s in load_pool():
        cur = s["current"]
        hist = []
        evs = sorted(s["history"], key=lambda e: e.get("start_time") or "")
        for e in evs[-HIST_MAX:]:
            hist.append(hist_line(e.get("start_time") or "", e.get("app_name") or "",
                                  e.get("window_title") or "", float(e.get("duration_seconds") or 0)))
        rows.append({
            "sid": s["sid"],
            "user": s["user"],
            "timestamp": s["timestamp"],
            "label": int(s["label"]),
            "intent": s.get("intent") or "",
            "embed_text": build_text(cur.get("app_name") or "", cur.get("window_title") or "", hist),
        })
    return rows


def load_env_key() -> str:
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if key:
        return key
    for p in (ROOT / ".env", ROOT / ".env.example"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                m = re.match(r"\s*DASHSCOPE_API_KEY\s*=\s*(\S+)", line)
                if m:
                    return m.group(1).strip()
    raise EnvironmentError("需要 DASHSCOPE_API_KEY")


def embed_df(df: pd.DataFrame, out: Path, client, model: str, dim: int, batch: int):
    df = df.copy()
    df["text_hash"] = [hashlib.sha256(t.encode("utf-8")).hexdigest()[:16] for t in df["embed_text"]]
    cached = pd.read_parquet(out) if out.exists() else None
    if cached is not None:
        done = set(zip(cached["sid"], cached["text_hash"]))
        pending = df.loc[[(r.sid, r.text_hash) not in done for r in df.itertuples()]].reset_index(drop=True)
        print(f"[{out.name}] 缓存 {len(cached)},待嵌入 {len(pending)}", flush=True)
    else:
        pending = df
        print(f"[{out.name}] 待嵌入 {len(pending)}", flush=True)
    if pending.empty:
        return

    texts = pending["embed_text"].tolist()
    vecs: list[np.ndarray] = []
    t0 = time.time()

    def checkpoint():
        part = pending.iloc[: len(vecs)].copy()
        part["embedding"] = [v.tolist() for v in vecs]
        part["embed_model"] = model
        merged = pd.concat([cached, part], ignore_index=True) if cached is not None else part
        merged = merged.drop_duplicates(subset=["sid"], keep="last")
        out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(out, index=False)

    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        for attempt in range(8):
            try:
                resp = client.embeddings.create(model=model, input=chunk,
                                                encoding_format="float", dimensions=dim)
                vecs.extend(np.asarray(x.embedding, dtype=np.float32)
                            for x in sorted(resp.data, key=lambda r: r.index))
                break
            except Exception as e:
                if attempt == 7:
                    checkpoint()
                    raise
                time.sleep(min(2 ** attempt, 30))
        if len(vecs) % 500 < batch or len(vecs) >= len(texts):
            checkpoint()
            el = time.time() - t0
            print(f"  {len(vecs)}/{len(texts)} | {el:.0f}s | 剩余约 "
                  f"{el / max(len(vecs), 1) * (len(texts) - len(vecs)):.0f}s", flush=True)
    checkpoint()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="text-embedding-v3")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=10)
    args = ap.parse_args()

    raw = pd.DataFrame(load_raw_rows())
    bench = pd.DataFrame(load_bench_rows())
    print(f"raw 28k: {len(raw)} (pos {raw['label'].mean():.1%})  "
          f"bench: {len(bench)} (pos {bench['label'].mean():.1%})")
    print("--- raw 样例 ---")
    print(raw.iloc[500]["embed_text"][:400])

    import httpx
    from openai import OpenAI
    client = OpenAI(api_key=load_env_key(),
                    base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=120))

    embed_df(bench, OUT6K, client, args.model, args.dim, args.batch)
    embed_df(raw, OUT28, client, args.model, args.dim, args.batch)
    print("ALL_EMBED_DONE")


if __name__ == "__main__":
    main()
