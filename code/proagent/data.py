"""Loading of the official 6,000-sample pool and rendering of the four-part prompt input (Appendix D)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

DATA_DIR = Path(os.environ.get("PROAGENTBENCH_ROOT", "<PROAGENTBENCH_ROOT>"))
POS_FILE = "llm_dataset_3000_final.json"
NEG_FILE = "non_llm_dataset_3000_with_summaries.json"


def load_pool() -> list[dict]:
    samples = []
    for fname, label in [(POS_FILE, 1), (NEG_FILE, 0)]:
        data = json.load(open(DATA_DIR / fname, encoding="utf-8"))
        tag = "pos" if label else "neg"
        for i, r in enumerate(data):
            conv = r["current_events"].get("conversation") or {}
            queries = [q.strip() for q in conv.get("user_queries", []) if q and q.strip()]
            samples.append({
                "sid": f"{tag}_{i:04d}",
                "label": label,
                "user": r["meta_data"]["user"],
                "timestamp": r["meta_data"]["timestamp"],
                "intent": (r["label"].get("user_intention") or "").strip() or None,
                "queries": queries,
                "history": r["histroy_events"],
                "current": r["current_events"],
            })
    return samples


def select_samples(samples: list[dict], n: int, seed: int = 0) -> list[dict]:
    if n <= 0 or n >= len(samples):
        return samples
    pos = [s for s in samples if s["label"] == 1]
    neg = [s for s in samples if s["label"] == 0]
    rng = random.Random(seed)
    k = n // 2
    return sorted(rng.sample(pos, k) + rng.sample(neg, n - k), key=lambda s: s["sid"])


def _hhmmss(ts: str) -> str:
    return ts[11:19] if len(ts) >= 19 else ts


def render_history(history: list[dict]) -> str:
    if not history:
        return "(no activity records in the past 5 minutes)"
    evs = sorted(history, key=lambda e: e.get("start_time") or "")
    lines = []
    for e in evs:
        dur = int(e.get("duration_seconds") or 0)
        summ = (e.get("event_summary") or "").strip()
        line = (
            f"- [{_hhmmss(e.get('start_time') or '')}] app={e.get('app_name', '?')} | "
            f"title={e.get('window_title', '?')} | duration={dur}s | {summ}"
        )
        queries = (e.get("conversation") or {}).get("user_queries") or []
        if queries and str(queries[0]).strip():
            line += f" (问: {str(queries[0]).strip()[:40]})"
        lines.append(line)
    return "\n".join(lines)


OFFICIAL_SPLIT_DIR = Path(os.environ.get("PROAGENTBENCH_SPLIT_DIR", DATA_DIR / "splits"))


def load_official_split(name: str = "test") -> list[dict]:
    p = OFFICIAL_SPLIT_DIR / f"{name}.jsonl"
    samples = []
    for i, line in enumerate(open(p, encoding="utf-8")):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        conv = r["current_events"].get("conversation") or {}
        queries = [q.strip() for q in conv.get("user_queries", []) if q and q.strip()]
        label = 1 if r.get("label", {}).get("do_user_need_help") else 0
        samples.append({
            "sid": f"{name}_{i:04d}",
            "label": label,
            "user": r["meta_data"]["user"],
            "timestamp": r["meta_data"]["timestamp"],
            "intent": (r["label"].get("user_intention") or "").strip() or None,
            "queries": queries,
            "history": r["histroy_events"],
            "current": r["current_events"],
        })
    return samples


def render_screen_content(current: dict, max_shots: int = 6, max_chars: int = 1200) -> str:
    shots = current.get("screenshots") or []
    if not shots:
        return "(no screenshot content available)"
    if len(shots) > max_shots:
        idx = [round(i * (len(shots) - 1) / (max_shots - 1)) for i in range(max_shots)]
        shots = [shots[i] for i in sorted(set(idx))]
    seen, parts = set(), []
    for s in shots:
        t = (s.get("summary") or "").strip()
        if t and t not in seen:
            seen.add(t)
            parts.append(f"[{_hhmmss(s.get('timestamp') or '')}] {t}")
    text = "\n".join(parts) if parts else "(no screenshot content available)"
    return text[:max_chars]


def render_context(sample: dict) -> str:
    cur = sample["current"]
    cur_summary = (cur.get("event_summary") or "").strip()[:200]
    ts = (cur.get("start_time") or sample["timestamp"]).replace("T", " ")[:19]
    return (
        "## Recent Activity Context (past 5 minutes)\n"
        f"{render_history(sample['history'])}\n\n"
        "## Current State\n"
        f"- Time: {ts}\n"
        f"- Application: {cur.get('app_name', '?')}\n"
        f"- Window Title: {cur.get('window_title', '?')}\n"
        f"- Screen Summary: {cur_summary}\n\n"
        "## Screen Content (extracted from current screen)\n"
        f"{render_screen_content(cur)}"
    )
