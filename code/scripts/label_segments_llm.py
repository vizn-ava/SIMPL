"""Stage 1 of the early pipeline: LLM summaries of behavior segments.

Usage:
    python scripts/label_segments_llm.py
    python scripts/label_segments_llm.py --seg-file outputs/segments_L8.csv --workers 20
    python scripts/label_segments_llm.py --resume"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

DEFAULT_MODEL = "qwen-turbo"
MAX_RETRIES = 3
RETRY_BASE_SLEEP = 1.5


def _client() -> OpenAI:
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("请设置 DASHSCOPE_API_KEY")
    return OpenAI(api_key=key, base_url=DASHSCOPE_BASE_URL)


def _build_prompt(row: pd.Series, summaries: list[str]) -> str:
    events_text = "\n".join(f"  {i+1:>2}. {s[:120]}" for i, s in enumerate(summaries) if s)
    return (
        f"志愿者：{row['participant']}\n"
        f"时间段：{str(row['start_time_first'])[:16]} → {str(row['end_time_last'])[:16]}\n"
        f"主应用：{row.get('dominant_app', '未知')}\n\n"
        f"桌面操作摘要（按时间顺序，共{len(summaries)}条）：\n{events_text}\n\n"
        "请用2-3句话描述这段时间该用户在做什么（主要任务、工具、意图）。"
        "直接输出描述文本，不要加前缀或格式标记。"
    )


def _call_llm(client: OpenAI, model: str, prompt: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=200,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                return f"[ERROR: {e}]"
            time.sleep(RETRY_BASE_SLEEP * (2 ** attempt))
    return "[ERROR: max retries]"


def summarize_segment(
    args_tuple: tuple,
) -> tuple[int, dict]:
    sid, row, summaries, client, model = args_tuple
    prompt = _build_prompt(row, summaries)
    text = _call_llm(client, model, prompt)
    return int(sid), {
        "summary": text,
        "participant": str(row["participant"]),
        "start": str(row["start_time_first"])[:19],
        "end": str(row["end_time_last"])[:19],
        "dominant_app": str(row.get("dominant_app", "")),
    }


def main():
    parser = argparse.ArgumentParser(description="并发为每个行为段生成 LLM 摘要（Stage 1）")
    parser.add_argument(
        "--seg-file", type=Path, default=OUTPUT_ROOT / "segments_L64.csv",
        help="段表 CSV（含 event_keys 列）",
    )
    parser.add_argument("--out", type=Path, default=None, help="输出 JSON 路径（默认自动命名）")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=20, help="并发线程数")
    parser.add_argument("--resume", action="store_true", help="跳过已完成的段（断点续跑）")
    parser.add_argument("--limit", type=int, default=0, help="调试用：只处理前N段（0=全部）")
    args = parser.parse_args()

    if args.out is None:
        suffix = args.seg_file.stem  # e.g. segments_L64
        args.out = OUTPUT_ROOT / f"segment_summaries_{suffix}.json"

    print(f"读取段表: {args.seg_file}")
    segs = pd.read_csv(args.seg_file)
    print(f"  共 {len(segs)} 段")

    print("加载事件摘要…")
    events = load_all_events()
    key2sum: dict[str, str] = events.set_index("event_key")["event_summary"].to_dict()

    existing: dict[int, dict] = {}
    if args.resume and args.out.exists():
        with open(args.out, encoding="utf-8") as f:
            existing = {int(k): v for k, v in json.load(f).items()}
        print(f"  断点续跑：已有 {len(existing)} 段摘要，跳过")

    todo_rows = []
    for _, row in segs.iterrows():
        sid = int(row["segment_id"])
        if sid in existing:
            continue
        event_keys = json.loads(row["event_keys"])
        summaries = [key2sum.get(k, "") for k in event_keys]
        todo_rows.append((sid, row, summaries))

    if args.limit > 0:
        todo_rows = todo_rows[: args.limit]

    print(f"  待生成摘要: {len(todo_rows)} 段，并发线程: {args.workers}")

    client = _client()
    results: dict[int, dict] = dict(existing)

    tasks = [
        (sid, row, summaries, client, args.model)
        for sid, row, summaries in todo_rows
    ]

    done = 0
    save_every = 50

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {executor.submit(summarize_segment, t): t[0] for t in tasks}
        for future in as_completed(future_map):
            sid_key = future_map[future]
            try:
                sid, result = future.result()
                results[sid] = result
                done += 1
                print(f"  [{done}/{len(tasks)}] 段{sid} ({result['participant']}) 完成", flush=True)
            except Exception as e:
                print(f"  [ERROR] 段{sid_key}: {e}", flush=True)

            if done % save_every == 0:
                _save(args.out, results)
                print(f"  → 已保存 {len(results)} 段摘要至 {args.out}")

    _save(args.out, results)
    print(f"\n[OK] 完成！共 {len(results)} 段摘要 -> {args.out}")


def _save(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
