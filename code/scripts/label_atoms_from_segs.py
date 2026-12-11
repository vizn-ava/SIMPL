"""Stage 2 of the early pipeline: LLM labels for dictionary atoms from segment summaries.

Usage:
    python scripts/label_atoms_from_segs.py
    python scripts/label_atoms_from_segs.py --summaries outputs/segment_summaries_segments_L8.json --dict-dir outputs/L8_K32"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from src.load_dict import load_dictionary  # noqa: E402

DEFAULT_MODEL = "qwen-plus"
MAX_RETRIES = 3
RETRY_BASE_SLEEP = 1.5
TOP_SEGS_PER_ATOM = 20


def _client() -> OpenAI:
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("请设置 DASHSCOPE_API_KEY")
    return OpenAI(api_key=key, base_url=DASHSCOPE_BASE_URL)


def _build_atom_prompt(atom_id: int, evidence: list[dict]) -> str:
    lines = []
    for i, e in enumerate(evidence, 1):
        lines.append(
            f"  [{i}] 激活强度={e['strength']:.3f} | {e['participant']} | "
            f"{e['start']} → {e['end']}\n      {e['summary']}"
        )
    evidence_text = "\n".join(lines)
    return (
        f"你是桌面行为模式分析专家。\n"
        f"以下是字典原子 #{atom_id} 激活最强的 {len(evidence)} 个时间段描述"
        f"（激活值越大说明该段越典型地体现该原子的行为模式）：\n\n"
        f"{evidence_text}\n\n"
        "请分析这些时间段的共同行为模式，输出 JSON（只输出 JSON，不要其他内容）：\n"
        "{\n"
        '  "label_zh": "≤10字的行为标签",\n'
        '  "description": "一句话描述该原子代表的典型行为模式",\n'
        '  "keywords": ["关键词1", "关键词2", "关键词3"],\n'
        '  "apps_guess": ["推测常用应用1", "推测常用应用2"]\n'
        "}"
    )


def _call_llm(client: OpenAI, model: str, prompt: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=300,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                return f'{{"error": "{e}"}}'
            time.sleep(RETRY_BASE_SLEEP * (2 ** attempt))
    return '{"error": "max retries"}'


def _parse_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return {"label_zh": "解析失败", "description": text[:100], "keywords": [], "apps_guess": []}


def label_atom(args_tuple: tuple) -> tuple[int, dict]:
    atom_id, evidence, client, model = args_tuple
    prompt = _build_atom_prompt(atom_id, evidence)
    raw = _call_llm(client, model, prompt)
    parsed = _parse_json(raw)
    return atom_id, {
        "atom_id": atom_id,
        "raw_llm": raw,
        "label_zh": parsed.get("label_zh", ""),
        "description": parsed.get("description", ""),
        "keywords": parsed.get("keywords", []),
        "apps_guess": parsed.get("apps_guess", []),
        "evidence_segment_ids": [e["segment_id"] for e in evidence],
    }


def main():
    parser = argparse.ArgumentParser(description="基于段摘要并发标注字典原子（Stage 2）")
    parser.add_argument(
        "--summaries", type=Path,
        default=OUTPUT_ROOT / "segment_summaries_segments_L64.json",
        help="Stage 1 生成的段摘要 JSON",
    )
    parser.add_argument("--dict-dir", type=Path, default=DICT_OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=None, help="输出路径（默认 dict-dir/atom_labels_v2.json）")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=16, help="并发线程数（原子数通常 32-512）")
    parser.add_argument("--top-segs", type=int, default=TOP_SEGS_PER_ATOM, help="每原子取最强 N 段作证据")
    args = parser.parse_args()

    if args.out is None:
        args.out = args.dict_dir / "atom_labels_v2.json"

    if not args.summaries.exists():
        raise FileNotFoundError(
            f"找不到段摘要文件: {args.summaries}\n"
            "请先运行 Stage 1:\n"
            "  python scripts/label_segments_llm.py"
        )
    print(f"加载段摘要: {args.summaries}")
    with open(args.summaries, encoding="utf-8") as f:
        summaries: dict[str, dict] = json.load(f)
    print(f"  共 {len(summaries)} 段摘要")

    print(f"加载字典 R: {args.dict_dir}")
    _, R = load_dictionary(args.dict_dir)   # R: [K, N]
    K, N = R.shape
    print(f"  K={K} 个原子，N={N} 段")

    seg_ids_ordered = sorted(summaries.keys(), key=lambda x: int(x))
    sid_to_idx = {int(sid): i for i, sid in enumerate(seg_ids_ordered)}

    tasks = []
    for k in range(K):
        top_n = min(args.top_segs, N)
        top_col_idxs = np.argsort(-R[k, :])[:top_n].tolist()

        evidence = []
        for col_idx in top_col_idxs:
            sid_str = str(col_idx)
            if sid_str not in summaries:
                continue
            info = summaries[sid_str]
            evidence.append({
                "segment_id": col_idx,
                "strength": float(R[k, col_idx]),
                "participant": info.get("participant", ""),
                "start": info.get("start", ""),
                "end": info.get("end", ""),
                "summary": info.get("summary", ""),
            })

        tasks.append((k, evidence, None, args.model))

    print(f"  待标注原子: {K} 个，并发线程: {args.workers}")

    client = _client()
    tasks = [(k, ev, client, model) for k, ev, _, model in tasks]

    results: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {executor.submit(label_atom, t): t[0] for t in tasks}
        for future in as_completed(future_map):
            atom_id = future_map[future]
            try:
                aid, result = future.result()
                results[aid] = result
                print(
                    f"  原子 {aid:>3}: [{result['label_zh']}]  {result['description'][:60]}",
                    flush=True,
                )
            except Exception as e:
                print(f"  [ERROR] 原子 {atom_id}: {e}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ordered = [results[k] for k in sorted(results.keys())]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] atom_labels_v2.json -> {args.out}")

    rows = []
    for r in ordered:
        rows.append({
            "atom_id": r["atom_id"],
            "label": r["label_zh"],
            "description": r["description"],
            "keywords": "|".join(r.get("keywords", [])),
            "apps_guess": "|".join(r.get("apps_guess", [])),
        })
    csv_path = args.out.with_suffix(".csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[OK] atom_labels_v2.csv  -> {csv_path}")

    print("\n=== 原子标签汇总 ===")
    for r in ordered:
        print(f"  原子{r['atom_id']:>3}: {r['label_zh']:<15} | {r['description'][:50]}")


if __name__ == "__main__":
    main()
