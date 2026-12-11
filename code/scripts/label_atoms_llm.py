"""LLM labels and descriptions for top atoms (DashScope text model)."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from src.experiments import load_experiments  # noqa: E402
from src.load_dict import load_dictionary  # noqa: E402
from src.load_events import load_all_events  # noqa: E402


def _client() -> OpenAI:
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("请设置 DASHSCOPE_API_KEY")
    base = os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL).strip()
    return OpenAI(api_key=key, base_url=base)


def _sample_summaries(event_keys: list[str], key_to_summary: dict, n: int) -> list[str]:
    if len(event_keys) <= n:
        return [key_to_summary.get(k, "") for k in event_keys]
    idxs = sorted(random.sample(range(len(event_keys)), n))
    return [key_to_summary.get(event_keys[i], "") for i in idxs]


def main():
    exp = load_experiments()
    llm_cfg = exp.get("llm_label", {})
    model = llm_cfg.get("model", "qwen-plus")
    top_seg = llm_cfg.get("top_segments_per_atom", 8)
    ev_sample = llm_cfg.get("events_per_segment_sample", 6)
    max_atoms = llm_cfg.get("max_atoms_to_label", 30)

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-atoms", type=int, default=max_atoms)
    parser.add_argument("--dict-dir", type=Path, default=DICT_OUTPUT_DIR)
    parser.add_argument(
        "--source", choices=["shared", "report"], default="shared",
        help="shared=只标通行原子；report=标全部活跃原子（单原子标注建议用 report）",
    )
    parser.add_argument(
        "--atom-ids", type=str, default="",
        help="逗号分隔的原子 id，仅标注这些（优先级最高，用于精准标注签名原子）",
    )
    args = parser.parse_args()

    shared_path = args.dict_dir / "patterns_shared_atoms.csv"
    if args.atom_ids.strip():
        atoms = [int(x) for x in args.atom_ids.split(",") if x.strip() != ""]
    elif args.source == "shared" and shared_path.exists():
        atoms = pd.read_csv(shared_path).head(args.max_atoms)["atom_id"].tolist()
    else:
        report_path = args.dict_dir / "atom_report.csv"
        if not report_path.exists():
            report_path = args.dict_dir / "atom_report_top5.csv"
        report = pd.read_csv(report_path)
        atoms = report.head(args.max_atoms)["atom_id"].tolist()

    _, R = load_dictionary(args.dict_dir)
    segments = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv").sort_values("segment_id")
    events = load_all_events()
    key_to_summary = events.set_index("event_key")["event_summary"].to_dict()

    client = _client()
    results = []

    for k in atoms:
        k = int(k)
        seg_ids = np.argsort(-R[k, :])[:top_seg].tolist()
        evidence = []
        for sid in seg_ids:
            row = segments.iloc[sid]
            keys = json.loads(row["event_keys"])
            samples = _sample_summaries(keys, key_to_summary, ev_sample)
            evidence.append(
                {
                    "segment_id": int(sid),
                    "participant": row["participant"],
                    "snippets": [s[:200] for s in samples if s],
                }
            )

        prompt = (
            "你是桌面行为模式分析助手。下面是一个「字典原子」在多个用户行为段中的事件摘要抽样。\n"
            "请输出 JSON，字段：label_zh（≤15字）, description（一句话模式）, apps_guess（推测常用应用，列表）。\n"
            f"证据：{json.dumps(evidence, ensure_ascii=False)[:6000]}"
        )
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                )
                text = resp.choices[0].message.content or ""
                break
            except Exception as e:
                if attempt == 2:
                    text = f"{{\"error\": \"{e}\"}}"
                time.sleep(2 ** attempt)

        results.append(
            {
                "atom_id": k,
                "raw_llm": text,
                "evidence_segment_ids": seg_ids,
            }
        )
        print(f"labeled atom {k}", flush=True)
        time.sleep(0.5)

    out = args.dict_dir / "atom_labels.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"已写 {out}")


if __name__ == "__main__":
    import numpy as np  # noqa: E402

    main()
