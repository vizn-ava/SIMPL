#!/usr/bin/env python3
"""LLM naming of the atoms that appear in the pattern-rule library."""
from __future__ import annotations

import io
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402

RULES = OUTPUT_ROOT / "proagent" / "pm_rules_b2.json"
MODEL = "qwen-plus"


def _client():
    from openai import OpenAI
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("需要 DASHSCOPE_API_KEY")
    return OpenAI(api_key=key, base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL))


def name_one(args):
    aid, apps, examples, client = args
    prompt = (
        "以下是一个用户桌面行为聚类的高频应用与代表事件摘要。"
        "请给该行为聚类起一个 6-14 字的中文名称，概括其行为语义（如“浏览外文文献页面”“编辑PPT排版”）。\n"
        "只输出名称本身，不要引号或解释。\n\n"
        f"高频应用：{apps}\n代表事件：\n" + "\n".join(f"- {e}" for e in examples)
    )
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=30)
            t = (r.choices[0].message.content or "").strip().strip("\"'“”「」")
            t = re.sub(r"\s+", "", t)[:16]
            if t:
                return aid, t
        except Exception:
            continue
    return aid, None


def main():
    data = json.load(open(RULES, encoding="utf-8"))
    todo = {}
    for r in data["rules"]:
        for a in r["atoms"]:
            k = str(a)
            if k not in todo:
                todo[k] = (r["atom_apps"].get(k, ""), r["atom_examples"].get(k, []))
    print(f"待命名原子 {len(todo)} 个")

    client = _client()
    names: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(name_one, (k, apps, exs, client)) for k, (apps, exs) in todo.items()]
        for fut in as_completed(futs):
            aid, name = fut.result()
            names[aid] = name or f"行为簇#{aid}"

    data["atom_names"] = names
    for r in data["rules"]:
        r["atom_names"] = [names.get(str(a), f"行为簇#{a}") for a in r["atoms"]]
    json.dump(data, open(RULES, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"命名完成，写回 {RULES}")
    for r in data["rules"][:10]:
        print(f"  {r['rule_id']:<12} {' ∧ '.join(r['atom_names'])}  lift={r['lift']}x")


if __name__ == "__main__":
    main()
