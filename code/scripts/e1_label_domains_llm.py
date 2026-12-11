#!/usr/bin/env python3
"""Exploratory: LLM multi-label domain annotation of segment summaries."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from eval_composition import DOM_LIST, label_matrix  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

MODEL = "qwen-plus"


def _client():
    from openai import OpenAI
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("需要 DASHSCOPE_API_KEY")
    return OpenAI(api_key=key, base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL))


def label_one(args):
    sid, text, client = args
    prompt = (
        "你是行为分析标注员。以下是一个用户桌面行为时间段的摘要。\n"
        f"候选领域（只能从中选）：{'、'.join(DOM_LIST)}\n"
        "请判断该时间段实际涉及哪些领域（可多选；只选有实质活动的领域，"
        "无明显专业领域则输出空数组）。\n"
        '只输出 JSON 数组，例如 ["编程开发","金融财务"]。\n\n'
        f"摘要：{str(text)[:800]}"
    )
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=100)
            t = (r.choices[0].message.content or "").strip()
            m = re.search(r"\[.*?\]", t, re.DOTALL)
            arr = json.loads(m.group()) if m else []
            return sid, [d for d in arr if d in DOM_LIST]
        except Exception:
            continue
    return sid, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)

    summ_path = OUTPUT_ROOT / "segment_summaries_segments_L64.json"
    with open(summ_path, encoding="utf-8") as f:
        summaries = json.load(f)
    texts = {}
    for sid in range(N):
        info = summaries.get(str(sid), {})
        t = info.get("summary", "") or segs.iloc[sid].get("text_preview", "")
        texts[sid] = t
    print(f"[*] {N} 段，摘要覆盖 {sum(1 for s in texts.values() if s)} 段", flush=True)

    client = _client()
    tasks = [(sid, texts[sid], client) for sid in range(N)]
    results = {}
    fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(label_one, t): t[0] for t in tasks}
        done = 0
        for fu in as_completed(futs):
            sid, doms = fu.result()
            if doms is None:
                fail += 1
                doms = []
            results[sid] = doms
            done += 1
            if done % 100 == 0:
                print(f"    {done}/{N} 已标注", flush=True)
    print(f"[*] 标注完成，失败 {fail} 段", flush=True)

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([
        {"segment_id": sid, "domains_llm": "|".join(results[sid])}
        for sid in range(N)
    ])
    df.to_csv(out / "seg_domains_llm.csv", index=False, encoding="utf-8-sig")

    events = load_all_events()
    key2sum = events.set_index("event_key")["event_summary"].to_dict()
    Y_kw = label_matrix(segs, key2sum)
    Y_llm = np.zeros_like(Y_kw)
    for sid in range(N):
        for d in results[sid]:
            Y_llm[sid, DOM_LIST.index(d)] = 1

    inter = (Y_kw & Y_llm).sum(1).astype(float)
    union = np.maximum((Y_kw | Y_llm).sum(1), 1).astype(float)
    jac = float((inter / union).mean())

    print("\n" + "=" * 60)
    print("E1 结果：LLM 领域标注 vs 关键词标签")
    print("=" * 60)
    print(f"  段级 Jaccard 一致度: {jac:.3f}")
    print(f"  {'领域':<10}{'关键词':>8}{'LLM':>8}")
    for j, d in enumerate(DOM_LIST):
        print(f"  {d:<10}{int(Y_kw[:, j].sum()):>8}{int(Y_llm[:, j].sum()):>8}")

    nd = Counter(int(Y_llm[i].sum()) for i in range(N))
    print("\n  LLM 标签下每段领域数分布:", dict(sorted(nd.items())))
    multi_ratio = sum(v for k, v in nd.items() if k >= 2) / N
    print(f"  多领域段占比: {multi_ratio:.0%}")

    parts = segs["participant"].to_numpy()
    pair_cnt = Counter()
    pair_p = {}
    for i in range(N):
        act = np.where(Y_llm[i] == 1)[0]
        for a, b in combinations(act.tolist(), 2):
            pair_cnt[(a, b)] += 1
            pair_p.setdefault((a, b), set()).add(parts[i])
    usable = [(p, c) for p, c in pair_cnt.items()
              if c >= 15 and len(pair_p[p]) >= 4]
    print(f"\n  可 held-out 组合(>=15段 & >=4人): {len(usable)} 个")
    for (a, b), c in sorted(usable, key=lambda x: -x[1])[:10]:
        print(f"    {DOM_LIST[a]}+{DOM_LIST[b]:<10} {c:>4}段 / {len(pair_p[(a, b)])}人")

    meta = {"jaccard_vs_keyword": jac, "multi_domain_ratio": multi_ratio,
            "n_usable_combos": len(usable), "fail": fail}
    (out / "e1_label_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out / 'seg_domains_llm.csv'}")


if __name__ == "__main__":
    main()
