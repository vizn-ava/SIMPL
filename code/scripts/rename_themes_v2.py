#!/usr/bin/env python3
"""Renames the 16 raw-stream themes in one call, producing Chinese and English names."""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_names_llm import (  # noqa: E402
    HIER, CKPT16, encode, get_field, load_28k_filtered, load_summaries,
    member_evidence, load_env_key,
)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

OUT = OUTPUT_ROOT / "proagent" / "ga_sae_28k" / "theme_names_v2.json"


def main():
    hier = json.load(open(HIER, encoding="utf-8"))

    e28f = load_28k_filtered()
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    texts = e28f["embed_text"].tolist()
    sids = e28f["sid"].tolist()
    summ_map = load_summaries()
    m16 = GASAE(1024, 16, topk=3)
    m16.load_state_dict(torch.load(CKPT16, map_location="cpu", weights_only=True))
    W16 = encode(m16, X28)

    blocks = []
    for t in hier["themes"]:
        kids = sorted(t["children"], key=lambda j: -hier["fine"][j]["usage"])[:8]
        kid_names = [hier["fine"][j]["name"] for j in kids]
        apps = Counter()
        core, _ = member_evidence(W16[:, t["id"]], texts, sids, summ_map,
                                  n_core=4, n_held=0)
        for app, _w, _s, _m, _x in [(c[0], c[1], c[2], c[3], c[4]) for c in core]:
            apps[app] += 1
        summs = [c[3][:120] for c in core if c[3]][:3]
        blocks.append(
            f"### 主题 {t['id']}\n"
            f"子原型名: {'; '.join(kid_names)}\n"
            f"高权成员应用: {', '.join(a for a, _ in apps.most_common(4))}\n"
            f"成员截图摘要样例: {' | '.join(summs) if summs else '(无)'}"
        )

    prompt = (
        "下面是无监督挖掘出的 16 个桌面行为主题簇,每簇给出其子原型名、高权成员"
        "应用与截图摘要样例。请为每个主题起一个不超过12字的中文名和不超过4个"
        "英文单词的英文名。要求:\n"
        "1) 优先体现领域/任务(如“材料热力学作业”“私募融资分析”),"
        "避免“多任务处理”“信息查阅”这类无区分度的泛称(仅当簇内确无共同领域时才用,"
        "且全表至多出现一次);\n"
        "2) 16 个名字必须两两可区分,不得重复或近义;\n"
        "3) 名字要与子原型名和摘要证据一致,不得引入证据外的领域。\n"
        "只输出一个 JSON 对象:{\"0\":{\"zh\":\"...\",\"en\":\"...\"}, ...},不要其他文字。\n\n"
        + "\n\n".join(blocks)
    )

    from openai import OpenAI
    client = OpenAI(api_key=load_env_key(),
                    base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=180))
    r = client.chat.completions.create(
        model="qwen3-max-2025-09-23",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1500, temperature=0.0,
    )
    text = (r.choices[0].message.content or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    got = json.loads(m.group(0))

    json.dump(got, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("==== 主题名 v2 ====")
    for t in hier["themes"]:
        d = got[str(t["id"])]
        print(f"  T{t['id']}: {t['name']} -> {d['zh']}  /  {d['en']}")
        t["name"] = d["zh"]
    json.dump(hier, open(HIER, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"hierarchy.json 已更新;THEME_EN 源数据 -> {OUT}")


if __name__ == "__main__":
    main()
