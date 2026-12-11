#!/usr/bin/env python3
"""Renames the raw-stream hierarchy (v2) using member contexts plus screenshot-level event summaries as naming evidence."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_names_llm import (  # noqa: E402
    HIER, CKPT256, CKPT16, encode, load_28k_filtered, load_summaries,
    member_evidence, load_env_key,
)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

OUT = OUTPUT_ROOT / "proagent" / "ga_sae_28k"
CKPT_NAMES = OUT / "names_v2_ckpt.json"
BACKUP = OUT / "names_zh_v1_backup.json"

NAMER = "qwen3-8b"
WORKERS = 4


def fmt_members(members):
    lines = []
    for i, (app, win, seq, summ, w) in enumerate(members, 1):
        lines.append(f"{i}. 应用={app} | 窗口={win}")
        lines.append(f"   切换序列: {seq}")
        lines.append(f"   截图摘要: {summ if summ else '(无摘要,仅有应用/窗口信息)'}")
    return "\n".join(lines)


def fine_prompt(members):
    return (
        "下面是同一行为原型中编码权重最高的成员事件。每条含:应用、窗口标题、"
        "近5分钟应用切换序列、基于屏幕截图的行为摘要(人名/公司等已作占位符)。\n"
        "请用一句不超过25字的中文概括这些成员的共同行为模式。要求:\n"
        "1) 动词必须有截图摘要依据:摘要显示浏览/查阅就写浏览/查阅,"
        "不要拔高成编辑/分析/交互;摘要普遍缺失时只描述应用与切换形态;\n"
        "2) 概括多数成员的共同点,不要只放大某一条的细节;\n"
        "3) 聚焦任务类型与应用场景,不出现具体人名/公司名/文件名;\n"
        "4) 只输出这一句描述,不要编号或解释。\n\n" + fmt_members(members)
    )


def theme_prompt(kid_names, members):
    return (
        "下面是同一主题簇下的细粒度行为原型名称,以及该主题权重最高的成员事件"
        "(含截图摘要)。请用一个不超过12字的中文短语概括这一主题"
        "(如“AI辅助编程”“材料计算作业”),只输出短语本身,不要解释。\n\n"
        "原型名称:\n" + "\n".join(f"- {n}" for n in kid_names) +
        "\n\n典型成员:\n" + fmt_members(members)
    )


def llm_call(client, model, prompt, fallback, max_tokens=60):
    for attempt in range(8):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.0,
                extra_body={"enable_thinking": False},
            )
            text = (r.choices[0].message.content or "").strip().split("\n")[0]
            return text[:40] or fallback
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                time.sleep(4 * (attempt + 1))
                continue
            if attempt >= 2:
                print(f"  fail {fallback}: {e}", flush=True)
                return fallback
            time.sleep(2)
    return fallback


def main():
    hier = json.load(open(HIER, encoding="utf-8"))

    if not BACKUP.exists():
        json.dump({**{f"f{f['id']}": f["name"] for f in hier["fine"]},
                   **{f"t{t['id']}": t["name"] for t in hier["themes"]}},
                  open(BACKUP, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"旧名已备份 -> {BACKUP.name}")

    print("加载 28k 事件 + 摘要 + 编码 ...", flush=True)
    e28f = load_28k_filtered()
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    texts = e28f["embed_text"].tolist()
    sids = e28f["sid"].tolist()
    summ_map = load_summaries()

    m256 = GASAE(1024, 256, topk=6)
    m256.load_state_dict(torch.load(CKPT256, map_location="cpu", weights_only=True))
    m16 = GASAE(1024, 16, topk=3)
    m16.load_state_dict(torch.load(CKPT16, map_location="cpu", weights_only=True))
    W256 = encode(m256, X28)
    W16 = encode(m16, X28)

    names = json.load(open(CKPT_NAMES, encoding="utf-8")) if CKPT_NAMES.exists() else {}

    from openai import OpenAI
    client = OpenAI(api_key=load_env_key(),
                    base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=90))

    todo = [f for f in hier["fine"] if f"f{f['id']}" not in names]
    print(f"细原型待命名 {len(todo)}/256(namer={NAMER})", flush=True)
    done = 0

    def work(f):
        nonlocal done
        core, _ = member_evidence(W256[:, f["id"]], texts, sids, summ_map)
        names[f"f{f['id']}"] = llm_call(client, NAMER, fine_prompt(core),
                                        f"原型{f['id']}")
        done += 1
        if done % 20 == 0:
            json.dump(names, open(CKPT_NAMES, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            print(f"  {done}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(work, todo))
    json.dump(names, open(CKPT_NAMES, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    for t in hier["themes"]:
        key = f"t{t['id']}"
        if key in names:
            continue
        kids = sorted(t["children"],
                      key=lambda j: -hier["fine"][j]["usage"])[:10]
        kid_names = [names.get(f"f{j}", hier["fine"][j]["name"]) for j in kids]
        core, _ = member_evidence(W16[:, t["id"]], texts, sids, summ_map,
                                  n_core=4, n_held=0)
        names[key] = llm_call(client, NAMER, theme_prompt(kid_names, core),
                              f"主题{t['id']}")
        json.dump(names, open(CKPT_NAMES, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  主题#{t['id']}: {names[key]}", flush=True)

    old = json.load(open(BACKUP, encoding="utf-8"))
    n_changed = 0
    for f in hier["fine"]:
        new = names.get(f"f{f['id']}", f["name"])
        if new != f["name"]:
            n_changed += 1
        f["name"] = new
    print("\n==== 主题 旧名 -> 新名 ====")
    for t in hier["themes"]:
        new = names.get(f"t{t['id']}", t["name"])
        mark = " *" if new != old.get(f"t{t['id']}") else ""
        print(f"  T{t['id']}: {old.get(f't{t["id"]}')} -> {new}{mark}")
        t["name"] = new
    json.dump(hier, open(HIER, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n细原型改名 {n_changed}/256;hierarchy.json 已更新")

    listing = "\n".join(f"{t['id']}: {t['name']}" for t in hier["themes"])
    en = llm_call(
        client, "qwen3-max-2025-09-23",
        "Translate each numbered Chinese theme name into concise English "
        "(<=4 words each, Title Case not required, keep app names as-is). "
        "Return ONLY a JSON object mapping id to English.\n\n" + listing,
        "{}", max_tokens=500)
    print("\n==== THEME_EN 建议(人工核对后更新脚本常量)====")
    print(en)


if __name__ == "__main__":
    main()
