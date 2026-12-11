#!/usr/bin/env python3
"""LLM audit of the 64 benchmark card names, using the same protocol as the raw-stream audit."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
DIR = OUTPUT_ROOT / "proagent" / "ga_sae_official"
CKPT_FILE = DIR / "gasae_official.pt"
CARDS = DIR / "pattern_cards.json"
AUDIT_CKPT = DIR / "audit_ckpt_6k.json"
REPORT = DIR / "audit_report_6k.json"

JUDGE_MODEL = "qwen3-max-2025-09-23"
N_CORE, N_HELD = 6, 6
WORKERS = 8


def load_env_key() -> str:
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if key:
        return key
    for p in (ROOT / ".env", ROOT / ".env.example"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                m = re.match(r"\s*DASHSCOPE_API_KEY\s*=\s*(\S+)", line)
                if m:
                    return m.group(1)
    raise RuntimeError("DASHSCOPE_API_KEY not found")


@torch.no_grad()
def encode(model, X, bs=512):
    model.eval()
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([model.encode(Xt[i:i + bs], sparsify=True).numpy()
                           for i in range(0, len(Xt), bs)], 0)


def get_field(text: str, prefix: str) -> str:
    for line in text.split("\n"):
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def seq_line(text: str, max_apps=5) -> str:
    apps = []
    for line in text.split("\n"):
        m = re.search(r"app=([^|]+)\|", line)
        if m:
            a = m.group(1).strip()
            if not apps or apps[-1] != a:
                apps.append(a)
    if not apps:
        return "(近5分钟无其他活动)"
    n = len(apps)
    return "→".join(apps[-max_apps:]) + f"(近5分钟 {n} 次切换)" if n > 1 \
        else apps[0] + "(近5分钟仅此应用)"


def member_evidence(W_col, texts, n_core=N_CORE, n_held=N_HELD, top=400):
    order = np.argsort(-W_col)
    seen, core, held = set(), [], []
    for ii in order[:top]:
        if W_col[ii] < 1e-4 or len(held) >= n_held:
            break
        win = get_field(texts[ii], "Window:")[:70]
        if win in seen:
            continue
        seen.add(win)
        app = get_field(texts[ii], "App:")
        screen = get_field(texts[ii], "Screen:")[:240]
        item = (app, win, seq_line(texts[ii]), screen, float(W_col[ii]))
        (core if len(core) < n_core else held).append(item)
    return core, held


PROMPT = """你是行为模式图谱的命名审核员。一个"行为原型"是桌面事件的一个邻域,名字应描述其**核心成员**的共同行为模式。下面给出该原型的:
- 【核心成员】编码权重最高的事件(命名的依据)。每条含:应用、窗口标题、近5分钟应用切换序列,以及屏幕级行为摘要。
- 【邻域成员】权重次高的 held-out 事件,名字应大体适用,允许个别不贴合。

请判断:名字与【核心成员】的切换序列和屏幕摘要是否一致——"频繁切换"类描述应对照切换序列;涉及的动作(编辑/搜索/对话等)应能在摘要中找到依据。

只输出一个 JSON 对象,不要其他文字:
{"verdict":"PASS|WARN|FAIL","reason":"一句话中文理由","zh_fix":""}
- PASS:名字准确描述核心成员且大体覆盖邻域;WARN:核心大体对但有偏差(过宽/过窄/次要成分错误,或邻域明显不适用);FAIL:名字与核心成员的摘要明显矛盾或捏造了摘要中不存在的动作。
- 仅在 WARN/FAIL 时给 zh_fix(≤25字),否则留空字符串。

【名字】{zh}
【核心成员(命名依据)】
{core}
【邻域成员(held-out)】
{held}
"""


def fmt_members(members):
    lines = []
    for i, (app, win, seq, screen, w) in enumerate(members, 1):
        lines.append(f"{i}. [权重{w:.2f}] 应用={app} | 窗口={win}")
        lines.append(f"   切换序列: {seq}")
        lines.append(f"   屏幕摘要: {screen if screen else '(无屏幕摘要)'}")
    return "\n".join(lines) if lines else "(无)"


def judge_one(client, key, prompt):
    for attempt in range(8):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200, temperature=0.0,
            )
            text = (r.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", text, re.S)
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "")).upper()
            if v not in ("PASS", "WARN", "FAIL"):
                raise ValueError(f"bad verdict {v!r}")
            return {"verdict": v, "reason": str(d.get("reason", ""))[:120],
                    "zh_fix": str(d.get("zh_fix", ""))[:40]}
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                time.sleep(4 * (attempt + 1))
                continue
            if attempt >= 2:
                print(f"  {key} give up: {e}", flush=True)
                return {"verdict": "ERROR", "reason": str(e)[:100], "zh_fix": ""}
            time.sleep(2)
    return {"verdict": "ERROR", "reason": "retries exhausted", "zh_fix": ""}


def main():
    cards = json.load(open(CARDS, encoding="utf-8"))["cards"]

    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train_sids = []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        train_sids.extend(x["sid"] for x in ss[:int(len(ss) * 0.7)]
                          if x["sid"] in emb.index)
    X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in train_sids])
    texts = [str(emb.loc[s, "embed_text"]) for s in train_sids]

    m = GASAE(1024, 64, topk=6)
    m.load_state_dict(torch.load(CKPT_FILE, map_location="cpu", weights_only=True))
    W = encode(m, X)
    print(f"train={len(texts)}  W={W.shape}", flush=True)

    ckpt = json.load(open(AUDIT_CKPT, encoding="utf-8")) if AUDIT_CKPT.exists() else {}

    tasks = []
    for c in cards:
        j = c["proto_id"]
        core, held = member_evidence(W[:, j], texts)
        if not core:
            continue
        tasks.append({
            "key": f"c{j}", "zh": c["name"], "usage": float(c["support"]),
            "prompt": PROMPT.replace("{zh}", c["name"])
                            .replace("{core}", fmt_members(core))
                            .replace("{held}", fmt_members(held)),
        })

    todo = [t for t in tasks if t["key"] not in ckpt]
    print(f"待审核 {len(todo)}/{len(tasks)}(judge={JUDGE_MODEL})", flush=True)

    if todo:
        from openai import OpenAI
        client = OpenAI(api_key=load_env_key(),
                        base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                        http_client=httpx.Client(trust_env=False, timeout=120))

        def work(t):
            ckpt[t["key"]] = judge_one(client, t["key"], t["prompt"])

        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(work, todo))
        json.dump(ckpt, open(AUDIT_CKPT, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)

    items = [{**{k: t[k] for k in ("key", "zh", "usage")}, **ckpt[t["key"]]}
             for t in tasks]
    cnt = {v: sum(1 for x in items if x["verdict"] == v)
           for v in ("PASS", "WARN", "FAIL", "ERROR")}
    json.dump({"meta": {"judge": JUDGE_MODEL, "counts": cnt,
                        "protocol": "same as 28k v3; evidence = official "
                                    "serialization incl. Screen summaries "
                                    "(namer DID see this class of evidence)",
                        "ts": time.strftime("%Y-%m-%d %H:%M")},
               "items": items},
              open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n==== 64 卡审核汇总(对照 28k: PASS 19 / WARN 124 / FAIL 129)====")
    print(f"PASS={cnt['PASS']}  WARN={cnt['WARN']}  FAIL={cnt['FAIL']}  "
          f"ERROR={cnt['ERROR']}")
    for x in items:
        if x["verdict"] in ("FAIL", "ERROR"):
            print(f"  [{x['verdict']}] {x['key']} {x['zh']}  ->  "
                  f"{x['zh_fix'] or x['reason'][:50]}")
    print(f"\n报告: {REPORT}")


if __name__ == "__main__":
    main()
