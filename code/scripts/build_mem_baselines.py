#!/usr/bin/env python3
"""Offline construction of the memory baselines (one-off LLM calls, cached), using the temporal 70/30 training fold only."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
OUT = PA / "mem_baselines"
OUT.mkdir(parents=True, exist_ok=True)
MAX_MODEL = "qwen3-max-2025-09-23"
SMALL_MODEL = "qwen3-8b"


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


def _client():
    import httpx
    from openai import OpenAI
    return OpenAI(api_key=load_env_key(),
                  base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                  http_client=httpx.Client(trust_env=False, timeout=120))


def chat(client, model, prompt, max_tokens=1000, retries=6):
    for att in range(retries):
        try:
            kw = {}
            if model == SMALL_MODEL:
                kw["extra_body"] = {"enable_thinking": False}
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.0, **kw)
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                time.sleep(4 * (att + 1))
                continue
            raise
    raise RuntimeError("LLM 连续限流")


def parse_json_block(text):
    m = re.search(r"\{.*\}|\[.*\]", text, re.S)
    return json.loads(m.group(0)) if m else None


def event_line(s, max_len=110) -> str:
    cur = s.get("current") or {}
    app = str(cur.get("app_name") or "?")[:24]
    win = str(cur.get("window_title") or "")[:36]
    summ = str(cur.get("event_summary") or "").replace("\n", " ")[:60]
    out = f"[{app}] {win} | {summ}"
    return out[:max_len]


def train_fold():
    pool = load_pool()
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        tr += ss[:int(len(ss) * 0.7)]
    return tr


def build_memorybank(client, tr):
    path = OUT / "memorybank.json"
    if path.exists():
        print("[memorybank] exists, skip", flush=True)
        return
    portraits = {}
    by = defaultdict(list)
    for s in tr:
        by[s["user"]].append(s)
    for u, ss in by.items():
        pos = [s for s in ss if s["label"] == 1]
        apps = Counter(str((s.get("current") or {}).get("app_name") or "?")
                       for s in ss).most_common(8)
        intents = Counter(s["intent"] for s in pos if s.get("intent")).most_common(6)
        qs = [str(s["queries"][0])[:60] for s in pos[-40:] if s.get("queries")][:12]
        prompt = (
            "根据以下桌面活动统计,为该用户写一段不超过 80 字的中文画像,"
            "概括其工作内容与何时倾向求助 AI。只输出画像文本。\n"
            f"常用应用: {apps}\n求助意图分布: {intents}\n"
            f"近期求助问题示例: {qs}\n"
            f"总事件 {len(ss)},其中求助 {len(pos)}")
        portraits[u] = chat(client, MAX_MODEL, prompt, max_tokens=200)
        print(f"[memorybank] {u}: {portraits[u][:50]}...", flush=True)
    json.dump({"portraits": portraits},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def build_genagents(client, tr):
    path = OUT / "genagents.json"
    if path.exists():
        print("[genagents] exists, skip", flush=True)
        return
    imps = {}
    batch = 20
    for i in range(0, len(tr), batch):
        chunk = tr[i:i + batch]
        lst = "\n".join(f"{k+1}. {event_line(s)}" for k, s in enumerate(chunk))
        prompt = (
            "以下是用户桌面活动记忆。按 Generative Agents 的口径,"
            "为每条记忆的'重要性'打 1-9 分(日常琐碎=1,对理解用户工作/需求"
            "很关键=9)。只输出 JSON 数组,如 [3,5,...],长度与条数一致。\n" + lst)
        try:
            arr = parse_json_block(chat(client, SMALL_MODEL, prompt, max_tokens=200))
            assert isinstance(arr, list) and len(arr) == len(chunk)
        except Exception:
            arr = [5] * len(chunk)
        for s, v in zip(chunk, arr):
            try:
                imps[s["sid"]] = max(1, min(9, int(v)))
            except Exception:
                imps[s["sid"]] = 5
        if (i // batch) % 20 == 0:
            print(f"[genagents] importance {i+len(chunk)}/{len(tr)}", flush=True)

    refl = {}
    by = defaultdict(list)
    for s in tr:
        by[s["user"]].append(s)
    for u, ss in by.items():
        top = sorted(ss, key=lambda s: -imps.get(s["sid"], 5))[:60]
        lines = [f"- {event_line(s)} => "
                 f"{'求助AI:' + str(s['queries'][0])[:40] if (s['label']==1 and s.get('queries')) else '未求助'}"
                 for s in top]
        prompt = (
            "以下是一位用户最重要的桌面活动记忆。按 Generative Agents 的反思机制,"
            "归纳 3 条最有信息量的高层洞见(每条 <=40 字,聚焦'什么情境下会求助 AI、"
            "求助什么')。只输出 JSON 数组 [\"...\",\"...\",\"...\"]。\n" + "\n".join(lines))
        try:
            arr = parse_json_block(chat(client, MAX_MODEL, prompt, max_tokens=300))
            refl[u] = [str(x)[:60] for x in arr][:3]
        except Exception:
            refl[u] = []
        print(f"[genagents] reflection {u}: {refl[u][:1]}", flush=True)
    json.dump({"importance": imps, "reflections": refl},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def build_expel(client, tr, n_batches=24, per_batch=12):
    path = OUT / "expel.json"
    if path.exists():
        print("[expel] exists, skip", flush=True)
        return
    rng = np.random.default_rng(0)
    pos = [s for s in tr if s["label"] == 1]
    neg = [s for s in tr if s["label"] == 0]
    rules: list[dict] = []

    def fmt_rules():
        return "\n".join(f"R{i}: {r['text']} (votes={r['votes']})"
                         for i, r in enumerate(rules)) or "(暂无规则)"

    for b in range(n_batches):
        ps = list(rng.choice(len(pos), per_batch // 2, replace=False))
        ns = list(rng.choice(len(neg), per_batch // 2, replace=False))
        lines = []
        for s in ([pos[i] for i in ps] + [neg[i] for i in ns]):
            lab = (f"求助AI(意图={s.get('intent') or '?'};"
                   f"问题={str(s['queries'][0])[:40] if s.get('queries') else '?'})"
                   if s["label"] == 1 else "未求助")
            lines.append(f"- {event_line(s)} => {lab}")
        prompt = (
            "你在按 ExpeL 框架从桌面活动经验中提炼规则,判断'用户何时需要 AI 帮助、"
            "需要什么帮助'。现有规则库:\n" + fmt_rules() +
            "\n\n新一批经验(混合求助/未求助):\n" + "\n".join(lines) +
            "\n\n请给出至多 4 个操作,JSON 数组,每项形如 "
            '{"op":"ADD|UPVOTE|DOWNVOTE|EDIT","rule":"R3(仅UPVOTE/DOWNVOTE/EDIT需要)",'
            '"text":"规则文本(ADD/EDIT需要,<=45字,可操作、非空泛)"}。'
            "只输出 JSON。")
        try:
            ops = parse_json_block(chat(client, MAX_MODEL, prompt, max_tokens=500))
        except Exception:
            ops = None
        for op in (ops or []):
            k = str(op.get("op", "")).upper()
            if k == "ADD" and op.get("text"):
                rules.append({"text": str(op["text"])[:80], "votes": 1})
            else:
                m = re.match(r"R(\d+)", str(op.get("rule", "")))
                if not m or int(m.group(1)) >= len(rules):
                    continue
                i = int(m.group(1))
                if k == "UPVOTE":
                    rules[i]["votes"] += 1
                elif k == "DOWNVOTE":
                    rules[i]["votes"] -= 1
                    if rules[i]["votes"] <= 0:
                        rules.pop(i)
                elif k == "EDIT" and op.get("text"):
                    rules[i]["text"] = str(op["text"])[:80]
                    rules[i]["votes"] += 1
        print(f"[expel] batch {b+1}/{n_batches}, rules={len(rules)}", flush=True)
    rules = sorted(rules, key=lambda r: -r["votes"])[:14]
    json.dump({"rules": rules}, open(path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for r in rules[:6]:
        print(f"  [expel] {r['votes']}v {r['text']}", flush=True)


_TOK = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.]{2,}|[\u4e00-\u9fff]{2,6}")
_STOP = {"the", "and", "for", "with", "http", "https", "www", "com", "cn",
         "html", "None", "null", "exe", "windows", "window", "file", "new"}


def keywords(text, k=6, df=None):
    toks = [t.lower() for t in _TOK.findall(text or "")]
    toks = [t for t in toks if t not in _STOP and len(t) >= 2]
    cnt = Counter(toks)
    if df:
        scored = sorted(cnt.items(),
                        key=lambda kv: -kv[1] / (1.0 + np.log1p(df.get(kv[0], 0))))
    else:
        scored = cnt.most_common()
    return [w for w, _ in scored[:k]]


def build_hipporag(tr):
    path = OUT / "hipporag.json"
    if path.exists():
        print("[hipporag] exists, skip", flush=True)
        return
    df = Counter()
    texts = []
    for s in tr:
        cur = s.get("current") or {}
        t = f"{cur.get('app_name') or ''} {cur.get('window_title') or ''} " \
            f"{cur.get('event_summary') or ''}"
        texts.append(t)
        for w in set(_TOK.findall(t.lower())):
            df[w] += 1
    passages = []
    edges = Counter()
    ent_pass = defaultdict(list)
    for i, (s, t) in enumerate(zip(tr, texts)):
        cur = s.get("current") or {}
        ents = [f"app::{str(cur.get('app_name') or '?')[:24]}"]
        ents += [f"kw::{w}" for w in keywords(t, 5, df)]
        if s["label"] == 1 and s.get("intent"):
            ents.append(f"intent::{s['intent']}")
        for a in ents:
            ent_pass[a].append(i)
        for a in ents:
            for b_ in ents:
                if a < b_:
                    edges[(a, b_)] += 1
        passages.append({
            "sid": s["sid"], "line": event_line(s),
            "label": int(s["label"]), "intent": s.get("intent") or "",
            "query": str(s["queries"][0])[:60] if s.get("queries") else ""})
        if i % 1000 == 0:
            print(f"[hipporag] {i}/{len(tr)}", flush=True)
    json.dump({"passages": passages,
               "edges": [[a, b_, c] for (a, b_), c in edges.items() if c >= 2],
               "ent_pass": {k: v for k, v in ent_pass.items()},
               "df": dict(df)},
              open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[hipporag] passages={len(passages)} ents={len(ent_pass)} "
          f"edges(>=2)={sum(1 for c in edges.values() if c >= 2)}", flush=True)


def build_awm(client, tr, n_calls=8, per_call=45):
    path = OUT / "awm.json"
    if path.exists():
        print("[awm] exists, skip", flush=True)
        return
    rng = np.random.default_rng(0)
    pos = [s for s in tr if s["label"] == 1]
    episodes = []
    for s in pos:
        apps = [str(e.get("app_name") or "?")[:16] for e in s["history"][-5:]]
        cur = (s.get("current") or {}).get("app_name") or "?"
        seq = " -> ".join(apps + [f"[{str(cur)[:16]}]"])
        q = str(s["queries"][0])[:50] if s.get("queries") else ""
        episodes.append(f"{seq} | 意图={s.get('intent') or '?'} | 问题={q}")
    workflows = []
    for c in range(n_calls):
        idx = rng.choice(len(episodes), min(per_call, len(episodes)), replace=False)
        lst = "\n".join(episodes[i] for i in idx)
        prompt = (
            "你在按 Agent Workflow Memory 框架从'用户求助 AI'的轨迹中归纳可复用工作流。"
            "每条轨迹是应用切换序列(方括号为当前应用)+ 求助意图与问题。\n"
            "请归纳 3 个新的工作流,JSON 数组,每项 "
            '{"trigger":"应用序列模式(如 VSCode->浏览器)","need":"该情境下的典型需求'
            '(<=30字)","query_style":"典型问题形态(<=25字)"}。'
            "避免与下面已有工作流重复:\n" +
            json.dumps([w["trigger"] for w in workflows], ensure_ascii=False) +
            "\n\n轨迹:\n" + lst + "\n只输出 JSON。")
        try:
            arr = parse_json_block(chat(client, MAX_MODEL, prompt, max_tokens=500))
            for w in (arr or []):
                if w.get("trigger") and w.get("need"):
                    workflows.append({k: str(w.get(k, ""))[:60]
                                      for k in ("trigger", "need", "query_style")})
        except Exception:
            pass
        print(f"[awm] call {c+1}/{n_calls}, workflows={len(workflows)}", flush=True)
    json.dump({"workflows": workflows[:20]},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    tr = train_fold()
    print(f"train fold = {len(tr)}", flush=True)
    client = _client()
    build_hipporag(tr)
    build_memorybank(client, tr)
    build_awm(client, tr)
    build_expel(client, tr)
    build_genagents(client, tr)
    print("MEM_BASELINES_DONE", flush=True)


if __name__ == "__main__":
    main()
