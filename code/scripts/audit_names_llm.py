#!/usr/bin/env python3
"""LLM audit (v3) of the 256 fine prototypes and 16 themes of the raw-stream hierarchy."""
from __future__ import annotations

import io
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

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

THEME_EN = {
    0: "Code debugging",
    1: "Materials modeling",
    2: "Lecture slides",
    3: "Tech-ops research",
    4: "Literature review",
    5: "File management",
    6: "Quant strategy dev.",
    7: "Spreadsheet work",
    8: "Academic editing",
    9: "Finance reconciliation",
    10: "Bio-finance analysis",
    11: "Collaborative docs",
    12: "Scholarly PDF reading",
    13: "Trade data checking",
    14: "Funding reports",
    15: "Investment prep",
}

OUT = OUTPUT_ROOT / "proagent" / "ga_sae_28k"
EMB28 = OUTPUT_ROOT / "proagent" / "emb28k_raw.parquet"
RAW_DIR = Path(r"<PROJECT_ROOT>")
HIER = OUT / "hierarchy.json"
NAMES_EN = OUT / "names_en.json"
CKPT256 = OUT / "gasae_28k_k256.pt"
CKPT16 = OUT / "gasae_28k_k16.pt"
AUDIT_CKPT = OUT / "audit_ckpt_v4.json"
REPORT = OUT / "audit_report.json"
HTML = ROOT / "research" / "命名审核_28k.html"

JUDGE_MODEL = "qwen3-max-2025-09-23"
N_NAMED, N_HELD = 6, 6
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


def load_28k_filtered():
    e28 = pd.read_parquet(EMB28)
    pool = load_pool()
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    cutoffs = {}
    for u, ss in by.items():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        if k < len(ss):
            cutoffs[u] = ss[k]["timestamp"]
    mask = [(cutoffs.get(r.user) is None or str(r.timestamp) < str(cutoffs[r.user]))
            for r in e28.itertuples()]
    return e28.loc[mask].reset_index(drop=True)


def get_field(text: str, prefix: str) -> str:
    for line in text.split("\n"):
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def load_summaries() -> dict:
    m = {}
    for f in sorted(RAW_DIR.glob("志愿者*.json")):
        d = json.load(open(f, encoding="utf-8"))
        for e in d["events"]:
            dd = (e.get("detailed_description") or "").strip()
            es = (e.get("event_summary") or "").strip()
            s = dd or es
            if s:
                m[str(e.get("event_id"))] = s
    return m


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


def member_evidence(W_col, texts, sids, summ_map,
                    n_core=N_NAMED, n_held=N_HELD, top=400):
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
        eid = str(sids[ii])
        eid = eid[len("raw_"):] if eid.startswith("raw_") else eid
        item = (app, win, seq_line(texts[ii]), summ_map.get(eid, "")[:260],
                float(W_col[ii]))
        (core if len(core) < n_core else held).append(item)
    return core, held


PROMPT = """你是行为模式图谱的命名审核员。一个"行为原型"是桌面事件的一个邻域,名字应描述其**核心成员**的共同行为模式。下面给出该原型的:
- 【核心成员】编码权重最高的事件(命名的依据)。每条含:应用、窗口标题、近5分钟应用切换序列,以及基于屏幕截图的行为摘要(命名时不可见,是独立的核对信号;人名/服务器等已作隐私占位符如 [USER_001])。
- 【邻域成员】权重次高的 held-out 事件,名字应大体适用,允许个别不贴合。

请判断:
1) 名字与【核心成员】的切换序列和截图摘要是否一致——注意"频繁切换"类描述应对照切换序列而非单条窗口;涉及的动作(编辑/搜索/对话等)应能在摘要中找到依据;
2) 英文名是否忠实对应中文名(允许意译,不允许语义改变;只比对两个名字本身)。

只输出一个 JSON 对象,不要其他文字:
{"verdict":"PASS|WARN|FAIL","reason":"一句话中文理由","en_match":"OK|MISMATCH","zh_fix":"","en_fix":""}
- PASS:名字准确描述核心成员且大体覆盖邻域;WARN:核心大体对但有偏差(过宽/过窄/次要成分错误,或邻域明显不适用);FAIL:名字与核心成员的摘要明显矛盾或捏造了摘要中不存在的动作。
- 仅在 WARN/FAIL 时给 zh_fix(≤25字)与 en_fix(≤10个英文词),否则留空字符串。

【中文名】{zh}
【英文名】{en}
【核心成员(命名依据)】
{core}
【邻域成员(held-out)】
{held}
"""


def fmt_members(members):
    lines = []
    for i, (app, win, seq, summ, w) in enumerate(members, 1):
        lines.append(f"{i}. [权重{w:.2f}] 应用={app} | 窗口={win}")
        lines.append(f"   切换序列: {seq}")
        lines.append(f"   截图摘要: {summ if summ else '(该事件无截图摘要)'}")
    return "\n".join(lines) if lines else "(无)"


def make_prompt(zh, en, core, held):
    return (PROMPT.replace("{zh}", zh).replace("{en}", en)
            .replace("{core}", fmt_members(core))
            .replace("{held}", fmt_members(held)))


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
            return {
                "verdict": v,
                "reason": str(d.get("reason", ""))[:120],
                "en_match": ("MISMATCH"
                             if str(d.get("en_match", "OK")).upper() == "MISMATCH"
                             else "OK"),
                "zh_fix": str(d.get("zh_fix", ""))[:40],
                "en_fix": str(d.get("en_fix", ""))[:80],
            }
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                time.sleep(4 * (attempt + 1))
                continue
            if attempt >= 2:
                print(f"  {key} give up: {e}", flush=True)
                return {"verdict": "ERROR", "reason": str(e)[:100],
                        "en_match": "OK", "zh_fix": "", "en_fix": ""}
            time.sleep(2)
    return {"verdict": "ERROR", "reason": "retries exhausted",
            "en_match": "OK", "zh_fix": "", "en_fix": ""}


def esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;")


def build_html(items, meta):
    order = {"FAIL": 0, "ERROR": 1, "WARN": 2, "PASS": 4}
    items = sorted(items, key=lambda x: (
        order.get(x["verdict"], 3) if x["en_match"] == "OK"
        else min(order.get(x["verdict"], 3), 3),
        -x.get("usage", 0)))
    n = len(items)
    cnt = {v: sum(1 for x in items if x["verdict"] == v)
           for v in ("PASS", "WARN", "FAIL", "ERROR")}
    n_mis = sum(1 for x in items if x["en_match"] == "MISMATCH")

    rows = []
    for x in items:
        badge = {"PASS": "pass", "WARN": "warn", "FAIL": "fail",
                 "ERROR": "fail"}[x["verdict"]]
        fix = ""
        if x["zh_fix"] or x["en_fix"]:
            fix = (f'<div class="fix">建议:{esc(x["zh_fix"])}'
                   f'{" / " + esc(x["en_fix"]) if x["en_fix"] else ""}</div>')
        mis = (' <span class="badge fail">EN 不符</span>'
               if x["en_match"] == "MISMATCH" else "")
        ev = "".join(f"<div>▸ {esc(w)}</div>" for w in x["evidence"])
        rows.append(f"""
<div class="item {badge}">
  <div class="head">
    <span class="pid">{esc(x['key'])}</span>
    <span class="badge {badge}">{x['verdict']}</span>{mis}
    <span class="meta">{esc(x.get('theme',''))} · usage {x.get('usage',0)*100:.2f}%</span>
  </div>
  <div class="names"><b>中</b> {esc(x['zh'])}<br/><b>EN</b> {esc(x['en'])}</div>
  <div class="reason">{esc(x['reason'])}</div>
  {fix}
  <details><summary>成员证据({len(x['evidence'])} 条:核心 + held-out 邻域;截图摘要命名时未见)</summary>
    <div class="ev">{ev}</div></details>
</div>""")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>28k 图谱命名审核 · LLM 初审 + 人工确认</title>
<style>
body {{ margin:0; font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;
  background:#0c1220; color:#e8eef8; }}
.wrap {{ max-width:1060px; margin:0 auto; padding:20px 18px 60px; }}
h1 {{ font-size:1.25rem; margin:0 0 6px; }}
.sub {{ color:#8fa0b8; font-size:.85rem; }}
.summary {{ display:flex; gap:10px; flex-wrap:wrap; margin:14px 0 6px; }}
.summary span {{ background:#141c2c; border:1px solid #2a3548; border-radius:8px;
  padding:6px 12px; font-size:.85rem; }}
.howto {{ background:#10192b; border:1px solid #2a3548; border-radius:10px;
  padding:10px 14px; font-size:.83rem; color:#aebdd4; margin:10px 0 18px; }}
.item {{ background:#141c2c; border:1px solid #2a3548; border-left-width:4px;
  border-radius:10px; padding:10px 14px; margin:10px 0; }}
.item.fail {{ border-left-color:#f07178; }}
.item.warn {{ border-left-color:#e6c07b; }}
.item.pass {{ border-left-color:#2dd4a8; }}
.head {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
.pid {{ color:#9ec1ff; font-weight:700; font-size:.8rem; }}
.badge {{ font-size:.7rem; padding:1px 8px; border-radius:999px; border:1px solid; }}
.badge.pass {{ color:#2dd4a8; border-color:#1a5c4a; background:#0f2a22; }}
.badge.warn {{ color:#e6c07b; border-color:#5c4a1a; background:#2a2410; }}
.badge.fail {{ color:#f07178; border-color:#5c1a22; background:#2a1014; }}
.meta {{ color:#8fa0b8; font-size:.75rem; margin-left:auto; }}
.names {{ margin:7px 0 4px; font-size:.9rem; }}
.reason {{ color:#aebdd4; font-size:.82rem; }}
.fix {{ color:#e6c07b; font-size:.82rem; margin-top:3px; }}
details {{ margin-top:6px; }}
summary {{ color:#8fa0b8; font-size:.78rem; cursor:pointer; }}
.ev div {{ color:#8fa0b8; font-size:.76rem; padding:3px 0; border-bottom:1px dashed #222c40; }}
</style></head><body><div class="wrap">
<h1>28k 层次图谱命名审核</h1>
<p class="sub">初审:{esc(meta['judge'])} · 证据 = 核心成员(命名依据,权重 top-{N_NAMED})+ 邻域成员(held-out {N_HELD} 条);每条含应用切换序列 + 截图级行为摘要(摘要命名器从未见过)· {meta['ts']}</p>
<div class="summary">
  <span>共 <b>{n}</b> 节点(256 原型 + 16 主题)</span>
  <span style="color:#2dd4a8">PASS(完全正确) <b>{cnt['PASS']}</b></span>
  <span style="color:#e6c07b">WARN(基本正确,已接受) <b>{cnt['WARN']}</b></span>
  <span style="color:#f07178">FAIL(存疑 / 不够全面,保留标记) <b>{cnt['FAIL']}</b>{' + ERROR ' + str(cnt['ERROR']) if cnt['ERROR'] else ''}</span>
  <span>EN 译名不符 <b>{n_mis}</b></span>
</div>
<div class="howto"><b>人工核定语义(已确认):</b>PASS = 完全正确;WARN = 基本正确(轻微过宽/过窄,接受);FAIL = 存疑或覆盖不够全面(在发布物中保留标记,不静默改写)。
要改名:细原型改 <code>outputs/proagent/ga_sae_28k/hierarchy.json</code> 的 <code>name</code>(中文)与 <code>names_en.json</code>(英文),主题名改 <code>hierarchy.json</code> 与浏览器脚本的 <code>THEME_EN</code>;然后重跑 <code>python scripts/gen_hier_browser.py</code> 即可同步两个浏览器。</div>
{''.join(rows)}
</div></body></html>"""
    HTML.write_text(html, encoding="utf-8")


def main():
    hier = json.load(open(HIER, encoding="utf-8"))
    names_en = json.load(open(NAMES_EN, encoding="utf-8"))

    print("加载 28k 过滤事件 + 编码 ...", flush=True)
    e28f = load_28k_filtered()
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    texts = e28f["embed_text"].tolist()
    sids = e28f["sid"].tolist()

    print("加载截图级事件摘要 ...", flush=True)
    summ_map = load_summaries()
    n_cov = sum(1 for s in sids
                if summ_map.get(str(s)[len("raw_"):]) )
    print(f"摘要覆盖 {n_cov}/{len(sids)} ({n_cov/len(sids):.0%})", flush=True)

    m256 = GASAE(1024, 256, topk=6)
    m256.load_state_dict(torch.load(CKPT256, map_location="cpu", weights_only=True))
    m16 = GASAE(1024, 16, topk=3)
    m16.load_state_dict(torch.load(CKPT16, map_location="cpu", weights_only=True))
    W256 = encode(m256, X28)
    W16 = encode(m16, X28)
    print(f"events={len(texts)}  W256={W256.shape}  W16={W16.shape}", flush=True)

    ckpt = json.load(open(AUDIT_CKPT, encoding="utf-8")) if AUDIT_CKPT.exists() else {}

    def ev_display(core, held):
        out = []
        for tag, members in (("核心", core), ("邻域", held)):
            for app, win, seq, summ, w in members:
                out.append(f"[{tag} w={w:.2f}] {app} · {win} · {seq}"
                           f" —— {summ or '(无摘要)'}")
        return out

    tasks = []
    for f in hier["fine"]:
        key = f"f{f['id']}"
        core, held = member_evidence(W256[:, f["id"]], texts, sids, summ_map)
        tasks.append({
            "key": key, "kind": "fine",
            "zh": f["name"], "en": names_en.get(str(f["id"]), ""),
            "theme": f"T{f['parent']}", "usage": f["usage"],
            "evidence": ev_display(core, held),
            "prompt": make_prompt(f["name"], names_en.get(str(f["id"]), ""),
                                  core, held),
        })
    for t in hier["themes"]:
        key = f"t{t['id']}"
        core, held = member_evidence(W16[:, t["id"]], texts, sids, summ_map)
        kid_names = "; ".join(hier["fine"][j]["name"] for j in t["children"][:6])
        held_t = held + [("(子原型名)", "该主题下细原型名字样例", "-",
                          kid_names, 0.0)]
        tasks.append({
            "key": key, "kind": "theme",
            "zh": t["name"], "en": THEME_EN[t["id"]],
            "theme": "theme", "usage": t["usage"],
            "evidence": ev_display(core, held),
            "prompt": make_prompt(t["name"], THEME_EN[t["id"]], core, held_t),
        })

    todo = [t for t in tasks if t["key"] not in ckpt]
    print(f"待审核 {len(todo)}/{len(tasks)}(judge={JUDGE_MODEL})", flush=True)

    if todo:
        from openai import OpenAI
        client = OpenAI(api_key=load_env_key(),
                        base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                        http_client=httpx.Client(trust_env=False, timeout=120))
        done = 0

        def work(t):
            nonlocal done
            r = judge_one(client, t["key"], t["prompt"])
            ckpt[t["key"]] = r
            done += 1
            if done % 16 == 0:
                json.dump(ckpt, open(AUDIT_CKPT, "w", encoding="utf-8"),
                          ensure_ascii=False, indent=1)
                print(f"  {done}/{len(todo)}", flush=True)

        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(work, todo))
        json.dump(ckpt, open(AUDIT_CKPT, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)

    items = []
    for t in tasks:
        r = ckpt[t["key"]]
        items.append({**{k: t[k] for k in
                         ("key", "kind", "zh", "en", "theme", "usage", "evidence")},
                      **r})

    cnt = {v: sum(1 for x in items if x["verdict"] == v)
           for v in ("PASS", "WARN", "FAIL", "ERROR")}
    n_mis = sum(1 for x in items if x["en_match"] == "MISMATCH")
    meta = {"judge": JUDGE_MODEL, "n": len(items), "counts": cnt,
            "en_mismatch": n_mis,
            "protocol": "core members (naming basis, top-6 unique-window) judged "
                        "against app-switch sequences + screenshot-level event "
                        "summaries (never seen by the namer), plus 6 held-out "
                        "neighborhood members",
            "ts": time.strftime("%Y-%m-%d %H:%M")}
    json.dump({"meta": meta, "items": items},
              open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    build_html(items, meta)

    print("\n==== 审核汇总 ====")
    print(f"PASS={cnt['PASS']}  WARN={cnt['WARN']}  FAIL={cnt['FAIL']}"
          f"  ERROR={cnt['ERROR']}  EN不符={n_mis}")
    for x in items:
        if x["verdict"] in ("FAIL", "ERROR") or x["en_match"] == "MISMATCH":
            print(f"  [{x['verdict']}{'/EN' if x['en_match']=='MISMATCH' else ''}] "
                  f"{x['key']} {x['zh']}  ->  {x['zh_fix'] or x['reason'][:40]}")
    print(f"\n报告: {REPORT}\n人工过目页面: {HTML}")


if __name__ == "__main__":
    main()
