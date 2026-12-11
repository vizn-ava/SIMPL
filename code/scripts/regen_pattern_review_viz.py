#!/usr/bin/env python3
"""Regenerate diversified pattern-card review (top1/2 + rand@top100) and full 64 viz."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from proagent.data import load_pool
from src.models.ga_sae import GASAE

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
rng = random.Random(SEED)


def diversify_contexts(
    W,
    train_sids,
    users,
    texts,
    labels,
    j: int,
    n_keep: int = 6,
    top_pool: int = 100,
    fixed_top: int = 2,
):
    """Keep top-1/2, then sample from top_pool with user+text dedup."""
    order = np.argsort(-W[:, j])
    pool_idx: list[int] = []
    for ii in order:
        if W[ii, j] < 1e-5:
            break
        pool_idx.append(int(ii))
        if len(pool_idx) >= top_pool:
            break
    if not pool_idx:
        return []

    rank_of = {ii: r + 1 for r, ii in enumerate(pool_idx)}

    def make(ii: int):
        return {
            "weight": round(float(W[ii, j]), 4),
            "label": int(labels[ii]),
            "sid": train_sids[ii],
            "user": users[ii],
            "text": texts[ii][:450],
            "rank": rank_of.get(ii, -1),
        }

    picked_ii: list[int] = []
    seen_user: set[str] = set()
    seen_txt: set[str] = set()
    for ii in pool_idx[:fixed_top]:
        picked_ii.append(ii)
        seen_user.add(users[ii])
        seen_txt.add(texts[ii][:60])

    cand = [ii for ii in pool_idx[fixed_top:]]
    rng.shuffle(cand)

    def take(prefer_new_user: bool):
        for ii in list(cand):
            if len(picked_ii) >= n_keep:
                break
            tkey = texts[ii][:60]
            if tkey in seen_txt:
                continue
            if prefer_new_user and users[ii] in seen_user:
                continue
            picked_ii.append(ii)
            seen_user.add(users[ii])
            seen_txt.add(tkey)
            cand.remove(ii)

    take(True)
    take(False)
    if len(picked_ii) < n_keep:
        for ii in pool_idx:
            if len(picked_ii) >= n_keep:
                break
            if ii in picked_ii:
                continue
            picked_ii.append(ii)

    out = []
    for k, ii in enumerate(picked_ii[:n_keep]):
        c = make(ii)
        if k < fixed_top:
            c["source"] = f"top{c['rank']}"
        else:
            c["source"] = f"rand@top{top_pool}(rank{c['rank']})"
        out.append(c)
    return out


def esc(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def intent_top(d: dict, n: int = 3) -> str:
    if not d:
        return "—"
    items = sorted(d.items(), key=lambda x: -x[1])[:n]
    return " · ".join(f"{k}({v:.0%})" for k, v in items)


def main():
    cards_payload = json.loads(
        (ROOT / "outputs/proagent/ga_sae_official/pattern_cards.json").read_text(
            encoding="utf-8"
        )
    )
    cards = cards_payload["cards"]
    review = json.loads(
        (ROOT / "research/模式卡抽检_20.json").read_text(encoding="utf-8")
    )
    meta = json.loads(
        (ROOT / "outputs/proagent/ga_sae_official/meta.json").read_text(encoding="utf-8")
    )
    emb = pd.read_parquet(
        ROOT / "outputs/proagent/sample_embeddings_official.parquet"
    ).set_index("sid")
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}

    by: dict[str, list] = defaultdict(list)
    for s in pool:
        by[s["user"]].append(s)
    train_sids: list[str] = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        train_sids.extend(
            x["sid"] for x in ss[: int(len(ss) * 0.7)] if x["sid"] in emb.index
        )

    X = np.stack(
        [np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in train_sids]
    )
    texts = [str(emb.loc[sid, "embed_text"]) for sid in train_sids]
    users = [sid2[sid]["user"] for sid in train_sids]
    labels = np.array([sid2[sid]["label"] for sid in train_sids])

    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(
        torch.load(
            ROOT / "outputs/proagent/ga_sae_official/gasae_official.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()
    X_t = F.normalize(torch.tensor(X), dim=1, eps=1e-8)
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_t), 512):
            outs.append(model.encode(X_t[i : i + 512], sparsify=True).numpy())
    W = np.concatenate(outs, 0)
    print("encoded", W.shape)

    # --- update 20-card review ---
    for it in review["items"]:
        rich = diversify_contexts(
            W,
            train_sids,
            users,
            texts,
            labels,
            it["proto_id"],
            n_keep=6,
            top_pool=100,
            fixed_top=2,
        )
        it["contexts_rich"] = rich
        it["contexts"] = [c["text"] for c in rich]
        n_users = len({c["user"] for c in rich})
        print(
            f"#{it['review_id']:02d} proto={it['proto_id']} "
            f"users={n_users}/6 labels={[c['label'] for c in rich]}"
        )

    review["sampling"] = {
        "method": "fixed top-1/2 + random from top-100 with user/text dedup",
        "seed": SEED,
        "contexts_per_card": 6,
        "top_pool": 100,
    }
    (ROOT / "research/模式卡抽检_20.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # --- full 64 catalog ---
    catalog = []
    for c in sorted(cards, key=lambda x: -x["lift"]):
        rich = diversify_contexts(
            W,
            train_sids,
            users,
            texts,
            labels,
            c["proto_id"],
            n_keep=4,
            top_pool=80,
            fixed_top=2,
        )
        lift = c["lift"]
        stratum = "high" if lift >= 1.5 else ("low" if lift <= 0.67 else "mid")
        catalog.append(
            {
                "proto_id": c["proto_id"],
                "name": c["name"],
                "p_help": round(c["p_help"], 3),
                "lift": round(lift, 3),
                "support": round(c["support"], 1),
                "stratum": stratum,
                "intent_dist": c.get("intent_dist") or {},
                "exemplars": (c.get("exemplars") or [])[:2],
                "contexts_rich": rich,
            }
        )

    hi = sum(1 for x in catalog if x["stratum"] == "high")
    mid = sum(1 for x in catalog if x["stratum"] == "mid")
    lo = sum(1 for x in catalog if x["stratum"] == "low")
    full = {
        "title": "SIMPL 64 行为原型全览",
        "n_proto": 64,
        "base_rate": cards_payload["base_rate"],
        "counts": {"high": hi, "mid": mid, "low": lo},
        "thresholds": {"high": "lift>=1.5", "low": "lift<=0.67"},
        "cards": catalog,
    }
    (ROOT / "research/模式卡全览_64.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("catalog", hi, mid, lo)

    write_review_html(review)
    write_catalog_html(full)
    print("done")


def write_review_html(review: dict) -> None:
    items = review["items"]
    rows = []
    for it in items:
        rich = it.get("contexts_rich") or []
        ctx_blocks = []
        for i, c in enumerate(rich, 1):
            lab = "求助" if c.get("label") else "非求助"
            src = c.get("source", "")
            ctx_blocks.append(
                f"""<div class="ctx">
  <div class="meta">#{i} · {esc(src)} · w={c.get('weight')} · {lab} · user={esc(str(c.get('user',''))[:8])}…</div>
  <pre>{esc(c.get('text',''))}</pre>
</div>"""
            )
        intent = intent_top(it.get("intent_dist") or {})
        rows.append(
            f"""<article class="card" data-rid="{it['review_id']}">
  <header>
    <span class="badge">{esc(it.get('stratum','?'))}</span>
    <h2>#{it['review_id']:02d} · proto {it['proto_id']} · {esc(it.get('name',''))}</h2>
    <p class="stats">p_help={it.get('p_help')} · lift={it.get('lift')} · support={it.get('support')} · intents: {esc(intent)}</p>
  </header>
  <div class="ex">{esc(' | '.join((it.get('exemplars') or [])[:2]))}</div>
  <div class="ctxs">{''.join(ctx_blocks)}</div>
  <div class="score">
    <label>匹配度
      <select data-field="match">
        <option value="">—</option>
        <option value="3">3 很准</option>
        <option value="2">2 大致准</option>
        <option value="1">1 勉强</option>
        <option value="0">0 不准</option>
      </select>
    </label>
    <label>备注 <input data-field="note" placeholder="可选"></label>
  </div>
</article>"""
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>模式卡抽检 20（去重采样）</title>
<style>
:root {{ --bg:#0f1419; --card:#1a2332; --text:#e7ecf3; --muted:#8b9bb4; --accent:#3d8bfd; --hi:#2dd4a8; --lo:#f07178; --mid:#e6c07b; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:15px/1.5 "Segoe UI", "PingFang SC", sans-serif; background:var(--bg); color:var(--text); }}
header.page {{ padding:24px 28px; border-bottom:1px solid #2a3548; position:sticky; top:0; background:#0f1419ee; backdrop-filter:blur(8px); z-index:5; }}
h1 {{ margin:0 0 6px; font-size:1.35rem; }}
.sub {{ color:var(--muted); font-size:.92rem; }}
main {{ max-width:980px; margin:0 auto; padding:20px 16px 80px; display:grid; gap:18px; }}
.card {{ background:var(--card); border-radius:12px; padding:16px 18px; border:1px solid #2a3548; }}
.badge {{ display:inline-block; font-size:.75rem; padding:2px 8px; border-radius:999px; text-transform:uppercase; }}
.badge[data-s=high], .card:has(.badge:first-child) .badge {{ background:#16352c; color:var(--hi); }}
h2 {{ margin:8px 0 4px; font-size:1.05rem; }}
.stats, .ex {{ color:var(--muted); font-size:.88rem; margin:0 0 10px; }}
.ctx {{ background:#121820; border-radius:8px; padding:10px 12px; margin:8px 0; }}
.ctx .meta {{ color:var(--accent); font-size:.78rem; margin-bottom:4px; }}
.ctx pre {{ margin:0; white-space:pre-wrap; word-break:break-word; font:13px/1.45 Consolas, monospace; color:#c8d0dc; }}
.score {{ display:flex; gap:16px; flex-wrap:wrap; margin-top:12px; padding-top:12px; border-top:1px solid #2a3548; }}
.score label {{ display:flex; gap:8px; align-items:center; color:var(--muted); font-size:.9rem; }}
.score select, .score input {{ background:#0f1419; color:var(--text); border:1px solid #3a4a63; border-radius:6px; padding:6px 8px; }}
.toolbar {{ display:flex; gap:10px; margin-top:12px; flex-wrap:wrap; }}
button {{ background:var(--accent); color:#fff; border:0; border-radius:8px; padding:8px 14px; cursor:pointer; font-weight:600; }}
button.sec {{ background:#2a3548; }}
</style>
</head>
<body>
<header class="page">
  <h1>模式卡人工抽检（20 张）</h1>
  <p class="sub">采样：固定 top-1/top-2 + 在 top-100 内用户/文本去重随机抽 4 条（seed={review.get('sampling',{}).get('seed',42)}）。按匹配度打分后导出 JSON。</p>
  <div class="toolbar">
    <button id="export">导出评分 JSON</button>
    <button class="sec" id="loadLocal">从本地恢复</button>
  </div>
</header>
<main>
{''.join(rows)}
</main>
<script>
const KEY='pattern_review_scores_v2';
function collect() {{
  return [...document.querySelectorAll('article.card')].map(el => ({{
    review_id: +el.dataset.rid,
    match: el.querySelector('[data-field=match]').value,
    note: el.querySelector('[data-field=note]').value,
  }}));
}}
function save() {{ localStorage.setItem(KEY, JSON.stringify(collect())); }}
document.querySelectorAll('select,input').forEach(el => el.addEventListener('change', save));
document.querySelectorAll('input').forEach(el => el.addEventListener('input', save));
document.getElementById('export').onclick = () => {{
  const blob = new Blob([JSON.stringify({{scores: collect()}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='模式卡抽检评分.json'; a.click();
}};
document.getElementById('loadLocal').onclick = () => {{
  const raw = localStorage.getItem(KEY); if(!raw) return alert('无本地存档');
  const scores = JSON.parse(raw);
  scores.forEach(s => {{
    const el = document.querySelector(`article[data-rid="${{s.review_id}}"]`);
    if(!el) return;
    el.querySelector('[data-field=match]').value = s.match||'';
    el.querySelector('[data-field=note]').value = s.note||'';
  }});
}};
try {{
  const raw = localStorage.getItem(KEY);
  if(raw) document.getElementById('loadLocal').click();
}} catch(e) {{}}
</script>
</body>
</html>"""
    (ROOT / "research/模式卡抽检_20.html").write_text(html, encoding="utf-8")


def write_catalog_html(full: dict) -> None:
    base = full.get("base_rate", 0)
    counts = full.get("counts", {})
    # lift bar chart data
    lifts = [c["lift"] for c in full["cards"]]
    max_lift = max(lifts) if lifts else 1

    cards_html = []
    for c in full["cards"]:
        color = {"high": "#2dd4a8", "mid": "#e6c07b", "low": "#f07178"}[c["stratum"]]
        w = max(4, min(100, c["lift"] / max_lift * 100))
        intent = intent_top(c.get("intent_dist") or {})
        ctxs = []
        for i, cx in enumerate(c.get("contexts_rich") or [], 1):
            lab = "求助" if cx.get("label") else "非求助"
            ctxs.append(
                f'<div class="mini"><span class="tag">{esc(cx.get("source",""))} · {lab}</span>'
                f"<pre>{esc(cx.get('text',''))}</pre></div>"
            )
        exemplars = " · ".join(esc(x) for x in (c.get("exemplars") or [])[:2])
        cards_html.append(
            f"""<article class="pc" data-stratum="{c['stratum']}" id="p{c['proto_id']}">
  <div class="row">
    <div class="pid">#{c['proto_id']:02d}</div>
    <div class="body">
      <h3>{esc(c['name'])}</h3>
      <div class="barwrap"><div class="bar" style="width:{w:.1f}%;background:{color}"></div></div>
      <p class="meta"><span style="color:{color}">{c['stratum'].upper()}</span>
        · lift={c['lift']} · p_help={c['p_help']} · support={c['support']}
        · intents: {esc(intent)}</p>
      <p class="ex">{exemplars or '—'}</p>
      <details><summary>示例语境（top1/2 + 去重随机）</summary>{''.join(ctxs) or '<p>—</p>'}</details>
    </div>
  </div>
</article>"""
        )

    # compact name list table
    table_rows = []
    for c in full["cards"]:
        table_rows.append(
            f"<tr class='{c['stratum']}'><td>{c['proto_id']}</td><td>{esc(c['name'])}</td>"
            f"<td>{c['lift']}</td><td>{c['p_help']}</td><td>{c['support']}</td>"
            f"<td>{esc(intent_top(c.get('intent_dist') or {}, 2))}</td></tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{esc(full['title'])}</title>
<style>
:root {{ --bg:#0b1220; --panel:#151d2e; --text:#e8eef8; --muted:#8fa0b8; --line:#243044; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:14px/1.5 "Segoe UI","PingFang SC",sans-serif; background:var(--bg); color:var(--text); }}
.hero {{ padding:28px 24px 18px; border-bottom:1px solid var(--line); background:linear-gradient(160deg,#101a2e,#0b1220 60%); }}
.hero h1 {{ margin:0 0 8px; font-size:1.5rem; }}
.hero p {{ margin:0; color:var(--muted); max-width:820px; }}
.stats {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:16px; }}
.stat {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 14px; min-width:110px; }}
.stat b {{ display:block; font-size:1.25rem; }}
.stat span {{ color:var(--muted); font-size:.8rem; }}
.filters {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; }}
.filters button {{ background:#1c2740; color:var(--text); border:1px solid var(--line); border-radius:999px; padding:6px 12px; cursor:pointer; }}
.filters button.active {{ background:#2b6cb0; border-color:#2b6cb0; }}
.layout {{ display:grid; grid-template-columns: 360px 1fr; gap:0; min-height:70vh; }}
@media (max-width: 960px) {{ .layout {{ grid-template-columns:1fr; }} }}
.side {{ border-right:1px solid var(--line); background:#0e1626; max-height:calc(100vh - 160px); overflow:auto; position:sticky; top:0; }}
.side table {{ width:100%; border-collapse:collapse; font-size:12px; }}
.side th, .side td {{ padding:7px 8px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
.side th {{ position:sticky; top:0; background:#152038; z-index:1; color:var(--muted); font-weight:600; }}
.side tr.high td:nth-child(3) {{ color:#2dd4a8; }}
.side tr.mid td:nth-child(3) {{ color:#e6c07b; }}
.side tr.low td:nth-child(3) {{ color:#f07178; }}
.side tr:hover {{ background:#1a2438; cursor:pointer; }}
.main {{ padding:16px; display:grid; gap:12px; }}
.pc {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }}
.row {{ display:flex; gap:12px; }}
.pid {{ width:42px; height:42px; border-radius:10px; background:#1c2740; display:flex; align-items:center; justify-content:center; font-weight:700; color:#9ec1ff; flex-shrink:0; }}
.body {{ flex:1; min-width:0; }}
h3 {{ margin:0 0 6px; font-size:1rem; }}
.barwrap {{ height:6px; background:#0b1220; border-radius:99px; overflow:hidden; margin-bottom:6px; }}
.bar {{ height:100%; border-radius:99px; }}
.meta, .ex {{ margin:0 0 6px; color:var(--muted); font-size:.85rem; }}
details {{ margin-top:6px; }}
summary {{ cursor:pointer; color:#9ec1ff; font-size:.85rem; }}
.mini {{ margin:8px 0; background:#0b1220; border-radius:8px; padding:8px 10px; }}
.tag {{ display:block; color:#6ea8fe; font-size:.75rem; margin-bottom:4px; }}
.mini pre {{ margin:0; white-space:pre-wrap; word-break:break-word; font:12px/1.4 Consolas,monospace; color:#c5d0e0; }}
.hidden {{ display:none !important; }}
</style>
</head>
<body>
<section class="hero">
  <h1>{esc(full['title'])}</h1>
  <p>训练集 time7030 前 70% 上学到的 K=64 行为原型。lift = p_help / base_rate（base≈{base:.3f}）。
  high: lift≥1.5（n={counts.get('high')}）· mid: 0.67&lt;lift&lt;1.5（n={counts.get('mid')}）· low: lift≤0.67（n={counts.get('low')}）。
  右侧卡片展开可看去重语境；左侧表可跳转。</p>
  <div class="stats">
    <div class="stat"><b>64</b><span>原型总数</span></div>
    <div class="stat"><b style="color:#2dd4a8">{counts.get('high')}</b><span>高 lift（助推）</span></div>
    <div class="stat"><b style="color:#e6c07b">{counts.get('mid')}</b><span>中性</span></div>
    <div class="stat"><b style="color:#f07178">{counts.get('low')}</b><span>低 lift</span></div>
  </div>
  <div class="filters">
    <button class="active" data-f="all">全部</button>
    <button data-f="high">High</button>
    <button data-f="mid">Mid</button>
    <button data-f="low">Low</button>
  </div>
</section>
<div class="layout">
  <aside class="side">
    <table>
      <thead><tr><th>#</th><th>名称</th><th>lift</th><th>p</th><th>sup</th><th>意图</th></tr></thead>
      <tbody>
        {''.join(table_rows)}
      </tbody>
    </table>
  </aside>
  <section class="main" id="cards">
    {''.join(cards_html)}
  </section>
</div>
<script>
const cards = [...document.querySelectorAll('.pc')];
const rows = [...document.querySelectorAll('.side tbody tr')];
document.querySelectorAll('.filters button').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.f;
    cards.forEach(c => {{
      c.classList.toggle('hidden', f!=='all' && c.dataset.stratum!==f);
    }});
    rows.forEach(r => {{
      r.classList.toggle('hidden', f!=='all' && !r.classList.contains(f));
    }});
  }};
}});
rows.forEach(r => {{
  r.onclick = () => {{
    const id = 'p' + r.children[0].textContent.trim();
    const el = document.getElementById(id);
    if(el) el.scrollIntoView({{behavior:'smooth', block:'start'}});
  }};
}});
</script>
</body>
</html>"""
    (ROOT / "research/模式卡全览_64.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
