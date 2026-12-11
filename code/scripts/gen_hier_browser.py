#!/usr/bin/env python3
"""Injects hierarchy.json into the template and writes the self-contained atlas browser (Chinese and English pages)."""
from __future__ import annotations

import io
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402

SRC = OUTPUT_ROOT / "proagent" / "ga_sae_28k" / "hierarchy.json"
NAMES_EN = OUTPUT_ROOT / "proagent" / "ga_sae_28k" / "names_en.json"
DST_ZH = OUTPUT_ROOT / "html" / "atlas_browser_zh.html"
DST_EN = OUTPUT_ROOT / "html" / "atlas_browser_en.html"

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

STRINGS = {
    "zh": {
        "HTML_LANG": "zh-CN",
        "TITLE": "SIMPL · 13,251 事件层次行为图谱(16 主题 × 256 原型)",
        "H1": "13,251 事件层次行为图谱 · 16 主题 × 256 细原型",
        "SUB": ("SIMPL 在 13,251 条去重叠原始桌面事件上无标签挖掘;细原型字典原子经"
                "粗编码器归属主题(平均集中度 0.95)。lift = 该原型在基准训练集上的标定"
                "帮助率 / 基率,&gt;1 偏求助、&lt;1 偏勿扰。点卡片展开典型窗口。"),
        "PLACEHOLDER": "搜索原型名 / 应用 / 窗口标题…",
        "SORT_USAGE": "按用量排序",
        "SORT_LIFT_DESC": "按 lift 降序(偏求助)",
        "SORT_LIFT_ASC": "按 lift 升序(偏勿扰)",
        "STAT_SHOWN": "个原型显示中",
        "STAT_EVENTS": "训练事件",
        "STAT_USERS": "志愿者",
        "ALL_THEMES": "全部主题",
        "FINE_SUFFIX": " 个细原型",
        "USAGE_PREFIX": "用量 ",
        "USERS_SUFFIX": " 用户",
    },
    "en": {
        "HTML_LANG": "en",
        "TITLE": "SIMPL · 13,251-event hierarchical behavioral atlas (16 themes × 256 prototypes)",
        "H1": "13,251-event hierarchical behavioral atlas · 16 themes × 256 fine prototypes",
        "SUB": ("Mined label-free by SIMPL from 13,251 de-overlapped raw desktop events; "
                "fine dictionary atoms are assigned to themes by the coarse encoder "
                "(mean concentration 0.95). lift = the prototype's calibrated help rate on "
                "the benchmark training split / base rate; &gt;1 leans help-seeking, "
                "&lt;1 leans interruption-averse. Click a card to expand typical windows."),
        "PLACEHOLDER": "Search prototype names / apps / window titles…",
        "SORT_USAGE": "Sort by usage",
        "SORT_LIFT_DESC": "Sort by lift, desc (help-seeking)",
        "SORT_LIFT_ASC": "Sort by lift, asc (interruption-averse)",
        "STAT_SHOWN": "prototypes shown",
        "STAT_EVENTS": "training events",
        "STAT_USERS": "volunteers",
        "ALL_THEMES": "All themes",
        "FINE_SUFFIX": " prototypes",
        "USAGE_PREFIX": "usage ",
        "USERS_SUFFIX": " users",
    },
}

TEMPLATE = r"""<!DOCTYPE html>
<html lang="__HTML_LANG__">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>__TITLE__</title>
<style>
:root {
  --bg:#0c1220; --panel:#141c2c; --panel2:#1a2438; --text:#e8eef8;
  --muted:#8fa0b8; --line:#2a3548; --accent:#3b82f6; --high:#2dd4a8;
  --mid:#e6c07b; --low:#f07178; --chip:#243044;
}
* { box-sizing:border-box; }
body {
  margin:0; font:14px/1.5 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  background:var(--bg); color:var(--text); height:100vh;
  display:flex; flex-direction:column; overflow:hidden;
}
header {
  flex:0 0 auto; padding:14px 18px 12px; border-bottom:1px solid var(--line);
  background:linear-gradient(165deg,#121a2c,#0c1220 70%);
}
header h1 { margin:0 0 4px; font-size:1.15rem; font-weight:650; }
header .sub { margin:0; color:var(--muted); font-size:.85rem; max-width:960px; }
.toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:10px; }
.toolbar input[type=search] {
  flex:1 1 220px; min-width:180px; max-width:360px; background:var(--panel);
  border:1px solid var(--line); color:var(--text); border-radius:8px;
  padding:7px 10px; outline:none;
}
.toolbar input:focus { border-color:var(--accent); }
.toolbar select {
  background:var(--panel2); color:var(--text); border:1px solid var(--line);
  border-radius:8px; padding:6px 10px; cursor:pointer;
}
.stat {
  background:var(--panel); border:1px solid var(--line); border-radius:8px;
  padding:6px 10px; font-size:.8rem; color:var(--muted);
}
.stat b { color:var(--text); margin-right:4px; }
.layout { flex:1 1 auto; display:grid; grid-template-columns:320px 1fr; min-height:0; }
@media (max-width:760px){ .layout { grid-template-columns:1fr; } #themes { max-height:38vh; } }
#themes, #cards { overflow:auto; min-height:0; }
#themes { border-right:1px solid var(--line); }
.theme {
  padding:10px 14px; border-bottom:1px solid var(--line); cursor:pointer;
}
.theme:hover, .theme.active { background:var(--panel2); }
.theme .row1 { display:flex; justify-content:space-between; align-items:baseline; gap:8px; }
.theme .tname { font-weight:640; font-size:.92rem; }
.theme .tid { color:#9ec1ff; font-size:.75rem; font-weight:700; }
.theme .row2 { display:flex; justify-content:space-between; margin-top:4px; }
.theme .meta { color:var(--muted); font-size:.75rem; }
.usagebar { height:4px; border-radius:2px; background:var(--chip); margin-top:7px; overflow:hidden; }
.usagebar > i { display:block; height:100%; background:var(--accent); }
#cards { padding:14px; display:grid; gap:10px; align-content:start;
  grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); }
.card {
  background:var(--panel); border:1px solid var(--line); border-radius:10px;
  padding:11px 13px; cursor:pointer; transition:border-color .12s;
}
.card:hover { border-color:var(--accent); }
.card .top { display:flex; justify-content:space-between; align-items:baseline; gap:8px; }
.card .pid { color:#9ec1ff; font-size:.75rem; font-weight:700; }
.card .name { font-size:.9rem; margin:5px 0 7px; min-height:2.6em; }
.badge {
  display:inline-block; font-size:.7rem; padding:1px 7px; border-radius:999px;
  border:1px solid var(--line);
}
.badge.high { color:var(--high); border-color:#1a5c4a; background:#0f2a22; }
.badge.mid  { color:var(--mid);  border-color:#5c4a1a; background:#2a2410; }
.badge.low  { color:var(--low);  border-color:#5c1a22; background:#2a1014; }
.chips { display:flex; flex-wrap:wrap; gap:5px; margin:6px 0; }
.chip {
  background:var(--chip); border-radius:6px; padding:1px 7px;
  font-size:.72rem; color:var(--muted); max-width:100%;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
}
.card .meta { color:var(--muted); font-size:.73rem; display:flex; gap:10px; flex-wrap:wrap; }
.card .wins { display:none; margin-top:8px; border-top:1px dashed var(--line); padding-top:7px; }
.card.open .wins { display:block; }
.card .wins div {
  color:var(--muted); font-size:.74rem; padding:2px 0;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
}
</style>
</head>
<body>
<header>
  <h1>__H1__</h1>
  <p class="sub">__SUB__</p>
  <div class="toolbar">
    <input id="q" type="search" placeholder="__PLACEHOLDER__"/>
    <select id="sort">
      <option value="usage">__SORT_USAGE__</option>
      <option value="lift_desc">__SORT_LIFT_DESC__</option>
      <option value="lift_asc">__SORT_LIFT_ASC__</option>
    </select>
    <span class="stat"><b id="statN">0</b>__STAT_SHOWN__</span>
    <span class="stat"><b>__N_EVENTS__</b>__STAT_EVENTS__</span>
    <span class="stat"><b>17</b>__STAT_USERS__</span>
  </div>
</header>
<div class="layout">
  <nav id="themes"></nav>
  <main id="cards"></main>
</div>
<script>
const DATA = __DATA__;
const L = __L__;
const fines = DATA.fine, themes = DATA.themes;
const maxThemeUsage = Math.max(...themes.map(t => t.usage));
let curTheme = -1;   // -1 = all
let query = "", sortKey = "usage";

function liftBadge(l) {
  const cls = l >= 1.15 ? "high" : (l <= 0.85 ? "low" : "mid");
  return `<span class="badge ${cls}">lift ${l.toFixed(2)}</span>`;
}
function esc(s) { return (s||"").replace(/&/g,"&amp;").replace(/</g,"&lt;"); }

function renderThemes() {
  const nav = document.getElementById("themes");
  const items = [{id:-1, name:L.ALL_THEMES, usage:maxThemeUsage, children:fines.map(f=>f.id)}]
    .concat([...themes].sort((a,b)=>b.usage-a.usage));
  nav.innerHTML = items.map(t => `
    <div class="theme ${t.id===curTheme?"active":""}" onclick="pick(${t.id})">
      <div class="row1"><span class="tname">${esc(t.name)}</span>
        <span class="tid">${t.id<0?"":"T"+t.id}</span></div>
      <div class="row2"><span class="meta">${t.children.length}${L.FINE_SUFFIX}</span>
        <span class="meta">${t.id<0?"":L.USAGE_PREFIX+(t.usage*100).toFixed(1)+"%"}</span></div>
      <div class="usagebar"><i style="width:${Math.round(t.usage/maxThemeUsage*100)}%"></i></div>
    </div>`).join("");
}
function pick(id) { curTheme = id; renderThemes(); renderCards(); }

function renderCards() {
  let list = curTheme < 0 ? fines : fines.filter(f => f.parent === curTheme);
  if (query) {
    const q = query.toLowerCase();
    list = list.filter(f =>
      (f.name + " " + f.top_apps.join(" ") + " " + f.top_windows.join(" "))
        .toLowerCase().includes(q));
  }
  list = [...list].sort((a,b) =>
    sortKey === "usage" ? b.usage - a.usage :
    sortKey === "lift_desc" ? b.lift - a.lift : a.lift - b.lift);
  document.getElementById("statN").textContent = list.length;
  document.getElementById("cards").innerHTML = list.map(f => `
    <div class="card" onclick="this.classList.toggle('open')">
      <div class="top"><span class="pid">#${f.id} · T${f.parent} ${esc(themes[f.parent].name)}</span>
        ${liftBadge(f.lift)}</div>
      <div class="name">${esc(f.name)}</div>
      <div class="chips">${f.top_apps.map(a=>`<span class="chip">${esc(a)}</span>`).join("")}</div>
      <div class="meta"><span>${L.USAGE_PREFIX}${(f.usage*100).toFixed(2)}%</span>
        <span>${f.n_users}${L.USERS_SUFFIX}</span><span>p=${f.p_help.toFixed(2)}</span></div>
      <div class="wins">${f.top_windows.map(w=>`<div>▸ ${esc(w)}</div>`).join("")}</div>
    </div>`).join("");
}
document.getElementById("q").addEventListener("input", e => { query = e.target.value; renderCards(); });
document.getElementById("sort").addEventListener("change", e => { sortKey = e.target.value; renderCards(); });
renderThemes(); renderCards();
</script>
</body>
</html>
"""


def build(data: dict, lang: str, dst: Path) -> None:
    s = STRINGS[lang]
    js_labels = {k: s[k] for k in
                 ("ALL_THEMES", "FINE_SUFFIX", "USAGE_PREFIX", "USERS_SUFFIX")}
    html = TEMPLATE
    for k, v in s.items():
        html = html.replace(f"__{k}__", v)
    html = (html
            .replace("__N_EVENTS__", f"{data['n_events']:,}")
            .replace("__L__", json.dumps(js_labels, ensure_ascii=False))
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    dst.write_text(html, encoding="utf-8")
    print(f"写入 {dst}  ({dst.stat().st_size/1024:.0f} KB)")


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    DST_ZH.parent.mkdir(parents=True, exist_ok=True)
    build(data, "zh", DST_ZH)
    print("注意: 页面内嵌原始窗口标题,分享前先运行 tools/sanitize_atlas_html.py")

    if not NAMES_EN.exists():
        print(f"跳过英文版: 缺 {NAMES_EN}(先跑 translate_hier_names.py)")
        return
    names_en = json.load(open(NAMES_EN, encoding="utf-8"))
    data_en = deepcopy(data)
    for t in data_en["themes"]:
        t["name"] = THEME_EN[t["id"]]
        t.pop("name_ctx", None)
    miss = 0
    for f in data_en["fine"]:
        en = names_en.get(str(f["id"]), "").strip()
        if en:
            f["name"] = en
        else:
            miss += 1
        f["top_windows"] = [w.replace("未知窗口", "(untitled window)")
                            for w in f["top_windows"]]
    if miss:
        print(f"警告: {miss} 个原型缺英文名,保留中文")
    build(data_en, "en", DST_EN)


if __name__ == "__main__":
    main()
