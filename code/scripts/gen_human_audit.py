#!/usr/bin/env python3
"""Builds the human-audit materials for card names and a self-contained annotation page."""
from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
HELDOUT = (6, 12)
N_CTX = 4


def clip_ctx(t: str, n=350) -> str:
    return t.split("Recent activity:")[0].strip()[:n]


def main():
    cards = json.loads((PA / "ga_sae_official" / "pattern_cards.json")
                       .read_text(encoding="utf-8"))["cards"]
    names = {c["proto_id"]: c["name"] for c in cards}
    K = len(cards)

    pool = load_pool()
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    train = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        train.extend(ss[:int(len(ss) * 0.7)])
    train_sids = [s["sid"] for s in train]

    emb = pd.read_parquet(PA / "sample_embeddings_official.parquet").set_index("sid")
    X = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in train_sids])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    texts = [str(emb.loc[sid, "embed_text"]) for sid in train_sids]

    base = PA / "ga_sae_official"
    meta = json.load(open(base / "meta.json", encoding="utf-8"))
    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(torch.load(base / "gasae_official.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        W = model.encode(torch.from_numpy(X), sparsify=True).numpy()
    orders = {j: np.argsort(-W[:, j]) for j in range(K)}

    rngA = random.Random(0)
    tasksA = []
    for j in range(K):
        held = [clip_ctx(texts[i]) for i in orders[j][HELDOUT[0]:HELDOUT[1]]][:N_CTX]
        distract = rngA.sample([names[q] for q in range(K) if q != j], 3)
        options = distract + [names[j]]
        rngA.shuffle(options)
        tasksA.append({"id": f"A{j}", "proto_id": j, "contexts": held,
                       "options": options, "answer": options.index(names[j]) + 1})

    rngB = random.Random(1)
    tasksB = []
    for j in range(K):
        members = [clip_ctx(texts[i]) for i in orders[j][HELDOUT[0]:HELDOUT[0] + 3]]
        other = rngB.choice([q for q in range(K) if q != j])
        oi = orders[other][rngB.randrange(0, 8)]
        intruder = clip_ctx(texts[oi])
        items = members + [intruder]
        idx = list(range(4))
        rngB.shuffle(idx)
        tasksB.append({"id": f"B{j}", "proto_id": j, "intruder_proto": int(other),
                       "contexts": [items[i] for i in idx],
                       "answer": idx.index(3) + 1})

    payload = {"tasksA": tasksA, "tasksB": tasksB}
    json.dump(payload, open(PA / "human_audit_tasks.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"tasks: A={len(tasksA)} B={len(tasksB)}")

    ui_tasks = {
        "A": [{"id": t["id"], "contexts": t["contexts"], "options": t["options"]}
              for t in tasksA],
        "B": [{"id": t["id"], "contexts": t["contexts"]} for t in tasksB],
    }
    html = TEMPLATE.replace("__TASKS__", json.dumps(ui_tasks, ensure_ascii=False))
    out = ROOT / "research" / "人工核查_模式卡.html"
    out.write_text(html, encoding="utf-8")
    print(f"写入 {out}  ({out.stat().st_size/1024:.0f} KB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>模式卡人工核查(128 题,约 40-60 分钟)</title>
<style>
:root { --bg:#f6f7fb; --panel:#fff; --line:#dde3ee; --text:#1c2333; --muted:#66708a;
  --accent:#2563eb; --ok:#059669; }
* { box-sizing:border-box; }
body { margin:0; font:15px/1.65 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  background:var(--bg); color:var(--text); }
.wrap { max-width:860px; margin:0 auto; padding:24px 16px 80px; }
h1 { font-size:1.25rem; margin:0 0 6px; }
.sub { color:var(--muted); font-size:.88rem; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px;
  padding:18px 20px; margin-top:16px; }
.progress { position:sticky; top:0; z-index:5; background:var(--bg);
  padding:10px 0 6px; }
.bar { height:8px; background:#e3e8f4; border-radius:4px; overflow:hidden; }
.bar > i { display:block; height:100%; background:var(--accent); transition:width .2s; }
.pnum { font-size:.82rem; color:var(--muted); margin-top:4px; display:flex;
  justify-content:space-between; }
.qtitle { font-weight:650; margin-bottom:4px; }
.qhint { color:var(--muted); font-size:.85rem; margin-bottom:12px; }
.ctx { background:#f2f5fb; border:1px solid var(--line); border-radius:8px;
  padding:9px 12px; margin:7px 0; font-size:.86rem; white-space:pre-wrap;
  font-family:Consolas,"PingFang SC",monospace; }
.ctx b { color:var(--accent); font-family:inherit; }
.opt { display:block; width:100%; text-align:left; background:#fff;
  border:1.5px solid var(--line); border-radius:9px; padding:10px 13px;
  margin:7px 0; cursor:pointer; font:inherit; }
.opt:hover { border-color:var(--accent); }
.opt.sel { border-color:var(--accent); background:#eef3ff; }
.nav { display:flex; gap:10px; margin-top:16px; }
.nav button { background:var(--panel); border:1px solid var(--line); border-radius:9px;
  padding:9px 18px; cursor:pointer; font:inherit; }
.nav button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
.nav button:disabled { opacity:.4; cursor:default; }
#start input { font:inherit; padding:9px 12px; border:1px solid var(--line);
  border-radius:9px; width:240px; }
.done { text-align:center; padding:30px 0; }
.done .big { font-size:1.4rem; font-weight:700; color:var(--ok); }
</style>
</head>
<body>
<div class="wrap">
  <h1>桌面行为模式卡 · 人工核查</h1>
  <p class="sub">两类任务共 128 题。任务 A(64 题):看 4 条同一行为模式的桌面上下文,从 4 个候选名称里选最贴切的;任务 B(64 题):4 条上下文中有 1 条来自其他模式,把它找出来。凭直觉作答即可,无对错惩罚;进度自动保存,可中途关闭浏览器。</p>

  <div id="start" class="card">
    <div class="qtitle">开始前</div>
    <p>请输入你的称呼(用于区分标注者):</p>
    <input id="annName" placeholder="如:annotator1"/>
    <div class="nav"><button class="primary" onclick="begin()">开始 / 继续</button></div>
  </div>

  <div id="quiz" style="display:none">
    <div class="progress">
      <div class="bar"><i id="barfill" style="width:0%"></i></div>
      <div class="pnum"><span id="pn"></span><span id="ptime"></span></div>
    </div>
    <div class="card" id="qcard"></div>
    <div class="nav">
      <button onclick="prev()" id="btnPrev">上一题</button>
      <button class="primary" onclick="next()" id="btnNext">下一题</button>
    </div>
  </div>

  <div id="fin" style="display:none" class="card done">
    <div class="big">全部完成,感谢!</div>
    <p>请点击下面按钮导出结果文件,发给实验负责人。</p>
    <div class="nav" style="justify-content:center">
      <button class="primary" onclick="exportJson()">导出结果 JSON</button>
    </div>
  </div>
</div>
<script>
const TASKS = __TASKS__;
const ALL = TASKS.A.map(t => ({...t, kind:"A"})).concat(TASKS.B.map(t => ({...t, kind:"B"})));
let cur = 0, ann = "", answers = {}, t0 = {};

function storeKey() { return "card_audit_" + ann; }
function save() { localStorage.setItem(storeKey(), JSON.stringify({answers, cur})); }
function begin() {
  ann = document.getElementById("annName").value.trim();
  if (!ann) { alert("请先输入称呼"); return; }
  const prev = localStorage.getItem(storeKey());
  if (prev) { const d = JSON.parse(prev); answers = d.answers || {}; cur = d.cur || 0; }
  document.getElementById("start").style.display = "none";
  document.getElementById("quiz").style.display = "block";
  render();
}
function esc(s){ return (s||"").replace(/&/g,"&amp;").replace(/</g,"&lt;"); }
function render() {
  if (cur >= ALL.length) { finish(); return; }
  const t = ALL[cur];
  t0[t.id] = Date.now();
  document.getElementById("pn").textContent =
    `第 ${cur+1} / ${ALL.length} 题 · 任务 ${t.kind}`;
  document.getElementById("barfill").style.width =
    (Object.keys(answers).length / ALL.length * 100) + "%";
  let h = "";
  if (t.kind === "A") {
    h += `<div class="qtitle">任务 A · 选出最贴切的模式名称</div>
      <div class="qhint">以下 4 条桌面上下文来自同一个行为模式:</div>`;
    h += t.contexts.map(c => `<div class="ctx">${esc(c)}</div>`).join("");
    h += `<div class="qhint" style="margin-top:12px">哪个名称最能概括它们?</div>`;
    h += t.options.map((o,i) =>
      `<button class="opt ${answers[t.id]===i+1?"sel":""}" onclick="pick(${i+1})">${i+1}. ${esc(o)}</button>`).join("");
  } else {
    h += `<div class="qtitle">任务 B · 找出不属于该组的上下文</div>
      <div class="qhint">以下 4 条上下文中,3 条来自同一个行为模式,1 条来自其他模式。点击你认为的"外来者":</div>`;
    h += t.contexts.map((c,i) =>
      `<button class="opt ${answers[t.id]===i+1?"sel":""}" onclick="pick(${i+1})"><b>${i+1}.</b>\n${esc(c)}</button>`).join("");
  }
  document.getElementById("qcard").innerHTML = h;
  document.getElementById("btnPrev").disabled = cur === 0;
  document.getElementById("btnNext").textContent =
    answers[ALL[cur].id] ? (cur === ALL.length-1 ? "完成" : "下一题") : "跳过";
}
function pick(i) {
  const t = ALL[cur];
  answers[t.id] = i;
  save(); render();
  setTimeout(next, 150);
}
function next() { if (cur < ALL.length-1) { cur++; save(); render(); } else finish(); }
function prev() { if (cur > 0) { cur--; save(); render(); } }
function finish() {
  const missing = ALL.filter(t => !answers[t.id]).length;
  if (missing > 0 && !confirm(`还有 ${missing} 题未作答,确定结束吗?`)) {
    cur = ALL.findIndex(t => !answers[t.id]); render(); return;
  }
  document.getElementById("quiz").style.display = "none";
  document.getElementById("fin").style.display = "block";
}
function exportJson() {
  const blob = new Blob([JSON.stringify({annotator:ann, ts:new Date().toISOString(),
    answers}, null, 1)], {type:"application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `card_audit_${ann}.json`;
  a.click();
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
