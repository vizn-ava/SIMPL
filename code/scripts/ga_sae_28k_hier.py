#!/usr/bin/env python3
"""Raw-stream hierarchy: K=256 fine prototypes and K=16 themes with LLM naming; writes hierarchy.json."""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from collections import Counter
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

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402

EMB28 = OUTPUT_ROOT / "proagent" / "emb28k_raw.parquet"
EMB6K = OUTPUT_ROOT / "proagent" / "emb6000_reduced.parquet"
OUT = OUTPUT_ROOT / "proagent" / "ga_sae_28k"
CKPT256 = OUT / "gasae_28k_k256.pt"
CKPT16 = OUT / "gasae_28k_k16.pt"
DATA_JSON = OUT / "hier_data.json"
NAMES_CKPT = OUT / "names_ckpt.json"
FINAL_JSON = OUT / "hierarchy.json"
LAPLACE_M, SEED, EPOCHS = 5.0, 0, 300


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
    tr_sids, te_sids = [], []
    for u, ss in by.items():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        tr_sids += [x["sid"] for x in ss[:k]]
        te_sids += [x["sid"] for x in ss[k:]]
        if k < len(ss):
            cutoffs[u] = ss[k]["timestamp"]
    mask = [(cutoffs.get(r.user) is None or str(r.timestamp) < str(cutoffs[r.user]))
            for r in e28.itertuples()]
    e28f = e28.loc[mask].reset_index(drop=True)
    return e28f, pool, tr_sids


def get_field(text: str, prefix: str) -> str:
    for line in text.split("\n"):
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def stage_train(X28, device):
    if CKPT256.exists() and CKPT16.exists():
        print("[1/3] ckpts 已存在,跳过训练")
        m256 = GASAE(1024, 256, topk=6)
        m256.load_state_dict(torch.load(CKPT256, map_location="cpu", weights_only=True))
        m16 = GASAE(1024, 16, topk=3)
        m16.load_state_dict(torch.load(CKPT16, map_location="cpu", weights_only=True))
        return m256, m16
    print("[1/3] 训练 K=256 + K=16 ...")
    m256, meta256 = train_gasae(X28, n_proto=256, topk=6, epochs=EPOCHS,
                                batch_size=256, lr=2e-3, seed=SEED, device=device)
    m16, meta16 = train_gasae(X28, n_proto=16, topk=3, epochs=EPOCHS,
                              batch_size=256, lr=2e-3, seed=SEED, device=device)
    torch.save(m256.state_dict(), CKPT256)
    torch.save(m16.state_dict(), CKPT16)
    json.dump({"k256": {"n_proto": 256, "topk": 6, "final": meta256["final"]},
               "k16": {"n_proto": 16, "topk": 3, "final": meta16["final"]},
               "epochs": EPOCHS, "seed": SEED},
              open(OUT / "hier_meta.json", "w", encoding="utf-8"), indent=1, default=float)
    return m256, m16


def stage_data(m256, m16, e28f, pool, tr_sids):
    if DATA_JSON.exists():
        print("[2/3] hier_data.json 已存在,跳过构建")
        return json.load(open(DATA_JSON, encoding="utf-8"))
    print("[2/3] 构建层次数据 ...")
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    texts = e28f["embed_text"].tolist()
    users28 = e28f["user"].tolist()
    W = encode(m256, X28)                     # (N, 256)
    usage = W.mean(0)

    with torch.no_grad():
        atoms = F.normalize(m256.D.detach().cpu().T, dim=1)   # (256, 1024)
        Wpar = m16.encode(atoms, sparsify=True).numpy()        # (256, 16)
    parent = Wpar.argmax(1)
    par_w = Wpar.max(1)

    e6k = pd.read_parquet(EMB6K).set_index("sid")
    sid2 = {s["sid"]: s for s in pool}
    tr = [s for s in tr_sids if s in e6k.index]
    Xb = np.stack([np.asarray(e6k.loc[s, "embedding"], np.float32) for s in tr])
    yb = np.array([sid2[s]["label"] for s in tr], float)
    Wb = encode(m256, Xb)
    pbar = float(yb.mean())
    p_help = ((Wb * yb[:, None]).sum(0) + LAPLACE_M * pbar) / (Wb.sum(0) + LAPLACE_M)

    fine = []
    for j in range(256):
        order = np.argsort(-W[:, j])
        ctxs, wins, seen = [], [], set()
        apps, ucnt = Counter(), Counter()
        for ii in order[:200]:
            if W[ii, j] < 1e-4:
                break
            apps[get_field(texts[ii], "App:")] += 1
            ucnt[users28[ii]] += 1
            wtitle = get_field(texts[ii], "Window:")[:70]
            if wtitle not in seen and len(ctxs) < 6:
                seen.add(wtitle)
                ctxs.append(texts[ii][:400])
                wins.append(wtitle)
        fine.append({
            "id": j, "usage": float(usage[j]),
            "parent": int(parent[j]), "parent_w": float(par_w[j]),
            "p_help": float(p_help[j]), "lift": float(p_help[j] / max(pbar, 1e-6)),
            "top_apps": [a for a, _ in apps.most_common(3) if a],
            "n_users": len(ucnt),
            "top_windows": wins[:4],
            "name_ctx": ctxs,
            "name": "",
        })

    W16 = encode(m16, X28)
    theme_usage = W16.mean(0)
    themes = []
    for c in range(16):
        kids = sorted([f["id"] for f in fine if f["parent"] == c],
                      key=lambda j: -fine[j]["usage"])
        order = np.argsort(-W16[:, c])[:6]
        themes.append({
            "id": c, "usage": float(theme_usage[c]), "children": kids,
            "name_ctx": [texts[i][:400] for i in order],
            "name": "",
        })
    data = {"n_events": len(e28f), "base_rate": pbar,
            "fine": fine, "themes": themes}
    json.dump(data, open(DATA_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return data


def llm_call(client, prompt, fallback):
    for attempt in range(8):
        try:
            r = client.chat.completions.create(
                model="qwen3-8b",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=60, temperature=0.0,
                extra_body={"enable_thinking": False},
            )
            text = (r.choices[0].message.content or "").strip().split("\n")[0]
            return text[:40] or fallback
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                time.sleep(4 * (attempt + 1))
                continue
            print(f"  name fail {fallback}: {e}", flush=True)
            return fallback
    return fallback


def stage_name(data):
    names = json.load(open(NAMES_CKPT, encoding="utf-8")) if NAMES_CKPT.exists() else {}
    from openai import OpenAI
    client = OpenAI(api_key=load_env_key(),
                    base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=60))

    def fine_prompt(card):
        joined = "\n---\n".join(c[:400] for c in card["name_ctx"][:6])
        return ("下面是同一行为原型下码权最高的若干用户上下文片段。"
                "请用一句不超过25字的中文概括该原型的行为模式，"
                "聚焦任务类型与应用场景，不要出现具体人名/公司名/文件名。\n"
                "只输出这一句描述，不要编号或解释。\n\n" + joined)

    todo = [f for f in data["fine"] if f"f{f['id']}" not in names]
    print(f"[3/3] 命名细原型: 剩余 {len(todo)}/256")

    def work(card):
        key = f"f{card['id']}"
        names[key] = llm_call(client, fine_prompt(card), f"原型{card['id']}")
        if len(names) % 20 == 0:
            json.dump(names, open(NAMES_CKPT, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  progress {len(names)} | #{card['id']} {names[key]}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(work, todo))
    json.dump(names, open(NAMES_CKPT, "w", encoding="utf-8"), ensure_ascii=False)

    for t in data["themes"]:
        key = f"t{t['id']}"
        if key in names:
            continue
        kid_names = [names.get(f"f{j}", "") for j in t["children"][:10]]
        prompt = ("下面是同一主题簇下的若干细粒度行为原型名称,以及该主题下典型的用户上下文。"
                  "请用一个不超过12字的中文短语概括这一主题(如\"AI辅助编程\"\"文档写作\"),"
                  "只输出短语本身。\n\n原型名称:\n" +
                  "\n".join(f"- {n}" for n in kid_names if n) +
                  "\n\n典型上下文:\n" + "\n---\n".join(c[:300] for c in t["name_ctx"][:4]))
        names[key] = llm_call(client, prompt, f"主题{t['id']}")
        json.dump(names, open(NAMES_CKPT, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"  主题#{t['id']} ({len(t['children'])} 子): {names[key]}", flush=True)

    for f in data["fine"]:
        f["name"] = names.get(f"f{f['id']}", f"原型{f['id']}")
        f.pop("name_ctx", None)
    for t in data["themes"]:
        t["name"] = names.get(f"t{t['id']}", f"主题{t['id']}")
        t["name_ctx"] = [c[:200] for c in t["name_ctx"][:2]]
    json.dump(data, open(FINAL_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"写入 {FINAL_JSON}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    e28f, pool, tr_sids = load_28k_filtered()
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    print(f"28k filtered {len(e28f)}  device={device}")
    m256, m16 = stage_train(X28, device)
    data = stage_data(m256, m16, e28f, pool, tr_sids)
    stage_name(data)
    print("HIER_DONE")


if __name__ == "__main__":
    main()
