#!/usr/bin/env python3
"""Mines prototype cards from a SIMPL checkpoint and names them with an LLM."""
from __future__ import annotations

import io
import json
import os
import sys
from collections import Counter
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
from src.models.ga_sae import GASAE  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
CKPT = OUTPUT_ROOT / "proagent" / "ga_sae_official" / "gasae_official.pt"
META = OUTPUT_ROOT / "proagent" / "ga_sae_official" / "meta.json"
OUT = OUTPUT_ROOT / "proagent" / "ga_sae_official" / "pattern_cards.json"
N_PROTO, TOPK, LAPLACE_M = 64, 6, 5.0


def split_70_30(pool):
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train, test = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        train.extend(ss[:k])
        test.extend(ss[k:])
    return train, test


def split_louo(pool):
    split = json.load(open(OUTPUT_ROOT / "proagent" / "split_b2.json", encoding="utf-8"))
    test_user = split["test_user"]["old"]
    train = [s for s in pool if s["user"] != test_user]
    test = [s for s in pool if s["user"] == test_user]
    return train, test


@torch.no_grad()
def encode(model, X):
    model.eval()
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        outs.append(model.encode(X_t[i:i + 512], sparsify=True).numpy())
    return np.concatenate(outs, 0)


def name_proto(client, contexts: list[str], j: int) -> str:
    joined = "\n---\n".join(c[:400] for c in contexts[:6])
    prompt = (
        "下面是同一行为原型下码权最高的若干用户上下文片段。"
        "请用一句不超过25字的中文概括该原型的行为模式，"
        "聚焦任务类型与应用场景，不要出现具体人名/公司名/文件名。\n"
        "只输出这一句描述，不要编号或解释。\n\n" + joined
    )
    try:
        r = client.chat.completions.create(
            model="qwen3-8b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
            temperature=0.0,
            extra_body={"enable_thinking": False},
        )
        text = (r.choices[0].message.content or "").strip().split("\n")[0]
        return text[:40] or f"原型{j}"
    except Exception as e:
        print(f"  name fail #{j}: {e}", flush=True)
        return f"原型{j}"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=str(OUTPUT_ROOT / "proagent" / "ga_sae_official"))
    ap.add_argument("--emb", default=str(EMB))
    ap.add_argument("--split", default="time7030", choices=["time7030", "louo"])
    ap.add_argument("--skip-llm-name", action="store_true")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    emb_path = Path(args.emb)
    meta = json.load(open(ckpt_dir / "meta.json", encoding="utf-8"))
    ckpt_file = None
    for preferred in ("gasae.pt", "gasae_official.pt"):
        if (ckpt_dir / preferred).exists():
            ckpt_file = ckpt_dir / preferred
            break
    if ckpt_file is None:
        ckpt_file = next(ckpt_dir.glob("gasae*.pt"))
    out_path = ckpt_dir / "pattern_cards.json"

    emb = pd.read_parquet(emb_path).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    train_s, _ = (split_louo if args.split == "louo" else split_70_30)(pool)
    train_sids = [s["sid"] for s in train_s if s["sid"] in emb.index]

    X_tr = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in train_sids])
    y_tr = np.array([sid2s[sid]["label"] for sid in train_sids], float)
    texts = [str(emb.loc[sid, "embed_text"]) for sid in train_sids]

    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(torch.load(ckpt_file, map_location="cpu", weights_only=True))
    W = encode(model, X_tr)  # (N, K)
    n_proto = int(meta["n_proto"])
    topk = int(meta.get("topk", TOPK))

    supp = W.sum(0)
    pos = (W * y_tr[:, None]).sum(0)
    pbar = float(y_tr.mean())
    p_help = (pos + LAPLACE_M * pbar) / (supp + LAPLACE_M)

    intent_w = [Counter() for _ in range(n_proto)]
    for i, sid in enumerate(train_sids):
        if y_tr[i] < 0.5:
            continue
        intent = sid2s[sid].get("intent") or ""
        if not intent:
            continue
        for j in range(n_proto):
            if W[i, j] > 1e-6:
                intent_w[j][intent] += float(W[i, j])

    cards = []
    for j in range(n_proto):
        order = np.argsort(-W[:, j])
        top_ctx, exemplars = [], []
        for ii in order[:30]:
            if W[ii, j] < 1e-4:
                break
            top_ctx.append(texts[ii])
            s = sid2s[train_sids[ii]]
            if s["label"] == 1 and s.get("queries"):
                q = str(s["queries"][0])[:100]
                if q and q not in exemplars:
                    exemplars.append(q)
            if len(top_ctx) >= 6 and len(exemplars) >= 2:
                break
        tot = sum(intent_w[j].values()) or 1.0
        intent_dist = {
            k: round(v / tot, 3)
            for k, v in intent_w[j].most_common(5)
            if v / tot >= 0.10
        }
        cards.append({
            "proto_id": j,
            "support": float(supp[j]),
            "p_help": float(p_help[j]),
            "lift": float(p_help[j] / max(pbar, 1e-6)),
            "intent_dist": intent_dist,
            "exemplars": exemplars[:2],
            "top_contexts": top_ctx[:6],
            "name": "",
        })

    cards_sorted = sorted(cards, key=lambda c: -abs(c["lift"] - 1) * np.log1p(c["support"]))

    if args.skip_llm_name:
        for c in cards_sorted:
            c["name"] = f"原型{c['proto_id']}"
    else:
        key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not key:
            raise EnvironmentError("需要 DASHSCOPE_API_KEY")
        from openai import OpenAI
        client = OpenAI(
            api_key=key,
            base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
            http_client=httpx.Client(trust_env=False, timeout=60),
        )

        print(f"命名 {n_proto} 个原型（优先高 lift）...", flush=True)
        for i, c in enumerate(cards_sorted):
            c["name"] = name_proto(client, c["top_contexts"], c["proto_id"])
            if (i + 1) % 8 == 0 or i == 0 or (i + 1) == n_proto:
                print(f"  [{i+1}/{n_proto}] #{c['proto_id']} p_help={c['p_help']:.2f} "
                      f"lift={c['lift']:.2f} | {c['name']}", flush=True)

    cards = sorted(cards_sorted, key=lambda c: c["proto_id"])
    for c in cards:
        c["top_contexts_preview"] = [t[:180] for t in c.pop("top_contexts")[:2]]

    payload = {
        "n_proto": n_proto,
        "topk": topk,
        "base_rate": pbar,
        "n_train": len(train_sids),
        "cards": cards,
        "top_help": sorted(cards, key=lambda c: -c["p_help"])[:10],
        "top_suppress": sorted(cards, key=lambda c: c["p_help"])[:10],
    }
    def slim(c):
        return {k: c[k] for k in
                ("proto_id", "name", "p_help", "lift", "support", "intent_dist", "exemplars")}
    payload["top_help"] = [slim(c) for c in sorted(cards, key=lambda c: -c["p_help"])[:10]]
    payload["top_suppress"] = [slim(c) for c in sorted(cards, key=lambda c: c["p_help"])[:10]]

    json.dump(payload, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n写入 {out_path}")
    print("\n=== 高求助原型 TOP8 ===")
    for c in payload["top_help"][:8]:
        intents = ", ".join(f"{k}{v:.0%}" for k, v in list(c["intent_dist"].items())[:3])
        print(f"  #{c['proto_id']:<2} lift={c['lift']:.2f} p={c['p_help']:.2f} | {c['name']}")
        if intents:
            print(f"       intents: {intents}")
    print("\n=== 低求助/抑制原型 TOP8 ===")
    for c in payload["top_suppress"][:8]:
        print(f"  #{c['proto_id']:<2} lift={c['lift']:.2f} p={c['p_help']:.2f} | {c['name']}")


if __name__ == "__main__":
    main()
