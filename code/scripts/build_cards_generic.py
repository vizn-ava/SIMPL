#!/usr/bin/env python3
"""Builds prototype cards from a SIMPL or TopK-SAE checkpoint, optionally excluding one user for LOUO.

Usage:
    python scripts/build_cards_generic.py --model-kind topk       --ckpt outputs/proagent/ga_sae_method_ablation/ckpts/TopK_SAE.pt       --out-dir outputs/proagent/arch_topk
    python scripts/build_cards_generic.py --out-dir outputs/proagent/ga_sae_louo_u2       --exclude-user P12"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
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
from src.models.gated_sae import TopKSAE  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
LAPLACE_M = 5.0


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
def encode(model, X, kind: str, in_scale: float = 1.0, zoo_topk: int = 0):
    model.eval()
    if kind in ("relu", "gated", "jump", "batchtopk"):
        from src.models.zoo_sae import encode_zoo
        return encode_zoo(model, kind, X, in_scale=in_scale, topk=zoo_topk)
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        xb = X_t[i:i + 512]
        if kind == "topk":
            code = model.encode_topk(xb).clamp_min(0)
            w = code / code.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            outs.append(w.numpy())
        else:
            outs.append(model.encode(xb, sparsify=True).numpy())
    return np.concatenate(outs, 0)


def name_proto(client, contexts, j):
    joined = "\n---\n".join(c[:400] for c in contexts[:6])
    prompt = (
        "下面是同一行为原型下码权最高的若干用户上下文片段。"
        "请用一句不超过25字的中文概括该原型的行为模式，"
        "聚焦任务类型与应用场景，不要出现具体人名/公司名/文件名。\n"
        "只输出这一句描述，不要编号或解释。\n\n" + joined
    )
    import time
    for attempt in range(6):
        try:
            r = client.chat.completions.create(
                model="qwen3-8b",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=60, temperature=0.0,
                extra_body={"enable_thinking": False},
            )
            text = (r.choices[0].message.content or "").strip().split("\n")[0]
            return text[:40] or f"原型{j}"
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                time.sleep(3 * (attempt + 1))
                continue
            print(f"  name fail #{j}: {e}", flush=True)
            return f"原型{j}"
    return f"原型{j}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", default="gasae",
                    choices=["gasae", "topk", "relu", "gated", "jump", "batchtopk"])
    ap.add_argument("--ckpt", default="", help="模型权重;默认在 out-dir 找 gasae*.pt / topk_sae.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--exclude-user", default="", help="LOUO 排除用户(留空=time7030 前70%%)")
    ap.add_argument("--n-proto", type=int, default=64)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--in-scale", type=float, default=1.0,
                    help="zoo 家族的输入缩放(relu/jump 训练用 32)")
    ap.add_argument("--zoo-topk", type=int, default=0,
                    help="zoo 家族推理 top-k(0=不加;batchtopk 用 6)")
    ap.add_argument("--skip-llm-name", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "meta.json"
    meta = json.load(open(meta_path, encoding="utf-8")) if meta_path.exists() else {
        "n_proto": args.n_proto, "topk": args.topk}
    meta["model_kind"] = args.model_kind
    if args.exclude_user:
        meta["louo_user"] = args.exclude_user

    ckpt = Path(args.ckpt) if args.ckpt else None
    if ckpt is None:
        if args.model_kind == "topk":
            pats = ("topk_sae.pt", "TopK_SAE.pt")
        elif args.model_kind == "gasae":
            pats = ("gasae.pt", "gasae_official.pt")
        else:
            pats = (f"{args.model_kind}_sae.pt",)
        for p in pats:
            if (out_dir / p).exists():
                ckpt = out_dir / p
                break
        if ckpt is None:
            raise FileNotFoundError(f"no ckpt in {out_dir}")
    if args.model_kind == "topk":
        model = TopKSAE(1024, meta["n_proto"], topk=meta["topk"])
        target = out_dir / "topk_sae.pt"
    elif args.model_kind == "gasae":
        model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
        target = out_dir / "gasae.pt"
    else:
        from src.models.zoo_sae import load_zoo_model
        model = load_zoo_model(args.model_kind, meta["n_proto"], ckpt)
        meta["in_scale"] = args.in_scale
        meta["topk"] = args.zoo_topk
        target = out_dir / f"{args.model_kind}_sae.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if args.model_kind in ("gasae", "topk"):
        model.load_state_dict(state)
    if ckpt.resolve() != target.resolve():
        torch.save(state, target)

    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    if args.exclude_user:
        train_s = [s for s in pool if s["user"] != args.exclude_user]
    else:
        by_user = {}
        for s in pool:
            by_user.setdefault(s["user"], []).append(s)
        train_s = []
        for ss in by_user.values():
            ss = sorted(ss, key=lambda x: x["timestamp"])
            train_s.extend(ss[:int(len(ss) * 0.7)])
    train_sids = [s["sid"] for s in train_s if s["sid"] in emb.index]
    print(f"kind={args.model_kind} exclude={args.exclude_user or '-'} train={len(train_sids)}")

    X_tr = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in train_sids])
    y_tr = np.array([sid2s[sid]["label"] for sid in train_sids], float)
    texts = [str(emb.loc[sid, "embed_text"]) for sid in train_sids]

    W = encode(model, X_tr, args.model_kind,
               in_scale=args.in_scale, zoo_topk=args.zoo_topk)
    n_proto = int(meta["n_proto"])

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
        intent_dist = {k: round(v / tot, 3) for k, v in intent_w[j].most_common(5)
                       if v / tot >= 0.10}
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

    n_alive = sum(1 for c in cards if c["support"] > 1e-3 * len(train_sids) * 0 + 1e-6 and c["top_contexts"])
    usable = [c for c in cards if c["top_contexts"]]
    print(f"protos with contexts: {len(usable)}/{n_proto}")

    if args.skip_llm_name:
        for c in cards:
            c["name"] = f"原型{c['proto_id']}"
    else:
        from openai import OpenAI
        client = OpenAI(api_key=load_env_key(),
                        base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                        http_client=httpx.Client(trust_env=False, timeout=60))
        for i, c in enumerate(cards):
            if not c["top_contexts"]:
                c["name"] = f"原型{c['proto_id']}(未使用)"
                continue
            c["name"] = name_proto(client, c["top_contexts"], c["proto_id"])
            if (i + 1) % 16 == 0 or i == 0 or (i + 1) == n_proto:
                print(f"  [{i+1}/{n_proto}] #{c['proto_id']} lift={c['lift']:.2f} | {c['name']}", flush=True)

    for c in cards:
        c["top_contexts_preview"] = [t[:180] for t in c.pop("top_contexts")[:2]]

    def slim(c):
        return {k: c[k] for k in
                ("proto_id", "name", "p_help", "lift", "support", "intent_dist", "exemplars")}

    payload = {
        "n_proto": n_proto,
        "topk": int(meta["topk"]),
        "base_rate": pbar,
        "n_train": len(train_sids),
        "model_kind": args.model_kind,
        "louo_user": args.exclude_user or None,
        "cards": cards,
        "top_help": [slim(c) for c in sorted(cards, key=lambda c: -c["p_help"])[:10]],
        "top_suppress": [slim(c) for c in sorted(cards, key=lambda c: c["p_help"])[:10]],
    }
    json.dump(payload, open(out_dir / "pattern_cards.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"写入 {out_dir}/pattern_cards.json + meta.json")


if __name__ == "__main__":
    main()
