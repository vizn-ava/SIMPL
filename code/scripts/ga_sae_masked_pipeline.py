#!/usr/bin/env python3
"""Masks AI/LLM keywords in the history, re-embeds, and retrains SIMPL (masked-retrain control)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, EMBED_DIMENSIONS, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool, render_history, render_screen_content  # noqa: E402
from src.models.ga_sae import train_gasae  # noqa: E402

EMB_OUT = OUTPUT_ROOT / "proagent" / "sample_embeddings_masked.parquet"
CKPT_DIR = OUTPUT_ROOT / "proagent" / "ga_sae_masked"
N_PROTO, TOPK, EPOCHS = 64, 6, 300
LAPLACE_M = 5.0

_AI = re.compile(
    r"gemini|chatgpt|gpt|deepseek|kimi|copilot|claude|豆包|doubao|文心|通义|qwen|"
    r"llm|ai助手|大模型|问ai|chat\.|openai|grok|perplexity|元宝|讯飞|星火|"
    r"ChatGPT|Claude|Kimi|通义千问|文心一言",
    re.I,
)


def mask_text(t: str) -> str:
    return _AI.sub("[AI]", t or "")


def build_context_text_masked(sample: dict) -> str:
    cur = sample["current"]
    app = mask_text(str(cur.get("app_name") or "?"))
    window = mask_text(str(cur.get("window_title") or "?"))[:120]
    screen = mask_text((cur.get("event_summary") or "").strip())[:200]
    shots = render_screen_content(cur, max_shots=4, max_chars=400)
    if shots and "no screenshot" not in shots:
        screen = (screen + " | " + mask_text(shots.replace("\n", " ")))[:200]
    hist = []
    for e in sample["history"]:
        e2 = dict(e)
        if e2.get("event_type") == "llm_usage":
            e2["event_type"] = "app_usage"
            e2["app_name"] = "[AI]"
        for k in ("window_title", "event_summary", "app_name"):
            if k in e2 and isinstance(e2[k], str):
                e2[k] = mask_text(e2[k])
        hist.append(e2)
    recent = mask_text(render_history(hist)[:1500])
    text = (
        f"App: {app}\n"
        f"Window: {window}\n"
        f"Screen: {screen}\n"
        f"Recent activity:\n{recent}"
    )
    return text[:6000]


def text_hash(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def embed_all(model: str, dim: int, batch: int):
    pool = load_pool()
    rows = []
    for s in pool:
        t = build_context_text_masked(s)
        rows.append({
            "sid": s["sid"], "user": s["user"], "timestamp": s["timestamp"],
            "label": int(s["label"]), "intent": s.get("intent") or "",
            "embed_text": t, "text_hash": text_hash(t), "text_len": len(t),
        })
    df = pd.DataFrame(rows)
    cached = pd.read_parquet(EMB_OUT) if EMB_OUT.exists() else None
    if cached is not None:
        done = set(zip(cached["sid"], cached["text_hash"]))
        pending = df.loc[[(r.sid, r.text_hash) not in done for r in df.itertuples()]].reset_index(drop=True)
    else:
        pending = df
    print(f"masked embed: total={len(df)} pending={len(pending)}", flush=True)
    if pending.empty:
        return

    import httpx
    from openai import OpenAI
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    http = httpx.Client(trust_env=False, timeout=120.0)
    client = OpenAI(api_key=key, base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=http)
    texts = pending["embed_text"].tolist()
    vecs = []
    t0 = time.time()

    def checkpoint():
        part = pending.iloc[: len(vecs)].copy()
        part["embedding"] = [v.tolist() for v in vecs]
        part["embed_model"] = model
        part["embed_dim"] = dim
        merged = pd.concat([cached, part], ignore_index=True) if cached is not None else part
        merged = merged.drop_duplicates(subset=["sid"], keep="last")
        EMB_OUT.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(EMB_OUT, index=False)

    for i in range(0, len(texts), batch):
        batch_t = texts[i:i + batch]
        for attempt in range(6):
            try:
                resp = client.embeddings.create(
                    model=model, input=batch_t, encoding_format="float", dimensions=dim)
                vecs.extend(np.asarray(d.embedding, np.float32)
                            for d in sorted(resp.data, key=lambda x: x.index))
                break
            except Exception as e:
                print(f"  retry {attempt+1}: {e}", flush=True)
                time.sleep(2 ** attempt)
                if attempt == 5:
                    checkpoint()
                    raise
        if (i // batch) % 20 == 0:
            checkpoint()
            el = time.time() - t0
            done_n = len(vecs)
            print(f"  {done_n}/{len(texts)} {el:.0f}s", flush=True)
    checkpoint()
    print(f"写入 {EMB_OUT}", flush=True)


@torch.no_grad()
def encode_codes(model, X):
    model.eval()
    X_t = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    outs = []
    for i in range(0, len(X_t), 512):
        outs.append(model.encode(X_t[i:i + 512], sparsify=True).numpy())
    return np.concatenate(outs, 0)


def train_and_mine():
    from collections import Counter
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    emb = pd.read_parquet(EMB_OUT).set_index("sid")
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train_sids, test_sids = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        train_sids.extend(x["sid"] for x in ss[:k] if x["sid"] in emb.index)
        test_sids.extend(x["sid"] for x in ss[k:] if x["sid"] in emb.index)

    X_tr = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in train_sids])
    y_tr = np.array([sid2s[sid]["label"] for sid in train_sids], float)
    X_te = np.stack([np.asarray(emb.loc[sid, "embedding"], np.float32) for sid in test_sids])
    y_te = np.array([sid2s[sid]["label"] for sid in test_sids], float)

    model, meta = train_gasae(X_tr, n_proto=N_PROTO, topk=TOPK, epochs=EPOCHS,
                              batch_size=256, lr=2e-3, seed=0)
    torch.save(model.state_dict(), CKPT_DIR / "gasae.pt")
    json.dump(meta, open(CKPT_DIR / "meta.json", "w"), ensure_ascii=False, indent=2)

    W = encode_codes(model, X_tr)
    W_te = encode_codes(model, X_te)
    supp = W.sum(0) + 1e-8
    pos = (W * y_tr[:, None]).sum(0)
    pbar = float(y_tr.mean())
    p_help = (pos + LAPLACE_M * pbar) / (supp + LAPLACE_M)
    mix_te = W_te @ p_help
    acc = float(((mix_te >= 0.5).astype(int) == y_te).mean())
    print(f"masked p_mix Acc={acc:.1%} train={len(train_sids)} test={len(test_sids)}")

    texts = [str(emb.loc[sid, "embed_text"]) for sid in train_sids]
    intent_w = [Counter() for _ in range(N_PROTO)]
    for i, sid in enumerate(train_sids):
        if y_tr[i] < 0.5:
            continue
        intent = sid2s[sid].get("intent") or ""
        if not intent:
            continue
        for j in range(N_PROTO):
            if W[i, j] > 1e-6:
                intent_w[j][intent] += float(W[i, j])
    cards = []
    for j in range(N_PROTO):
        order = np.argsort(-W[:, j])
        exemplars = []
        for ii in order[:30]:
            if W[ii, j] < 1e-4:
                break
            s = sid2s[train_sids[ii]]
            if s["label"] == 1 and s.get("queries"):
                q = str(s["queries"][0])[:100]
                if q and q not in exemplars:
                    exemplars.append(q)
            if len(exemplars) >= 2:
                break
        tot = sum(intent_w[j].values()) or 1.0
        intent_dist = {k: round(v / tot, 3) for k, v in intent_w[j].most_common(5) if v / tot >= 0.10}
        cards.append({
            "proto_id": j, "support": float(supp[j]), "p_help": float(p_help[j]),
            "lift": float(p_help[j] / max(pbar, 1e-6)),
            "intent_dist": intent_dist, "exemplars": exemplars[:2],
            "name": f"masked原型{j}",
        })
    payload = {"n_proto": N_PROTO, "topk": TOPK, "base_rate": pbar,
               "n_train": len(train_sids), "cards": cards}
    json.dump(payload, open(CKPT_DIR / "pattern_cards.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump({"p_mix_acc": acc, "n_train": len(train_sids), "n_test": len(test_sids)},
              open(CKPT_DIR / "masked_results.json", "w"), indent=2)
    print(f"写入 {CKPT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-embed", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--model", default="text-embedding-v3")
    ap.add_argument("--dim", type=int, default=EMBED_DIMENSIONS)
    ap.add_argument("--batch", type=int, default=10)
    args = ap.parse_args()
    if not args.skip_embed:
        embed_all(args.model, args.dim, args.batch)
    if not args.skip_train:
        train_and_mine()


if __name__ == "__main__":
    main()
