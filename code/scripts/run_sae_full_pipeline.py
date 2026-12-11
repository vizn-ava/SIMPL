#!/usr/bin/env python3
"""Full event-level SAE pipeline: training, atom labeling, next-segment prediction, and comparison with the classical dictionary.

Usage:
    python scripts/run_sae_full_pipeline.py --k 16384 --device cuda --llm-top 40"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import DASHSCOPE_BASE_URL, DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from run_sae_event_pipeline import (  # noqa: E402
    aggregate_to_segments,
    l2norm_rows,
    train_event_sae,
)
from src.load_events import load_all_events  # noqa: E402

L = 32


def load_events_and_meta():
    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)  # (884,32,1024)
    n_seg = X.shape[0]
    ev = X.reshape(n_seg * L, 1024)
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    parts_seg = segs["participant"].to_numpy()
    seg_local = segs["segment_local_idx"].to_numpy()

    events = load_all_events()
    key2meta = events.set_index("event_key")[
        ["app_name", "is_llm_event", "event_summary"]
    ].to_dict("index")

    ev_app, ev_llm, ev_sum = [], [], []
    for seg_id in range(n_seg):
        keys = json.loads(segs.iloc[seg_id]["event_keys"])
        for pos in range(L):
            k = keys[pos] if pos < len(keys) else None
            m = key2meta.get(k, {})
            ev_app.append((m.get("app_name", "") or ""))
            ev_llm.append(1.0 if m.get("is_llm_event", False) else 0.0)
            ev_sum.append((m.get("event_summary", "") or ""))
    return (ev, np.array(ev_app), np.array(ev_llm, dtype=np.float32),
            np.array(ev_sum, dtype=object), parts_seg, seg_local, n_seg)


_STOP = set("的 了 在 和 与 是 把 对 做 我 你 他 中 上 下 个 及 或".split())


def _keywords(summaries, topn=6):
    cnt = Counter()
    for s in summaries:
        for tok in re.findall(r"[\u4e00-\u9fa5A-Za-z]{2,}", str(s)):
            if tok not in _STOP:
                cnt[tok] += 1
    return [w for w, _ in cnt.most_common(topn)]


def auto_label_atoms(code_ev, ev_app, ev_llm, ev_sum, R_seg,
                    top_events=30, max_atoms=200):
    K = R_seg.shape[0]
    seg_active = np.zeros(K)
    top5 = np.argsort(-R_seg, axis=0)[:5, :]
    for n in range(R_seg.shape[1]):
        seg_active[top5[:, n]] += 1
    order = np.argsort(-seg_active)
    rows = []
    for k in order[:max_atoms]:
        k = int(k)
        if seg_active[k] == 0:
            continue
        ev_idx = np.argsort(-code_ev[:, k])[:top_events]
        apps = [a for a in ev_app[ev_idx] if a]
        app_top = Counter(apps).most_common(3)
        rows.append({
            "atom_id": k,
            "seg_freq": int(seg_active[k]),
            "top_apps": "|".join(f"{a}({c})" for a, c in app_top),
            "llm_ratio": round(float(ev_llm[ev_idx].mean()), 3),
            "keywords": "|".join(_keywords(ev_sum[ev_idx])),
            "example": str(ev_sum[ev_idx[0]])[:70],
        })
    return pd.DataFrame(rows)


def llm_label_atoms(auto_df, code_ev, ev_sum, top_events=12, n_atoms=40,
                    model="qwen-plus"):
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key or n_atoms <= 0:
        return {}
    try:
        from openai import OpenAI
    except ImportError:
        return {}
    from concurrent.futures import ThreadPoolExecutor, as_completed

    client = OpenAI(api_key=key, base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL))
    sub_ids = [int(x) for x in auto_df.head(n_atoms)["atom_id"].tolist()]

    def one(k):
        ev_idx = np.argsort(-code_ev[:, k])[:top_events]
        evid = [str(ev_sum[i])[:120] for i in ev_idx]
        prompt = (
            "以下事件都强激活同一个『行为基元』，请归纳它代表什么行为，"
            '只输出JSON：{"label_zh":"≤10字","description":"一句话"}\n事件：'
            + json.dumps(evid, ensure_ascii=False)[:3000]
        )
        try:
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0.2, max_tokens=150)
            t = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", t, re.DOTALL)
            d = json.loads(m.group()) if m else {}
            return k, d.get("label_zh", ""), d.get("description", "")
        except Exception as e:
            return k, "", f"err:{e}"

    out = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(one, k): k for k in sub_ids}
        for f in as_completed(futs):
            k, lab, desc = f.result()
            out[k] = (lab, desc)
    return out


def predict_next_segment(R, parts_seg, seg_local, k_hist=3):
    K, N = R.shape
    dominant = R.argmax(axis=0)
    persons = sorted(set(parts_seg.tolist()))
    order_idx = {}
    for p in persons:
        ids = [i for i in range(N) if parts_seg[i] == p]
        ids.sort(key=lambda i: seg_local[i])
        order_idx[p] = ids

    trans = {}
    for p in persons:
        ids = order_idx[p]
        for a, b in zip(ids[:-1], ids[1:]):
            trans.setdefault(dominant[a], Counter())[dominant[b]] += 1

    res = {m: {"top1": [], "top3": [], "rcos": []}
           for m in ["persistence", "moving_avg", "markov", "dict_weighted"]}
    w = np.array([np.exp(-0.5 * (k_hist - 1 - j)) for j in range(k_hist)])
    for p in persons:
        ids = order_idx[p]
        if len(ids) <= k_hist:
            continue
        for t in range(k_hist, len(ids)):
            hist = ids[t - k_hist:t]
            tgt = ids[t]
            ytrue = R[:, tgt]
            ydom = int(dominant[tgt])
            mk = np.zeros(K)
            last = int(dominant[hist[-1]])
            if last in trans:
                for b, c in trans[last].items():
                    mk[b] = c
                s = mk.sum()
                if s > 0:
                    mk = mk / s
            preds = {
                "persistence": R[:, hist[-1]],
                "moving_avg": R[:, hist].mean(1),
                "markov": mk,
                "dict_weighted": (w[None, :] * R[:, hist]).sum(1),
            }
            for m, pr in preds.items():
                res[m]["top1"].append(int(pr.argmax() == ydom))
                res[m]["top3"].append(int(ydom in pr.argsort()[-3:]))
                denom = (np.linalg.norm(pr) + 1e-9) * (np.linalg.norm(ytrue) + 1e-9)
                res[m]["rcos"].append(float(np.dot(pr, ytrue) / denom))
    summ = {m: {kk: round(float(np.mean(v)), 3) if v else 0.0 for kk, v in d.items()}
            for m, d in res.items()}
    summ["_n_samples"] = len(res["persistence"]["top1"])
    summ["_K"] = int(K)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=16384)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--llm-top", type=int, default=40, help="LLM 精标原子数, 0=不用 LLM")
    ap.add_argument("--label-atoms", type=int, default=200, help="自动标注原子数(按频次)")
    args = ap.parse_args()

    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    out = OUTPUT_ROOT / f"sae_full_K{args.k}"
    out.mkdir(parents=True, exist_ok=True)

    print("[1/4] 载入事件 + 每事件元数据 ...", flush=True)
    ev, ev_app, ev_llm, ev_sum, parts_seg, seg_local, n_seg = load_events_and_meta()
    ev = l2norm_rows(ev)
    print(f"      事件 {ev.shape}，段 {n_seg}", flush=True)

    print(f"[2/4] 训练事件级 TopK SAE K={args.k} on {dev} ...", flush=True)
    model, code_ev, rel, act = train_event_sae(
        ev, args.k, args.epochs, 4096, 1e-3, 0.04,
        method="topk", topk=args.topk, resample_every=50, device=dev)
    R_seg = aggregate_to_segments(code_ev, n_seg)
    print(f"      事件重构 rel_err={rel:.4f}", flush=True)

    print("[3/4] 事件级原子标注（自动 + LLM）...", flush=True)
    auto_df = auto_label_atoms(code_ev, ev_app, ev_llm, ev_sum, R_seg,
                               max_atoms=args.label_atoms)
    if args.llm_top > 0:
        llm = llm_label_atoms(auto_df, code_ev, ev_sum, n_atoms=args.llm_top)
        auto_df["llm_label"] = auto_df["atom_id"].map(lambda k: llm.get(int(k), ("", ""))[0])
        auto_df["llm_desc"] = auto_df["atom_id"].map(lambda k: llm.get(int(k), ("", ""))[1])
    auto_df.to_csv(out / "atom_labels_event.csv", index=False, encoding="utf-8-sig")
    print(f"      标注 {len(auto_df)} 原子 -> {out / 'atom_labels_event.csv'}", flush=True)

    print("[4/4] 段级下一段预测：SAE vs 经典字典 ...", flush=True)
    sae_pred = predict_next_segment(R_seg, parts_seg, seg_local)
    Rc = torch.load(DICT_OUTPUT_DIR / "R_global.pth", map_location="cpu",
                    weights_only=True).numpy()
    cls_pred = predict_next_segment(Rc, parts_seg, seg_local)
    compare = {f"SAE_K{args.k}": sae_pred, f"Classic_K{Rc.shape[0]}": cls_pred}
    (out / "predict_compare.json").write_text(
        json.dumps(compare, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 64)
    print("下一段预测对比（top1 / top3 / rcos，历史窗 k=3）")
    print("=" * 64)
    for name, pr in compare.items():
        print(f"\n[{name}]  样本={pr['_n_samples']}  K={pr['_K']}  随机top1≈{1/pr['_K']:.4f}")
        for m in ["persistence", "moving_avg", "markov", "dict_weighted"]:
            d = pr[m]
            print(f"  {m:14s} top1={d['top1']:.3f}  top3={d['top3']:.3f}  rcos={d['rcos']:.3f}")

    print("\n事件级原子标注示例（按使用频次 top-12）：")
    cols = ["atom_id", "seg_freq", "top_apps", "llm_ratio", "keywords"]
    if args.llm_top > 0:
        cols.append("llm_label")
    with pd.option_context("display.max_colwidth", 28, "display.width", 200):
        print(auto_df[cols].head(12).to_string(index=False))
    print(f"\n[OK] 产物 -> {out}")


if __name__ == "__main__":
    main()
