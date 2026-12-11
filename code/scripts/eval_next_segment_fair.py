#!/usr/bin/env python3
"""Shared next-segment prediction benchmark for SAEs, dictionary learning, and raw embeddings."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from run_sae_event_pipeline import aggregate_to_segments, get_D, l2norm_rows, train_event_sae  # noqa: E402

L = 32


def cos(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-9) * (np.linalg.norm(b) + 1e-9)))


def person_order(parts, seg_local, N):
    persons = sorted(set(parts.tolist()))
    order = {}
    for p in persons:
        ids = [i for i in range(N) if parts[i] == p]
        ids.sort(key=lambda i: seg_local[i])
        order[p] = ids
    return persons, order


def eval_method(target_emb, dom_app, freq, persons, order, k_hist=3, *,
                R=None, decode=None, w=None, const_pred=None):
    if w is None:
        w = np.array([np.exp(-0.5 * (k_hist - 1 - j)) for j in range(k_hist)])
    tn = target_emb / (np.linalg.norm(target_emb, axis=1, keepdims=True) + 1e-9)
    ranks, rec10, apphit, ccos = [], [], [], []
    for p in persons:
        ids = order[p]
        start = int(len(ids) * 0.8)
        for t in range(max(k_hist, start), len(ids)):
            hist = ids[t - k_hist:t]
            tgt = ids[t]
            if const_pred is not None:
                pred = const_pred
            elif R is None:
                pred = (w[:, None] * target_emb[hist]).sum(0)
            else:
                pred = decode((w[None, :] * R[:, hist]).sum(1))
            pn = pred / (np.linalg.norm(pred) + 1e-9)
            sims = tn @ pn
            sims[hist] = -1e9
            rank = int((sims > sims[tgt]).sum()) + 1
            ranks.append(rank)
            rec10.append(1.0 if rank <= 10 else 0.0)
            nn = int(np.argmax(sims))
            apphit.append(1.0 if dom_app[nn] == dom_app[tgt] else 0.0)
            ccos.append(cos(pred - freq, target_emb[tgt] - freq))
    return {"cent_cos": round(float(np.mean(ccos)), 3),
            "med_rank": float(np.median(ranks)),
            "recall@10": round(float(np.mean(rec10)), 3),
            "app_top1": round(float(np.mean(apphit)), 3),
            "n": len(ranks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-k", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    print("[main] start, dev=", dev, flush=True)

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)  # (884,32,1024)
    N = X.shape[0]
    print("[main] X loaded", X.shape, flush=True)
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    print("[main] csv loaded", flush=True)
    parts = segs["participant"].to_numpy()
    seg_local = segs["segment_local_idx"].to_numpy()
    target_emb = X.mean(1)
    persons, order = person_order(parts, seg_local, N)

    train_ids = []
    for p in persons:
        ids = order[p]
        train_ids += ids[:int(len(ids) * 0.8)]
    train_mask = np.zeros(N, bool)
    train_mask[train_ids] = True
    freq_prior = target_emb[train_mask].mean(0)

    dom_app = segs["dominant_app"].fillna("").to_numpy()
    print(f"[*] N={N} 段, {len(persons)} 人, 测试样本≈每人后 20%; 随机 med_rank≈{N//2}", flush=True)

    results = {}

    results["persistence"] = eval_method(target_emb, dom_app, freq_prior, persons, order,
                                         w=np.array([0., 0., 1.]))
    results["emb_wavg"] = eval_method(target_emb, dom_app, freq_prior, persons, order)
    results["freq_prior"] = eval_method(target_emb, dom_app, freq_prior, persons, order,
                                        const_pred=freq_prior)

    X_flat = X.reshape(N, L * 1024)
    Xn = X_flat / np.maximum(np.linalg.norm(X_flat, axis=1, keepdims=True), 1e-8)
    svd = TruncatedSVD(n_components=883, random_state=0).fit(Xn)
    D32 = torch.load(DICT_OUTPUT_DIR / "D_global.pth", map_location="cpu", weights_only=True).numpy()
    R32 = torch.load(DICT_OUTPUT_DIR / "R_global.pth", map_location="cpu", weights_only=True).numpy()

    def dec_classic(r):
        z = (D32 @ r).reshape(1, -1)
        return svd.inverse_transform(z).reshape(L, 1024).mean(0)

    results["classic_K32"] = eval_method(target_emb, dom_app, freq_prior, persons, order,
                                         R=R32, decode=dec_classic)

    big = OUTPUT_ROOT / "sae_event_topk_K16384"
    D16384 = torch.load(big / "D_global.pth", map_location="cpu", weights_only=True).numpy()
    R16384 = torch.load(big / "R_global.pth", map_location="cpu", weights_only=True).numpy()
    results["sae_K16384"] = eval_method(target_emb, dom_app, freq_prior, persons, order,
                                        R=R16384, decode=lambda r: D16384 @ r)

    ev = l2norm_rows(X.reshape(N * L, 1024))
    model64, code64, _, _ = train_event_sae(ev, args.small_k, args.epochs, 4096, 1e-3, 0.04,
                                            method="topk", topk=4, resample_every=50, device=dev)
    R64 = aggregate_to_segments(code64, N)
    D64 = get_D(model64).detach().cpu().numpy()
    results[f"sae_K{args.small_k}"] = eval_method(target_emb, dom_app, freq_prior, persons, order,
                                                  R=R64, decode=lambda r: D64 @ r)

    print("\n" + "=" * 72)
    print(f"下一段预测 · 有区分度指标（{results['persistence']['n']} 测试样本，随机 med_rank≈{N//2}）")
    print("=" * 72)
    print(f"  {'方法':<14}{'cent_cos↑':>11}{'med_rank↓':>11}{'recall@10↑':>12}{'app_top1↑':>11}")
    for name, m in results.items():
        print(f"  {name:<14}{m['cent_cos']:>11.3f}{m['med_rank']:>11.0f}{m['recall@10']:>12.3f}{m['app_top1']:>11.3f}")

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    (out / "next_segment_fair.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out}")


if __name__ == "__main__":
    main()
