#!/usr/bin/env python3
"""Event-level SAE pattern mining and comparison with dictionary learning (reconstruction and next-segment prediction).

Usage:
    python scripts/run_sae_mine_and_compare.py --device cuda"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from run_sae_event_pipeline import (  # noqa: E402
    aggregate_to_segments,
    get_D,
    l2norm_rows,
    train_event_sae,
)
from src.load_events import load_all_events  # noqa: E402

L = 32


def cos_rows(A, B):
    an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return (an * bn).sum(1)


def load_meta():
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    parts = segs["participant"].to_numpy()
    seg_local = segs["segment_local_idx"].to_numpy()
    events = load_all_events()
    key2 = events.set_index("event_key")[["app_name", "event_summary"]].to_dict("index")
    ev_app, ev_sum = [], []
    for sid in range(len(segs)):
        keys = json.loads(segs.iloc[sid]["event_keys"])
        for pos in range(L):
            m = key2.get(keys[pos] if pos < len(keys) else None, {})
            ev_app.append((m.get("app_name", "") or ""))
            ev_sum.append((m.get("event_summary", "") or ""))
    return parts, seg_local, np.array(ev_app), np.array(ev_sum, dtype=object)


def auto_atom_label(code_ev, ev_app, atom_id, top_events=30):
    ev_idx = np.argsort(-code_ev[:, atom_id])[:top_events]
    apps = [a for a in ev_app[ev_idx] if a]
    if not apps:
        return f"#{atom_id}"
    top_app = Counter(apps).most_common(1)[0][0]
    short = top_app.replace(".exe", "").replace(".EXE", "")
    return f"#{atom_id}:{short}"


def mine_patterns(R, parts, seg_local, labels, topk=5, min_count=8, min_persons=4):
    K, N = R.shape
    seg_top = [np.argsort(-R[:, n])[:topk].tolist() for n in range(N)]

    coact = Counter()
    coact_p = defaultdict(set)
    for n in range(N):
        a_ = seg_top[n]
        for i in range(len(a_)):
            for j in range(i + 1, len(a_)):
                a, b = sorted((int(a_[i]), int(a_[j])))
                coact[(a, b)] += 1
                coact_p[(a, b)].add(parts[n])
    coact_rows = [(a, b, c, len(coact_p[(a, b)])) for (a, b), c in coact.items()
                  if c >= min_count and len(coact_p[(a, b)]) >= min_persons]
    coact_rows.sort(key=lambda x: (-x[3], -x[2]))

    persons = sorted(set(parts.tolist()))
    seq = Counter()
    seq_p = defaultdict(set)
    for p in persons:
        ids = [i for i in range(N) if parts[i] == p]
        ids.sort(key=lambda i: seg_local[i])
        for x, y in zip(ids[:-1], ids[1:]):
            a, b = int(seg_top[x][0]), int(seg_top[y][0])
            if a == b:
                continue
            seq[(a, b)] += 1
            seq_p[(a, b)].add(p)
    seq_rows = [(a, b, c, len(seq_p[(a, b)])) for (a, b), c in seq.items()
                if c >= min_count and len(seq_p[(a, b)]) >= min_persons]
    seq_rows.sort(key=lambda x: (-x[3], -x[2]))

    def lab(a):
        return labels.get(a, f"#{a}")

    print(f"\n  跨人共激活（同段常一起，≥{min_count}次 & ≥{min_persons}人）Top-15：")
    for a, b, c, np_ in coact_rows[:15]:
        print(f"    {lab(a):22s} ＋ {lab(b):22s}  {c:>3}次 / {np_}人")
    print(f"\n  跨人顺序（A段→紧接B段，≥{min_count}次 & ≥{min_persons}人）Top-15：")
    for a, b, c, np_ in seq_rows[:15]:
        print(f"    {lab(a):22s} → {lab(b):22s}  {c:>3}次 / {np_}人")
    return len(coact_rows), len(seq_rows)


def build_person_order(parts, seg_local, N):
    persons = sorted(set(parts.tolist()))
    order = {}
    for p in persons:
        ids = [i for i in range(N) if parts[i] == p]
        ids.sort(key=lambda i: seg_local[i])
        order[p] = ids
    return persons, order


def eval_recon_predict(seg_mean_true, decode_fn, R, parts, seg_local, k_hist=3):
    N = R.shape[1]
    recon = decode_fn(R)                       # (N,1024)
    recon_cos = float(cos_rows(recon, seg_mean_true).mean())

    persons, order = build_person_order(parts, seg_local, N)
    w = np.array([np.exp(-0.5 * (k_hist - 1 - j)) for j in range(k_hist)])
    preds, tgts = [], []
    for p in persons:
        ids = order[p]
        if len(ids) <= k_hist:
            continue
        for t in range(k_hist, len(ids)):
            hist = ids[t - k_hist:t]
            r_pred = (w[None, :] * R[:, hist]).sum(1)
            preds.append(r_pred)
            tgts.append(ids[t])
    if not preds:
        return recon_cos, 0.0, 0
    Rp = np.stack(preds, 1)                     # (K, n)
    pred_dec = decode_fn(Rp)                    # (n,1024)
    pred_cos = float(cos_rows(pred_dec, seg_mean_true[tgts]).mean())
    return recon_cos, pred_cos, len(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-k", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)   # (884,32,1024)
    N = X.shape[0]
    parts, seg_local, ev_app, ev_sum = load_meta()

    ev_raw = X.reshape(N * L, 1024)
    ev = l2norm_rows(ev_raw)
    seg_mean_sae = ev.reshape(N, L, 1024).mean(1)                        # (884,1024)

    print(f"[1] 训练小 K={args.small_k} 事件级 SAE（共同模式用）...", flush=True)
    model64, code64, rel64, _ = train_event_sae(
        ev, args.small_k, args.epochs, 4096, 1e-3, 0.04,
        method="topk", topk=4, resample_every=50, device=dev)
    R64 = aggregate_to_segments(code64, N)
    print(f"    rel_err={rel64:.4f}", flush=True)
    labels64 = {k: auto_atom_label(code64, ev_app, k) for k in range(args.small_k)}

    print("\n================ Part 1：SAE 挖到的共同行为模式（小 K）================")
    mine_patterns(R64, parts, seg_local, labels64)

    print("\n\n================ Part 2：公平横向对比（1024 维事件空间，K 无关）================")

    def make_sae_decode(D):   # D: (1024,K)
        return lambda R: (D @ R).T   # (N,1024)

    big_dir = OUTPUT_ROOT / "sae_event_topk_K16384"
    D16384 = torch.load(big_dir / "D_global.pth", map_location="cpu", weights_only=True).numpy()
    R16384 = torch.load(big_dir / "R_global.pth", map_location="cpu", weights_only=True).numpy()

    D64 = get_D(model64).detach().cpu().numpy()   # (1024, small_k)

    print("[2] 拟合经典 SVD（复现字典学习口径）...", flush=True)
    X_flat = X.reshape(N, L * 1024)
    row_norm = np.maximum(np.linalg.norm(X_flat, axis=1, keepdims=True), 1e-8)
    Xn = X_flat / row_norm
    svd = TruncatedSVD(n_components=883, random_state=0).fit(Xn)
    seg_mean_classic = Xn.reshape(N, L, 1024).mean(1)
    D32 = torch.load(DICT_OUTPUT_DIR / "D_global.pth", map_location="cpu", weights_only=True).numpy()
    R32 = torch.load(DICT_OUTPUT_DIR / "R_global.pth", map_location="cpu", weights_only=True).numpy()

    def classic_decode(R):
        Z = (D32 @ R).T                       # (n,883)
        flat = svd.inverse_transform(Z)       # (n,32768)
        return flat.reshape(-1, L, 1024).mean(1)   # (n,1024)

    rows = []
    rc, pc, n0 = eval_recon_predict(seg_mean_sae, make_sae_decode(D64), R64, parts, seg_local)
    rows.append((f"SAE-K{args.small_k}", rc, pc, n0))
    rc, pc, n1 = eval_recon_predict(seg_mean_sae, make_sae_decode(D16384), R16384, parts, seg_local)
    rows.append(("SAE-K16384", rc, pc, n1))
    rc, pc, n2 = eval_recon_predict(seg_mean_classic, classic_decode, R32, parts, seg_local)
    rows.append(("Classic-K32", rc, pc, n2))

    print("\n  统一指标：段均值 embedding 空间的余弦（越高越好，K 无关）")
    print(f"  {'方法':<14}{'整段重构cos':>12}{'下一段预测cos':>14}{'预测样本':>10}")
    for name, rc, pc, n in rows:
        print(f"  {name:<14}{rc:>12.3f}{pc:>14.3f}{n:>10}")

    out = OUTPUT_ROOT / "sae_mine_compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fair_compare.json").write_text(
        json.dumps({n: {"recon_cos": rc, "predict_cos": pc, "n": nn}
                    for n, rc, pc, nn in rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n[OK] -> {out}")


if __name__ == "__main__":
    main()
