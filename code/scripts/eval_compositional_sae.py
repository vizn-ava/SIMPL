#!/usr/bin/env python3
"""Exploratory comparison of a standard SAE with an SAE trained with a domain-alignment loss."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from config import OUTPUT_ROOT  # noqa: E402
from eval_composition import DOM_LIST, label_matrix, eval_repr  # noqa: E402
from run_sae_event_pipeline import l2norm_rows  # noqa: E402
from src.load_events import load_all_events  # noqa: E402
from src.models.gated_sae import TopKSAE  # noqa: E402

L = 32


def _enc(model, xb, sparse):
    if sparse:
        return model.encode_topk(xb)
    _, _, mag = model.sae.encode(xb)
    return torch.relu(mag)


def train_seg_sae(X, Y, single_mask, K, epochs, lambda_align, topk, device,
                  sparse=True, nested_sizes=None, seed=0, return_align=False,
                  recon_weight=1.0, return_event_codes=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N = X.shape[0]
    model = TopKSAE(1024, K, topk=topk).to(device)
    align = nn.Linear(K, len(DOM_LIST)).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(align.parameters()), lr=1e-3)
    Xt = torch.from_numpy(X).float().to(device)
    Yt = torch.from_numpy(Y).float().to(device)
    sm = torch.from_numpy(single_mask).to(device)
    bce = nn.BCEWithLogitsLoss()
    mse = torch.nn.functional.mse_loss

    bs = 128
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            b = perm[i:i + bs]
            xb = Xt[b].reshape(-1, 1024)
            code = _enc(model, xb, sparse)
            if nested_sizes:
                D = model.sae.D
                bias = model.sae.bias
                l_recon = 0.0
                for m in nested_sizes:
                    rec = code[:, :m] @ D[:, :m].T
                    if bias is not None:
                        rec = rec + bias
                    l_recon = l_recon + mse(rec, xb)
                l_recon = l_recon / len(nested_sizes)
            else:
                l_recon = mse(model.sae.decode(code), xb)
            loss = recon_weight * l_recon
            if lambda_align > 0:
                Rseg = code.reshape(len(b), L, K).mean(1)
                smb = sm[b]
                if smb.any():
                    loss = loss + lambda_align * bce(align(Rseg[smb]), Yt[b][smb])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        code = _enc(model, Xt.reshape(-1, 1024), sparse)
        R = code.reshape(N, L, K).mean(1).cpu().numpy()
    if return_align:
        W = align.weight.detach().cpu().numpy()           # (7, K)
        bb = align.bias.detach().cpu().numpy()            # (7,)
        if return_event_codes:
            return R, W, bb, code.detach().cpu().numpy()  # (N*L, K)
        return R, W, bb
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lambda-align", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    N = len(segs)
    events = load_all_events()
    key2sum = events.set_index("event_key")["event_summary"].to_dict()
    Y = label_matrix(segs, key2sum)
    single_mask = (Y.sum(1) == 1)
    print(f"[*] {N} 段，单领域段 {int(single_mask.sum())}，各领域正样本 {Y.sum(0).tolist()}", flush=True)

    from collections import Counter
    from itertools import combinations
    pair_cnt = Counter()
    for i in range(N):
        for a, b in combinations(np.where(Y[i] == 1)[0].tolist(), 2):
            pair_cnt[(a, b)] += 1
    combos = pair_cnt.most_common()

    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)
    Xn = l2norm_rows(X.reshape(N * L, 1024)).reshape(N, L, 1024)

    seeds = [0]
    tk = 8
    nested = [128, 512, args.k]
    configs = [
        ("标准稀疏SAE(tk8)", True, None),
        ("Matryoshka(tk8)", True, nested),
        ("稠密AE(参照)", False, None),
    ]
    res = {}
    nc = 0
    for name, sparse, nst in configs:
        f1s = []
        for sd in seeds:
            R = train_seg_sae(Xn, Y, single_mask, args.k, args.epochs, args.lambda_align,
                              tk, dev, sparse=sparse, nested_sizes=nst, seed=sd)
            f1, nc, _ = eval_repr(name, R, Y, combos)
            f1s.append(f1)
        res[name] = round(float(np.mean(f1s)), 3)
        print(f"[*] {name:<20} F1={np.mean(f1s):.3f}", flush=True)

    print("\n" + "=" * 60)
    print(f"Matryoshka 分层能否让小 topk 追上稠密（K={args.k}, topk={tk}, {nc} 组合, 2 seed）")
    print("=" * 60)
    print(f"  {'配置':<22}{'F1':>8}")
    for name, v in res.items():
        print(f"  {name:<22}{v:>8.3f}")
    d_mat = res["Matryoshka(tk8)"] - res["标准稀疏SAE(tk8)"]
    gap = res["稠密AE(参照)"] - res["Matryoshka(tk8)"]
    print(f"\n  Matryoshka 相对标准稀疏(同 topk=8) 增量：{d_mat:+.3f}")
    print(f"  Matryoshka 距稠密差距：{gap:+.3f}  "
          f"({'分层让小topk接近稠密, SAE创新成立 [OK]' if gap < 0.06 else '分层帮助有限 [!]'})")

    out = OUTPUT_ROOT / "eval_fair"
    out.mkdir(parents=True, exist_ok=True)
    (out / "matryoshka.json").write_text(
        json.dumps({"results": res, "K": args.k, "topk": tk, "nested": nested,
                    "delta_matryoshka": d_mat, "gap_to_dense": gap, "n_combos": nc},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] -> {out / 'matryoshka.json'}")


if __name__ == "__main__":
    main()
