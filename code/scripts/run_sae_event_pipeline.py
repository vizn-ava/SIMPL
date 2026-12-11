#!/usr/bin/env python3
"""Event-level SAE pipeline for the early segment data."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT  # noqa: E402
from src.models.gated_sae import GatedSAE, TopKSAE  # noqa: E402


def get_D(model):
    return model.sae.D if hasattr(model, "sae") else model.D

L = 32


def l2norm_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-8)


def load_event_level() -> tuple[np.ndarray, np.ndarray]:
    X = np.load(OUTPUT_ROOT / "T_global_X_L64.npy").astype(np.float32)  # (N_seg, L, d)
    n_seg, l, d = X.shape
    assert l == L, f"L mismatch: {l} != {L}"
    ev = X.reshape(n_seg * l, d)
    segs = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    parts = segs["participant"].to_numpy()
    assert len(parts) == n_seg
    return ev, parts


def _fwd(model, x, method):
    if method == "topk":
        recon, code = model(x)
    else:
        recon, code, _ = model(x)
    return recon, code


@torch.no_grad()
def resample_dead(model, Xt, method, dead_freq=1e-4):
    recon, code = _fwd(model, Xt, method)
    freq = (code.abs() > 1e-5).float().mean(0)
    dead = torch.where(freq < dead_freq)[0]
    if len(dead) == 0:
        return 0
    err = ((Xt - recon) ** 2).sum(1)
    probs = (err / (err.sum() + 1e-12)).detach().cpu().numpy()
    Dp = get_D(model)
    sae = model.sae if hasattr(model, "sae") else model
    js = np.random.choice(len(probs), size=len(dead), p=probs)
    didx = dead.to(Xt.device)
    xsel = Xt[torch.as_tensor(js, device=Xt.device)]            # (n_dead, F)
    xn = xsel / (xsel.norm(dim=1, keepdim=True) + 1e-8)         # (n_dead, F)
    Dp.data[:, didx] = xn.T
    sae.W_gate.weight.data[didx] = xn
    sae.W_gate.bias.data[didx] = 0.0
    sae.W_mag.weight.data[didx] = xn
    sae.W_mag.bias.data[didx] = 0.0
    return len(dead)


def train_event_sae(ev: np.ndarray, K: int, epochs: int, bs: int, lr: float,
                    l1_gate: float, seed: int = 0, method: str = "gated",
                    topk: int = 4, resample_every: int = 0, dead_freq: float = 1e-4,
                    gate_bias_init: float | None = None, device: str = "cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TopKSAE(ev.shape[1], K, topk=topk) if method == "topk" else GatedSAE(ev.shape[1], K)
    model = model.to(device)
    if gate_bias_init is not None:
        sae = model.sae if hasattr(model, "sae") else model
        sae.W_gate.bias.data.fill_(gate_bias_init)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.from_numpy(ev).to(device)
    n = Xt.shape[0]
    print(f"  [device={device}] model+data 已放到 {device}", flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=Xt.device)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            if method == "topk":
                recon, _ = model(Xt[b])
                loss = torch.nn.functional.mse_loss(recon, Xt[b])
            else:
                loss, _ = model.loss(Xt[b], l1_gate=l1_gate)
            loss.backward()
            opt.step()
        if resample_every > 0 and ep % resample_every == 0 and ep < epochs * 0.8:
            nd = resample_dead(model, Xt, method, dead_freq)
            if nd > 0:
                opt = torch.optim.Adam(model.parameters(), lr=lr)
                print(f"   [resample] ep{ep}: 复活 {nd} 个死原子", flush=True)
        if ep % max(1, epochs // 10) == 0 or ep == 1:
            with torch.no_grad():
                recon, code = _fwd(model, Xt, method)
                rel = float(torch.norm(Xt - recon) / torch.norm(Xt))
                act = float((code.abs() > 1e-5).float().sum(1).mean())
                alive = int((( code.abs() > 1e-5).float().mean(0) > dead_freq).sum())
            print(f"  ep{ep:4d} rel_err={rel:.4f} active/event={act:.2f} alive={alive}/{K} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    with torch.no_grad():
        recon, code = _fwd(model, Xt, method)
        rel = float(torch.norm(Xt - recon) / torch.norm(Xt))
        act_ev = float((code.abs() > 1e-5).float().sum(1).mean())
    return model, code.detach().cpu().numpy(), rel, act_ev


def aggregate_to_segments(code_ev: np.ndarray, n_seg: int) -> np.ndarray:
    K = code_ev.shape[1]
    R = code_ev.reshape(n_seg, L, K).mean(axis=1).T  # (K, n_seg)
    return R.astype(np.float32)


def active_mask_topk(R: np.ndarray, topk: int) -> np.ndarray:
    K, N = R.shape
    seg_top = np.argsort(-R, axis=0)[:topk, :]
    m = np.zeros((K, N), dtype=bool)
    for n in range(N):
        m[seg_top[:, n], n] = True
    return m


def coverage(R: np.ndarray, parts: np.ndarray, topk: int = 5, min_p: int = 8) -> dict:
    m = active_mask_topk(R, topk)
    K, N = R.shape
    used, cross = 0, 0
    npart_list = []
    for k in range(K):
        a = m[k]
        if not a.any():
            continue
        used += 1
        npart = len(np.unique(parts[a]))
        npart_list.append(npart)
        if npart >= min_p:
            cross += 1
    return {
        "atoms_used": used,
        "cross_person_atoms(>=%d人)" % min_p: cross,
        "max_person_coverage": int(max(npart_list)) if npart_list else 0,
        "median_person_coverage": float(np.median(npart_list)) if npart_list else 0.0,
    }


def reid_nn(R: np.ndarray, parts: np.ndarray, topk: int = 5,
            seeds=(0, 1, 2, 3, 4)) -> dict:
    K, N = R.shape
    persons = sorted(np.unique(parts))
    seg_top = [np.argsort(-R[:, n])[:topk] for n in range(N)]
    r1s, r3s = [], []
    n_used = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        gal, pro, who = [], [], []
        for p in persons:
            idx = np.where(parts == p)[0].copy()
            if len(idx) < 4:
                continue
            rng.shuffle(idx)
            half = len(idx) // 2
            hA = np.zeros(K); hB = np.zeros(K)
            for n in idx[:half]:
                for a in seg_top[n]:
                    hA[a] += 1
            for n in idx[half:]:
                for a in seg_top[n]:
                    hB[a] += 1
            gal.append(hA); pro.append(hB); who.append(p)
        G = np.array(gal); P = np.array(pro)
        Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        S = Pn @ Gn.T
        order = np.argsort(-S, axis=1)
        correct = np.arange(len(who))
        r1s.append(np.mean(order[:, 0] == correct))
        r3s.append(np.mean([correct[i] in order[i, :3] for i in range(len(who))]))
        n_used = len(who)
    return {"n": n_used, "chance": 1.0 / max(n_used, 1),
            "rank1": float(np.mean(r1s)), "rank3": float(np.mean(r3s))}


def uniqueness(R: np.ndarray, parts: np.ndarray, ks=(1, 2, 3)) -> dict:
    K, N = R.shape
    persons = sorted(np.unique(parts))
    usage = np.zeros((len(persons), K))
    for i, p in enumerate(persons):
        usage[i] = R[:, parts == p].sum(axis=1)
    out = {}
    for k in ks:
        sets = [frozenset(np.argsort(-usage[i])[:k]) for i in range(len(persons))]
        uniq = sum(1 for s in sets if sets.count(s) == 1)
        out[f"top{k}"] = f"{uniq}/{len(persons)} ({uniq/len(persons)*100:.0f}%)"
    return out


def all_metrics(R: np.ndarray, parts: np.ndarray, name: str) -> dict:
    return {
        "name": name,
        "K": R.shape[0],
        "coverage": coverage(R, parts),
        "reid": reid_nn(R, parts),
        "uniqueness": uniqueness(R, parts),
    }


def print_metrics(m: dict):
    print(f"\n--- {m['name']} (K={m['K']}) ---")
    print("  覆盖:", m["coverage"])
    rd = m["reid"]
    print(f"  re-id: {rd['n']}人 chance={rd['chance']:.3f} "
          f"rank-1={rd['rank1']:.3f}({rd['rank1']/rd['chance']:.1f}x) rank-3={rd['rank3']:.3f}")
    print("  指纹唯一性:", m["uniqueness"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l1-gate", type=float, default=0.04)
    ap.add_argument("--method", choices=["gated", "topk"], default="gated")
    ap.add_argument("--topk", type=int, default=4, help="method=topk 时每事件激活原子数")
    ap.add_argument("--resample-every", type=int, default=0, help=">0 时每隔若干 epoch 复活死原子")
    ap.add_argument("--dead-freq", type=float, default=1e-4, help="激活频率低于此视为死原子")
    ap.add_argument("--gate-bias-init", type=float, default=None, help="gate 偏置初始值(默认 -2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto/cuda/cpu")
    args = ap.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[*] 事件级 SAE pipeline  method={args.method} K={args.k} epochs={args.epochs} "
          f"bs={args.bs} lr={args.lr} l1_gate={args.l1_gate} topk={args.topk} device={args.device}")

    ev, parts = load_event_level()
    n_seg = len(parts)
    print(f"[*] 事件级样本: {ev.shape}  段数: {n_seg}  (884→{ev.shape[0]} 样本)")
    ev = l2norm_rows(ev)

    model, code_ev, rel_ev, act_ev = train_event_sae(
        ev, args.k, args.epochs, args.bs, args.lr, args.l1_gate, args.seed,
        method=args.method, topk=args.topk, resample_every=args.resample_every,
        dead_freq=args.dead_freq, gate_bias_init=args.gate_bias_init, device=args.device)
    print(f"[*] 事件级重构 rel_err={rel_ev:.4f}  活跃原子/事件={act_ev:.2f}")

    R_seg = aggregate_to_segments(code_ev, n_seg)
    print(f"[*] 段聚合 R_seg: {R_seg.shape}")

    out_dir = OUTPUT_ROOT / f"sae_event_{args.method}_K{args.k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    D = get_D(model)
    torch.save(D.detach().cpu().clone(), out_dir / "D_global.pth")
    torch.save(torch.from_numpy(R_seg), out_dir / "R_global.pth")
    meta = {
        "method": f"event_level_{args.method}_sae",
        "K": args.k,
        "feat_dim": int(ev.shape[1]),
        "n_events": int(ev.shape[0]),
        "n_segments": int(n_seg),
        "event_rel_err": rel_ev,
        "active_atoms_per_event": act_ev,
        "topk": args.topk if args.method == "topk" else None,
        "D_shape": list(D.shape),
        "R_shape": list(R_seg.shape),
        "agg": "segment-mean of event codes",
        "l1_gate": args.l1_gate, "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
    }
    (out_dir / "dict_train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[*] 已存兼容格式 → {out_dir}")

    m_sae = all_metrics(R_seg, parts, "事件级 SAE (本方案)")

    m_classic = None
    try:
        Rc = torch.load(DICT_OUTPUT_DIR / "R_global.pth", map_location="cpu",
                        weights_only=True).numpy()
        m_classic = all_metrics(Rc, parts, "经典段级字典 (对照)")
    except Exception as e:
        print(f"[!] 读经典字典失败（跳过对照）: {e}")

    print("\n" + "=" * 60)
    print("结果对比")
    print("=" * 60)
    print_metrics(m_sae)
    if m_classic:
        print_metrics(m_classic)

    res = {"sae_event": m_sae, "classic": m_classic, "meta": meta}
    (out_dir / "compare_metrics.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] 指标已存 → {out_dir / 'compare_metrics.json'}")


if __name__ == "__main__":
    main()
