#!/usr/bin/env python3
"""Mines the pattern-rule library from the LOUO training streams (precursor and suppressor rules, permutation tests, BH-FDR)."""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402

SAE_DIR = OUTPUT_ROOT / "proagent" / "pm_sae_b2"
MIN_N_R1, MIN_N_R2 = 15, 15
FDR_Q = 0.05
R2_CAND_MIN_N, R2_CAND_MIN_LIFT, R2_CAND_TOP = 30, 1.2, 150


def bh_fdr(pvals: np.ndarray, q: float) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(pvals)
    sig = np.zeros(m, bool)
    thresh_rank = 0
    for rank, oi in enumerate(order, 1):
        if pvals[oi] <= q * rank / m:
            thresh_rank = rank
    if thresh_rank:
        sig[order[:thresh_rank]] = True
    return sig


def dedup_atoms(Ac: np.ndarray, elig_idx: np.ndarray, jac: float = 0.95) -> np.ndarray:
    K = Ac.shape[1]
    keep = np.ones(K, bool)
    if len(elig_idx) == 0:
        return keep
    freq = Ac[:, elig_idx].sum(0)
    order = elig_idx[np.argsort(-freq)]
    sub = Ac[:, order].astype(np.float32)
    inter = sub.T @ sub
    size = sub.sum(0)
    union = size[:, None] + size[None, :] - inter
    J = inter / np.maximum(union, 1)
    for ii in range(len(order)):
        if not keep[order[ii]]:
            continue
        dup = np.where((J[ii] > jac) & (np.arange(len(order)) > ii))[0]
        keep[order[dup]] = False
    n_drop = int((~keep[elig_idx]).sum())
    print(f"[dedup] 近重复原子去除 {n_drop}/{len(elig_idx)}", flush=True)
    return keep


def dedup_rules(rules: list[dict], cols: list[np.ndarray], jac: float = 0.9) -> list[dict]:
    order = np.argsort([-abs(np.log(max(r["lift"], 1e-6))) for r in rules])
    kept, kept_cols = [], []
    for oi in order:
        c = cols[oi]
        dup = False
        for kc in kept_cols:
            inter = int((c & kc).sum())
            union = int((c | kc).sum())
            if union and inter / union > jac:
                dup = True
                break
        if not dup:
            kept.append(rules[oi])
            kept_cols.append(c)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--nperm", type=int, default=20000)
    ap.add_argument("--perm-batch", type=int, default=500)
    ap.add_argument("--act-topk", type=int, default=32,
                    help="激活口径：每事件取完整编码的 top-k（训练/推理一致；>SAE topk 时重编码）")
    ap.add_argument("--min-users-atom", type=int, default=5, help="原子准入：至少在多少个用户上激活")
    ap.add_argument("--min-cross-user", type=int, default=3, help="规则准入：至少在多少个用户上同向有效")
    ap.add_argument("--min-lift", type=float, default=1.5, help="前兆规则效应量下限")
    ap.add_argument("--max-lift-sup", type=float, default=0.67, help="抑制规则效应量上限")
    ap.add_argument("--cond", default="all", choices=["all", "nonai"],
                    help="条件位置：all=任意事件(含AI，可发现连续使用/burstiness模式)；nonai=仅非AI(冷启动前兆)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    split = json.load(open(OUTPUT_ROOT / "proagent" / "split_b2.json", encoding="utf-8"))
    train_keys = json.loads((SAE_DIR / "train_keys.json").read_text(encoding="utf-8"))
    meta_cfg = json.load(open(SAE_DIR / "meta.json", encoding="utf-8"))
    K = meta_cfg["k"]
    n = len(train_keys)

    emb_file = meta_cfg.get("emb_file", "event_embeddings.parquet")
    emb = pd.read_parquet(OUTPUT_ROOT / emb_file,
                          columns=["event_key", "participant", "start_time",
                                   "is_llm_event", "app_name", "event_summary", "embedding"])
    meta = emb.set_index("event_key").loc[train_keys].reset_index()
    meta["row"] = np.arange(n)
    print(f"[emb] {emb_file}", flush=True)

    import torch

    from src.models.gated_sae import TopKSAE
    model = TopKSAE(1024, K, topk=meta_cfg["topk"])
    model.load_state_dict(torch.load(SAE_DIR / "sae_state.pt", map_location="cpu", weights_only=True))
    model.eval()
    X = np.stack(meta["embedding"].to_numpy()).astype(np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    codes = []
    with torch.no_grad():
        for i in range(0, n, 8192):
            _, cf, _ = model.sae.encode(torch.from_numpy(X[i:i + 8192]))
            codes.append(cf.numpy())
    code_full = np.concatenate(codes)
    A = np.zeros((n, K), dtype=bool)
    idx = np.argsort(-code_full, axis=1)[:, : args.act_topk]
    np.put_along_axis(A, idx, True, axis=1)
    A &= code_full > 1e-6
    meta = meta.drop(columns=["embedding"])
    print(f"[act] 口径 top{args.act_topk}, 平均激活/事件 {A.sum(1).mean():.1f}", flush=True)

    is_ai = meta["is_llm_event"].to_numpy().astype(bool)
    outcome = np.zeros(n, dtype=bool)
    cond_ok = np.zeros(n, dtype=bool)
    user_slices: list[tuple[int, np.ndarray]] = []
    for _, g in meta.groupby("participant", sort=False):
        g = g.sort_values(["start_time", "row"])
        rows = g["row"].to_numpy()
        ai_u = is_ai[rows]
        out_u = np.zeros(len(rows), dtype=bool)
        for d in range(1, args.horizon + 1):
            out_u[:-d] |= ai_u[d:]
        outcome[rows] = out_u
        cond_ok[rows] = np.ones(len(rows), bool) if args.cond == "all" else ~ai_u
        user_slices.append((len(rows), rows))

    base = float(outcome[cond_ok].mean())
    print(f"[data] 事件 {n}, AI {int(is_ai.sum())}, 条件位置 {int(cond_ok.sum())}, "
          f"基率 P(AI within {args.horizon}) = {base:.4f}", flush=True)

    Ac = A[cond_ok]
    oc = outcome[cond_ok].astype(np.float32)
    denom1 = Ac.sum(0).astype(np.float64)
    numer1 = Ac.astype(np.float32).T @ oc
    with np.errstate(divide="ignore", invalid="ignore"):
        trig1 = np.where(denom1 > 0, numer1 / denom1, 0.0)

    user_support = np.zeros(K, dtype=np.int32)
    for ln, rows in user_slices:
        cnt_u = A[rows].sum(0)
        user_support += (cnt_u >= 5).astype(np.int32)
    print(f"[atom] 跨用户支持≥{args.min_users_atom} 的原子: "
          f"{int((user_support >= args.min_users_atom).sum())}/{K}", flush=True)

    keep = dedup_atoms(Ac, np.where(denom1 >= MIN_N_R1)[0])
    elig1 = (denom1 >= MIN_N_R1) & keep & (user_support >= args.min_users_atom)

    cand = np.where((denom1 >= R2_CAND_MIN_N) & keep
                    & (user_support >= args.min_users_atom)
                    & (trig1 >= base * R2_CAND_MIN_LIFT))[0]
    if len(cand) > R2_CAND_TOP:
        cand = cand[np.argsort(-trig1[cand])[:R2_CAND_TOP]]
    print(f"[R2] 候选原子 {len(cand)}", flush=True)

    pair_list, pair_cols = [], []
    for ii in range(len(cand)):
        for jj in range(ii + 1, len(cand)):
            a, b = int(cand[ii]), int(cand[jj])
            col = Ac[:, a] & Ac[:, b]
            nn = int(col.sum())
            if nn >= MIN_N_R2:
                tr = float(oc[col.astype(bool)].mean())
                if tr > base:
                    pair_list.append((a, b, nn, tr))
                    pair_cols.append(col)
    print(f"[R2] 过支持数且超基率的组合 {len(pair_list)}", flush=True)

    Acf = Ac.astype(np.float32)
    P = np.stack(pair_cols, axis=1).astype(np.float32) if pair_list else None
    denom2 = np.array([nn for _, _, nn, _ in pair_list], dtype=np.float64)
    trig2 = np.array([t for *_, t in pair_list])
    ge1 = np.zeros(K)
    le1 = np.zeros(K)
    ge2 = np.zeros(len(pair_list))
    t0 = time.time()
    done = 0
    while done < args.nperm:
        b = min(args.perm_batch, args.nperm - done)
        perms = np.empty((int(cond_ok.sum()), b), dtype=np.float32)
        for col_i in range(b):
            oc_p = np.empty(n, dtype=np.float32)
            for ln, rows in user_slices:
                shift = int(rng.integers(1, max(ln, 2)))
                oc_p[rows] = np.roll(outcome[rows].astype(np.float32), shift)
            perms[:, col_i] = oc_p[cond_ok]
        t1p = (Acf.T @ perms) / np.maximum(denom1[:, None], 1)
        ge1 += (t1p >= trig1[:, None] - 1e-12).sum(1)
        le1 += (t1p <= trig1[:, None] + 1e-12).sum(1)
        if P is not None:
            t2p = (P.T @ perms) / np.maximum(denom2[:, None], 1)
            ge2 += (t2p >= trig2[:, None] - 1e-12).sum(1)
        done += b
        if done % 5000 < args.perm_batch:
            print(f"  [perm] {done}/{args.nperm} ({time.time()-t0:.0f}s)", flush=True)
    p1 = (1 + ge1) / (args.nperm + 1)
    p1_low = (1 + le1) / (args.nperm + 1)
    p2 = (1 + ge2) / (args.nperm + 1)

    sig1 = np.zeros(K, bool)
    sig1[elig1] = bh_fdr(p1[elig1], FDR_Q)
    sig1 &= trig1 >= base * args.min_lift
    sig1_low = np.zeros(K, bool)
    sig1_low[elig1] = bh_fdr(p1_low[elig1], FDR_Q)
    sig1_low &= trig1 <= base * args.max_lift_sup
    sig2 = bh_fdr(p2, FDR_Q) if pair_list else np.array([], bool)
    print(f"[R1] 合格 {int(elig1.sum())} -> 前兆显著 {int(sig1.sum())} / 抑制显著 {int(sig1_low.sum())}；"
          f"[R2] 候选 {len(pair_list)} -> 显著 {int(sig2.sum())}", flush=True)

    def cross_user_count(col_full: np.ndarray) -> int:
        cnt = 0
        for ln, rows in user_slices:
            m_u = cond_ok[rows] & col_full[rows]
            if m_u.sum() >= 5:
                cm = cond_ok[rows]
                base_u = outcome[rows][cm].mean() if cm.sum() else 0.0
                if outcome[rows][m_u].mean() > max(float(base_u), 1e-9):
                    cnt += 1
        return cnt

    intent_of = {x["event_key"]: x["intent"] for x in split["r3_labels"]}
    key_arr = meta["event_key"].to_numpy()

    def intent_dist(col_full: np.ndarray):
        hits = Counter()
        n_pred = n_lab = 0
        for ln, rows in user_slices:
            cm = col_full[rows] & cond_ok[rows]
            ai_u = is_ai[rows]
            for pos in np.where(cm)[0]:
                for d in range(1, args.horizon + 1):
                    if pos + d < ln and ai_u[pos + d]:
                        n_pred += 1
                        it = intent_of.get(key_arr[rows[pos + d]])
                        if it:
                            hits[it] += 1
                            n_lab += 1
                        break
        return dict(hits.most_common(4)), n_pred, n_lab

    tool_top = meta["app_name"].to_numpy()
    summ = meta["event_summary"].astype(str).to_numpy()

    def atom_examples(j: int, m: int = 3) -> list[str]:
        rows = np.where(A[:, j])[0][:300]
        rows = sorted(rows, key=lambda r: -len(summ[r]))[:m]
        return [summ[r][:60] for r in rows]

    def atom_apps(j: int) -> str:
        rows = np.where(A[:, j])[0]
        c = Counter(tool_top[rows]).most_common(2)
        return ", ".join(f"{a}({v})" for a, v in c)

    def cross_user_count_low(col_full: np.ndarray) -> int:
        cnt = 0
        for ln, rows in user_slices:
            m_u = cond_ok[rows] & col_full[rows]
            if m_u.sum() >= 5:
                cm = cond_ok[rows]
                base_u = outcome[rows][cm].mean() if cm.sum() else 0.0
                if outcome[rows][m_u].mean() < float(base_u):
                    cnt += 1
        return cnt

    rules, rule_cols = [], []
    for j in np.where(sig1)[0]:
        col_full = A[:, j]
        if cross_user_count(col_full) < args.min_cross_user:
            continue
        idist, n_pred, n_lab = intent_dist(col_full)
        rules.append({
            "rule_id": f"R1-{j}", "type": "R1", "atoms": [int(j)],
            "n": int(denom1[j]), "trigger": round(float(trig1[j]), 4),
            "base": round(base, 4), "lift": round(float(trig1[j] / base), 2),
            "p": float(p1[j]), "cross_user": cross_user_count(col_full),
            "intent_dist": idist, "n_pred_ai": n_pred, "n_labeled": n_lab,
            "atom_apps": {int(j): atom_apps(j)},
            "atom_examples": {int(j): atom_examples(j)},
        })
        rule_cols.append(Ac[:, j].copy())
    for j in np.where(sig1_low)[0]:
        col_full = A[:, j]
        if cross_user_count_low(col_full) < args.min_cross_user:
            continue
        rules.append({
            "rule_id": f"S1-{j}", "type": "S1", "atoms": [int(j)],
            "n": int(denom1[j]), "trigger": round(float(trig1[j]), 4),
            "base": round(base, 4), "lift": round(float(trig1[j] / base), 2),
            "p": float(p1_low[j]), "cross_user": cross_user_count_low(col_full),
            "intent_dist": {}, "n_pred_ai": 0, "n_labeled": 0,
            "atom_apps": {int(j): atom_apps(j)},
            "atom_examples": {int(j): atom_examples(j)},
        })
        rule_cols.append(Ac[:, j].copy())
    for (a, b, nn, tr), pv, sg in zip(pair_list, p2, sig2):
        if not sg:
            continue
        col_full = A[:, a] & A[:, b]
        if cross_user_count(col_full) < args.min_cross_user:
            continue
        idist, n_pred, n_lab = intent_dist(col_full)
        rules.append({
            "rule_id": f"R2-{a}-{b}", "type": "R2", "atoms": [int(a), int(b)],
            "n": nn, "trigger": round(tr, 4), "base": round(base, 4),
            "lift": round(tr / base, 2), "p": float(pv),
            "super_additive": bool(tr > max(trig1[a], trig1[b])),
            "single_triggers": [round(float(trig1[a]), 3), round(float(trig1[b]), 3)],
            "cross_user": cross_user_count(col_full),
            "intent_dist": idist, "n_pred_ai": n_pred, "n_labeled": n_lab,
            "atom_apps": {int(a): atom_apps(a), int(b): atom_apps(b)},
            "atom_examples": {int(a): atom_examples(a), int(b): atom_examples(b)},
        })
        rule_cols.append((Ac[:, a] & Ac[:, b]).copy())

    n_before = len(rules)
    rules = dedup_rules(rules, rule_cols)
    print(f"[dedup] 规则 {n_before} -> {len(rules)}", flush=True)

    out = {
        "split": "b2", "horizon": args.horizon, "nperm": args.nperm,
        "act_topk": args.act_topk, "cond": args.cond,
        "base_rate": base, "n_events": n, "n_ai": int(is_ai.sum()),
        "sae": {"dir": str(SAE_DIR), **meta_cfg},
        "n_rules": len(rules),
        "rules": sorted(rules, key=lambda r: -r["lift"]),
    }
    path = OUTPUT_ROOT / "proagent" / "pm_rules_b2.json"
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    n_r1 = sum(1 for r in rules if r["type"] == "R1")
    n_s1 = sum(1 for r in rules if r["type"] == "S1")
    n_r2 = sum(1 for r in rules if r["type"] == "R2")
    n_sup = sum(1 for r in rules if r.get("super_additive"))
    n_cross = sum(1 for r in rules if r["cross_user"] >= 2)
    print(f"\n[规则库] {len(rules)} 条（前兆R1 {n_r1} / 组合R2 {n_r2} / 抑制S1 {n_s1}，"
          f"超加性 {n_sup}，跨用户≥2 {n_cross}）")
    print(f"写入 {path}\n")
    print("Top12 规则预览：")
    for r in out["rules"][:12]:
        print(f"  {r['rule_id']:<12} {r['type']} lift={r['lift']:>5}x trig={r['trigger']:.2f} "
              f"n={r['n']:<5} p={r['p']:.2e} 跨人={r['cross_user']} "
              f"意图={list(r['intent_dist'].items())[:2]}")


if __name__ == "__main__":
    main()
