"""Applicability of the recency rule R0 (AI in the last W events implies Yes) on the raw stream and on ProAgentBench."""
from __future__ import annotations

import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from proagent.data import load_official_split, load_pool  # noqa: E402
from src.load_events import load_all_events  # noqa: E402

W_DEFAULT, H_DEFAULT = 5, 3


def r0_features(ai: np.ndarray, w: int, h: int):
    """ai: bool array per user timeline. Returns recent, fut masks (same length)."""
    n = len(ai)
    fut = np.zeros(n, bool)
    for d in range(1, h + 1):
        fut[:-d] |= ai[d:]
    recent = np.zeros(n, bool)
    for d in range(w):
        if d == 0:
            recent |= ai
        else:
            recent[d:] |= ai[:-d]
    return recent, fut


def pool_stats(samples, w=5, name=""):
    def recent_ai(s):
        return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])

    def hist_ai(s):
        return sum(1 for e in s["history"] if e.get("event_type") == "llm_usage")

    y = np.array([s["label"] for s in samples])
    recent = np.array([recent_ai(s) for s in samples])
    pred = recent.astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y) if len(y) else 0

    warm_pos = y[recent].mean() if recent.sum() else float("nan")
    cold_pos = y[~recent].mean() if (~recent).sum() else float("nan")

    return {
        "name": name, "n": len(y), "pos_rate": float(y.mean()),
        "acc": acc, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "warm_n": int(recent.sum()), "cold_n": int((~recent).sum()),
        "warm_pos_rate": float(warm_pos), "cold_pos_rate": float(cold_pos),
        "hist_ai0_neg_rate": float(np.mean([hist_ai(s) == 0 for s in samples if s["label"] == 0])) if (y == 0).any() else float("nan"),
    }


def print_pool_row(r):
    print(f"  [{r['name']}] n={r['n']} pos={r['pos_rate']:.1%} | "
          f"R0-Acc={r['acc']:.1%} (TP={r['tp']} TN={r['tn']} FP={r['fp']} FN={r['fn']})")
    print(f"    warm(n={r['warm_n']}): 正例率={r['warm_pos_rate']:.1%} | "
          f"cold(n={r['cold_n']}): 正例率={r['cold_pos_rate']:.1%}")


print("=" * 72)
print("A. 自然事件流 28k — R0 原始语义（预测「未来 H 事件内是否用 AI」）")
print("=" * 72)
print(f"  条件: 近 W={W_DEFAULT} 事件有 AI → 预测未来 H={H_DEFAULT} 事件内会出现 AI\n")

ev = load_all_events()
rows_nat = []
for p, g in ev.groupby("participant"):
    g = g.sort_values(["start_time", "id"])
    ai = g["is_llm_event"].to_numpy().astype(bool)
    if len(ai) < 30:
        continue
    recent, fut = r0_features(ai, W_DEFAULT, H_DEFAULT)
    base = fut.mean()
    p_warm = fut[recent].mean() if recent.sum() else float("nan")
    p_cold = fut[~recent].mean() if (~recent).sum() else float("nan")
    rows_nat.append({
        "user": p, "n": len(ai), "ai_rate": ai.mean(),
        "base": base, "warm": p_warm, "cold": p_cold,
        "lift_warm": p_warm / base if base > 0 else float("nan"),
        "n_warm": int(recent.sum()), "n_cold": int((~recent).sum()),
        "same_dir": (p_warm > base) and (p_cold < base),
    })

df = pd.DataFrame(rows_nat)
print(f"  用户 {len(df)}/17, 总事件 {int(df['n'].sum())}")
print(f"  基率 P(AI in next {H_DEFAULT}): mean={df['base'].mean():.3f} "
      f"range [{df['base'].min():.3f}, {df['base'].max():.3f}]")
print(f"  近{W_DEFAULT}有AI → P(fut AI): mean={df['warm'].mean():.3f} "
      f"range [{df['warm'].min():.3f}, {df['warm'].max():.3f}]")
print(f"  近{W_DEFAULT}无AI → P(fut AI): mean={df['cold'].mean():.3f} "
      f"range [{df['cold'].min():.3f}, {df['cold'].max():.3f}]")
print(f"  warm lift: mean={df['lift_warm'].mean():.2f}x, "
      f"同向( warm>base & cold<base ): {df['same_dir'].sum()}/{len(df)} 用户")
print("\n  逐用户:")
for _, r in df.sort_values("user").iterrows():
    print(f"    {r['user']}: base={r['base']:.2f} warm={r['warm']:.2f} cold={r['cold']:.2f} "
          f"lift={r['lift_warm']:.2f}x ai%={r['ai_rate']:.1%} {'✓' if r['same_dir'] else '✗'}")

print(f"\n  窗口敏感性（全用户 pooled，预测未来 AI）:")
for w in [3, 5, 7, 10]:
    warm_all, cold_all, fut_all = [], [], []
    for p, g in ev.groupby("participant"):
        g = g.sort_values(["start_time", "id"])
        ai = g["is_llm_event"].to_numpy().astype(bool)
        recent, fut = r0_features(ai, w, H_DEFAULT)
        if recent.sum():
            warm_all.append(fut[recent].mean())
        if (~recent).sum():
            cold_all.append(fut[~recent].mean())
        fut_all.append(fut.mean())
    print(f"    W={w}: base={np.mean(fut_all):.3f} warm={np.mean(warm_all):.3f} "
          f"cold={np.mean(cold_all):.3f} lift={np.mean(warm_all)/np.mean(fut_all):.2f}x")

print("\n" + "=" * 72)
print("B. ProAgentBench 6000 — R0 当作 When 分类器（预测 label=需协助）")
print("=" * 72)
print("  ⚠ 这里 R0 的「结局」被换成了 benchmark 的 need_help 标签，不是自然 AI 预测\n")

pool = load_pool()
pos = [s for s in pool if s["label"] == 1]
neg = [s for s in pool if s["label"] == 0]
test = load_official_split("test")

for w in [3, 5, 7]:
    print(f"\n  --- 窗口 W={w} ---")
    for samples, name in [
        (pool, "全池6000"),
        (pos, "正例池3000"),
        (neg, "负例池3000"),
        (test, "official test293"),
        ([s for s in pool if not any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])], f"冷历史子集(W={w})"),
        ([s for s in pool if not any(e.get("event_type") == "llm_usage" for e in s["history"][-w:]) and s["label"] == 1],
         f"冷历史+正例(W={w})"),
    ]:
        if not samples:
            continue
        r = pool_stats(samples, w=w, name=name)
        print_pool_row(r)

print("\n  分用户（W=5，全池）:")
by_user = defaultdict(list)
for s in pool:
    by_user[s["user"]].append(s)
user_rows = []
for u, ss in sorted(by_user.items()):
    r = pool_stats(ss, w=5, name=u)
    user_rows.append(r)
    print(f"    {u[:12]:<14} n={r['n']:>4} acc={r['acc']:.1%} warm_pos={r['warm_pos_rate']:.0%} "
          f"cold_pos={r['cold_pos_rate']:.1%} neg_hist0={r['hist_ai0_neg_rate']:.0%}")

print("\n" + "=" * 72)
print("C. 关键对比：自然流 vs Benchmark 的任务含义")
print("=" * 72)
r_nat_warm = df["warm"].mean()
r_nat_cold = df["cold"].mean()
r_bench = pool_stats(pool, w=5, name="bench")
print(f"  自然流: 近5有AI → 未来3有AI 的概率 = {r_nat_warm:.1%} (冷={r_nat_cold:.1%})")
print(f"  Benchmark When: 近5有AI → label=1 的概率 = {r_bench['warm_pos_rate']:.1%} (冷={r_bench['cold_pos_rate']:.1%})")
print(f"  差距: warm {r_bench['warm_pos_rate']-r_nat_warm:+.1%} | cold {r_bench['cold_pos_rate']-r_nat_cold:+.1%}")
print()
print("  解读:")
print("  · 自然流: R0 是「AI 使用爆发性/惯性」—— warm≈60-80%, cold≈10-25%, 全体用户同向 ✓")
print("  · Benchmark: 负例池历史 100% 无 AI → R0 退化为近乎完美分类器")
print("  · 冷历史子集: R0 对 When 几乎失效（正例率≈11%），SAE 原子规则才该上场")

cold_samples = [s for s in pool if not any(
    e.get("event_type") == "llm_usage" for e in s["history"][-5:])]
y_cold = np.array([s["label"] for s in cold_samples])
print(f"\n  冷历史子集 n={len(cold_samples)} 正例={y_cold.sum()} ({y_cold.mean():.1%})")
print(f"  若全判 No: Acc={(1-y_cold.mean()):.1%}")
print(f"  若全判 Yes: Acc={y_cold.mean():.1%}")
print(f"  R0(近5无AI→No): Acc={pool_stats(cold_samples)['acc']:.1%} (=全判No)")

print("\n" + "=" * 72)
print("D. 结论表")
print("=" * 72)
print("""
  数据                     R0 规则适用？              Acc/效应        原因
  ─────────────────────────────────────────────────────────────────────────
  28k 自然事件流           ✓ 适用（原始设计）         lift ~1.5-2x    AI 使用有会话惯性，17/17 用户同向
  ProAgentBench 全池6000   △ 形式上高 Acc(94%)        但 mostly 伪    负例历史刻意无 AI，任务退化
  official test 293        △ 同上 Acc≈98%             同上            held-out 用户仍受构造影响
  冷历史子集 (~3375)       ✗ 不适用 When              Acc≈89%全判No   正例仅11%，R0 只会说 No
  冷历史+正例 (~375-189)   ✗ 不适用                   无判别力        这才是 SAE/行为模式的主战场
  跨用户                   ✓ 自然流普适                 12-17/17 同向   burstiness 是人类共性
""")
