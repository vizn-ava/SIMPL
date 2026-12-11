"""Simulates a per-user 70/30 temporal split and measures how well recency (R0) and burst features separate When labels."""
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from proagent.data import load_pool  # noqa: E402

pool = load_pool()


def ts(s):
    return datetime.fromisoformat(s["timestamp"])


def recent_ai(s, w=5):
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def hist_ai(s):
    return sum(1 for e in s["history"] if e.get("event_type") == "llm_usage")


def burst_f2(s, alpha=1.5):
    cur = ts(s["timestamp"])
    dts = []
    for e in s["history"]:
        try:
            t = datetime.fromisoformat(e.get("start_time", ""))
            dt = max((cur - t).total_seconds(), 1.0)
            dts.append(dt)
        except Exception:
            pass
    if not dts:
        return 0.0
    return float(np.log1p(sum(dt ** (-alpha) for dt in dts)))


def f1_hist_count(s):
    return float(np.log1p(len(s["history"])))


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y)
    return acc, tp, tn, fp, fn


by_user = {}
for s in pool:
    by_user.setdefault(s["user"], []).append(s)
train, test = [], []
for u, ss in by_user.items():
    ss = sorted(ss, key=lambda x: x["timestamp"])
    k = int(len(ss) * 0.7)
    train.extend(ss[:k])
    test.extend(ss[k:])

print("=" * 70)
print("提案切分: 13用户 × 时间70/30")
print("=" * 70)
print(f"训练: {len(train)} 正={sum(s['label'] for s in train)} ({sum(s['label'] for s in train)/len(train):.1%})")
print(f"测试: {len(test)} 正={sum(s['label'] for s in test)} ({sum(s['label'] for s in test)/len(test):.1%})")

for name, samples in [("训练", train), ("测试", test), ("全池", pool)]:
    y = np.array([s["label"] for s in samples])
    recent = np.array([recent_ai(s) for s in samples])
    pred = recent.astype(int)
    acc, tp, tn, fp, fn = metrics(y, pred)
    print(f"\n[{name}] n={len(samples)}")
    print(f"  R0规则 Acc={acc:.1%} (TP={tp} TN={tn} FP={fp} FN={fn})")
    print(f"  warm正例率={y[recent].mean():.1%}(n={recent.sum()}) cold正例率={y[~recent].mean():.1%}(n={(~recent).sum()})")
    print(f"  负例历史全零AI: {sum(hist_ai(s)==0 for s in samples if s['label']==0)}/{sum(1 for s in samples if s['label']==0)}")

y = np.array([s["label"] for s in test])
feats = {
    "recent_ai(W=5)": np.array([int(recent_ai(s)) for s in test], float),
    "hist_ai_count": np.array([hist_ai(s) for s in test], float),
    "f1_log_hist_n": np.array([f1_hist_count(s) for s in test]),
    "f2_burst_ts": np.array([burst_f2(s) for s in test]),
}
print("\n测试段单特征 AUC:")
for k, v in feats.items():
    print(f"  {k:<20} AUC={auc(v, y):.3f}")

cold_test = [s for s in test if not recent_ai(s)]
y_c = np.array([s["label"] for s in cold_test])
print(f"\n测试段冷历史子集 n={len(cold_test)} 正例率={y_c.mean():.1%}")
if len(cold_test):
    for k, fn in [("f1", f1_hist_count), ("f2", burst_f2)]:
        v = np.array([fn(s) for s in cold_test])
        print(f"  {k} AUC(cold only)={auc(v, y_c):.3f}")

print("\n构造差异（全池）:")
for label, name in [(1, "正例"), (0, "负例")]:
    ss = [s for s in pool if s["label"] == label]
    print(f"  {name}: recent_ai={sum(recent_ai(s) for s in ss)/len(ss):.1%} "
          f"hist_ai_mean={np.mean([hist_ai(s) for s in ss]):.2f}")
