"""Offline AUC of pattern-rule features for When on the official 293-sample test set (no LLM)."""
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from proagent.data import load_official_split
from proagent.memory import PatternMemory

samples = load_official_split("test")
pm = PatternMemory()
TEST_VOL = "<TEST_VOLUNTEER_ID>"

rows = []
for s in samples:
    keys = [f"{TEST_VOL}:{e['event_id']}" for e in s["history"]]
    per_event = pm._encode_events(keys)
    recent = per_event[-5:] if len(per_event) > 5 else per_event

    def match_lifts(rules):
        lifts = []
        for r in rules:
            if any(all(a in ev for a in r["atoms"]) for ev in recent):
                lifts.append(r["lift"])
        return lifts

    pre = match_lifts(pm.rules)
    sup = match_lifts(pm.suppressors)
    n_hist_ai = sum(1 for e in s["history"] if e.get("event_type") == "llm_usage")
    rows.append({
        "y": s["label"],
        "n_pre": len(pre), "max_pre_lift": max(pre) if pre else 0.0,
        "n_sup": len(sup), "min_sup_lift": min(sup) if sup else 1.0,
        "n_hist_ai": n_hist_ai, "n_hist": len(s["history"]),
    })

y = np.array([r["y"] for r in rows])
feats = ["n_pre", "max_pre_lift", "n_sup", "min_sup_lift", "n_hist_ai", "n_hist"]
X = np.array([[r[f] for f in feats] for r in rows], dtype=float)


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


print(f"n={len(y)}, 正例率={y.mean():.3f}\n单特征 AUC（>0.5 = 特征越大越像正例）:")
for i, f in enumerate(feats):
    print(f"  {f:<14} AUC={auc(X[:, i], y):.3f}")

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

Xs = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)
proba = cross_val_predict(LogisticRegression(max_iter=1000), Xs, y, cv=5,
                          method="predict_proba")[:, 1]
print(f"\n逻辑回归组合（5折CV）AUC = {auc(proba, y):.3f}")

for cond, name in [(X[:, 0] > 0, "前兆命中"), (X[:, 2] > 0, "抑制命中"),
                   ((X[:, 0] == 0) & (X[:, 2] == 0), "无命中")]:
    if cond.sum():
        print(f"  {name}: n={int(cond.sum())}, 正例率={y[cond].mean():.3f}")

print("\n历史AI事件数分箱正例率:")
for lo, hi in [(0, 0), (1, 2), (3, 5), (6, 99)]:
    m = (X[:, 4] >= lo) & (X[:, 4] <= hi)
    if m.sum():
        print(f"  hist_ai∈[{lo},{hi}]: n={int(m.sum())}, 正例率={y[m].mean():.3f}")
