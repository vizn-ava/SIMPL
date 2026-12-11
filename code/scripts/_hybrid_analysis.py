#!/usr/bin/env python3
"""Hybrid system (kNN prior with SIMPL cards) versus the SIMPL and TopK priors: McNemar tests and cold-start results."""
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
RUNS = {
    "ZS": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test.jsonl",
    "GA-Arch": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch.jsonl",
    "TopK-Arch": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-custom_topk.jsonl",
    "Hybrid": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-hybrid.jsonl",
}


def load_preds(fn):
    out = {}
    for line in open(PA / fn, encoding="utf-8"):
        try:
            r = json.loads(line)
            out[r["sid"]] = r["pred"].get("need_help")
        except json.JSONDecodeError:
            continue
    return out


def mcnemar(a, b, y):
    b01 = sum(1 for x, z, t in zip(a, b, y) if (x == t) and (z != t))
    b10 = sum(1 for x, z, t in zip(a, b, y) if (x != t) and (z == t))
    if b01 + b10 == 0:
        return 0.0, 1.0
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    from math import erf, sqrt
    p = 1 - erf(sqrt(chi2 / 2))
    return chi2, p


def prf(pred, y):
    pred, y = np.asarray(pred), np.asarray(y)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = float((pred == y).mean())
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    return acc, p, r, f1


def recent_ai(s, w=5):
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def main():
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}
    preds = {k: load_preds(v) for k, v in RUNS.items()}
    sids = sorted(set.intersection(*(set(p) for p in preds.values())))
    y = [sid2[s]["label"] for s in sids]
    cold = np.array([not recent_ai(sid2[s]) for s in sids])
    print(f"common sids={len(sids)} cold={int(cold.sum())}")

    vec = {k: [preds[k].get(s) if preds[k].get(s) is not None else 1 - sid2[s]["label"]
               for s in sids] for k in preds}

    print(f"\n{'run':<10} {'Acc':>6} {'P':>6} {'R':>6} {'F1':>6} | cold Acc/F1")
    for k in RUNS:
        a, p, r, f1 = prf(vec[k], y)
        ca, cp, cr, cf1 = prf(np.asarray(vec[k])[cold], np.asarray(y)[cold])
        print(f"{k:<10} {a*100:6.1f} {p*100:6.1f} {r*100:6.1f} {f1*100:6.1f} | "
              f"{ca*100:.1f}/{cf1*100:.1f}")

    for a, b in (("Hybrid", "GA-Arch"), ("Hybrid", "TopK-Arch"), ("Hybrid", "ZS")):
        chi2, p = mcnemar(vec[a], vec[b], y)
        print(f"McNemar {a} vs {b}: chi2={chi2:.1f} p={p:.2e}")

    yc = np.asarray(y)[cold]
    pos_idx = np.where(yc == 1)[0]
    neg_idx = np.where(yc == 0)[0]
    print(f"\ncold balanced (n_pos={len(pos_idx)}, 10 seeds):")
    for k in RUNS:
        vk = np.asarray(vec[k])[cold]
        accs, f1s = [], []
        rng = np.random.default_rng(0)
        for _ in range(10):
            samp = np.concatenate([pos_idx, rng.choice(neg_idx, len(pos_idx), replace=False)])
            a, p, r, f1 = prf(vk[samp], yc[samp])
            accs.append(a)
            f1s.append(f1)
        print(f"  {k:<10} Acc={np.mean(accs)*100:.1f}±{np.std(accs)*100:.1f} "
              f"F1={np.mean(f1s)*100:.1f}")


if __name__ == "__main__":
    main()
