"""1:1 class-balanced re-evaluation that resamples existing temporal 70/30 predictions (no new LLM calls), for the full test set and the cold-start subset."""
import io, json, sys, random
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"<PROJECT_ROOT>")
import numpy as np
from proagent.data import load_pool
from proagent.metrics import when_metrics

SEEDS = list(range(10))
ROOT = Path(r"<PROJECT_ROOT>")
FILES = {
    "ZS": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test.jsonl",
    "KG": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-kg.jsonl",
    "Arch": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch.jsonl",
}


def recent_ai(s, w=5):
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


pool = load_pool()
sid2 = {s["sid"]: s for s in pool}
by = {}
for s in pool:
    by.setdefault(s["user"], []).append(s)
test = []
for ss in by.values():
    ss = sorted(ss, key=lambda x: x["timestamp"])
    test.extend(ss[int(len(ss) * 0.7):])
test_sids = {s["sid"] for s in test}
cold_sids = {s["sid"] for s in test if not recent_ai(s)}

preds = {}
for tag, fname in FILES.items():
    d = {}
    for line in open(ROOT / fname, encoding="utf-8"):
        r = json.loads(line)
        d[r["sid"]] = r["pred"].get("need_help")
    preds[tag] = d

def eval_subset(sids):
    out = {}
    for tag in FILES:
        rows = [{"label": sid2[sid]["label"], "pred_need_help": preds[tag].get(sid)}
                for sid in sids]
        m = when_metrics(rows)
        out[tag] = m
    return out

def balanced_runs(sid_pool, keep_label):
    keep = [sid for sid in sid_pool if sid2[sid]["label"] == keep_label]
    other = [sid for sid in sid_pool if sid2[sid]["label"] != keep_label]
    agg = {tag: {k: [] for k in ("accuracy", "precision", "recall", "f1")} for tag in FILES}
    for seed in SEEDS:
        rng = random.Random(seed)
        sampled = rng.sample(other, len(keep))
        res = eval_subset(keep + sampled)
        for tag, m in res.items():
            for k in agg[tag]:
                agg[tag][k].append(m[k])
    return len(keep), agg

def report(title, n_side, agg):
    print(f"\n== {title} (1:1, {n_side} pos + {n_side} neg, {len(SEEDS)} seeds) ==")
    print(f"{'method':6s} {'Acc':>12s} {'P':>12s} {'R':>12s} {'F1':>12s}")
    for tag, ms in agg.items():
        cells = []
        for k in ("accuracy", "precision", "recall", "f1"):
            v = np.array(ms[k]) * 100
            cells.append(f"{v.mean():5.1f}±{v.std():4.1f}")
        print(f"{tag:6s} " + " ".join(f"{c:>12s}" for c in cells))

print("== 原口径对照 ==")
for name, sids in [("full test", test_sids), ("cold", cold_sids)]:
    res = eval_subset(sids)
    npos = sum(1 for sid in sids if sid2[sid]["label"] == 1)
    print(f"[{name}] n={len(sids)} pos={npos}")
    for tag, m in res.items():
        print(f"  {tag:5s} Acc={m['accuracy']*100:.1f} P={m['precision']*100:.1f} "
              f"R={m['recall']*100:.1f} F1={m['f1']*100:.1f}")

n1, agg1 = balanced_runs(test_sids, keep_label=0)
report("Full test balanced", n1, agg1)

n2, agg2 = balanced_runs(cold_sids, keep_label=1)
report("Cold-start balanced", n2, agg2)

out = {
    "full_balanced": {t: {k: list(v) for k, v in ms.items()} for t, ms in agg1.items()},
    "cold_balanced": {t: {k: list(v) for k, v in ms.items()} for t, ms in agg2.items()},
    "n_full_side": n1, "n_cold_side": n2, "seeds": SEEDS,
}
with open(ROOT / "balanced_eval.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("\nsaved -> outputs/proagent/balanced_eval.json")
