"""McNemar paired tests: pattern-rule memory versus zero-shot and KG (When, official 293-sample test set)."""
import io
import json
import sys
from math import comb
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT
from proagent.data import load_official_split

D = OUTPUT_ROOT / "proagent"
label = {s["sid"]: s["label"] for s in load_official_split("test")}


def load(name):
    preds = {}
    for line in open(D / name, encoding="utf-8"):
        rec = json.loads(line)
        p = rec["pred"].get("need_help")
        preds[rec["sid"]] = 0 if p is None else int(p)
    return preds


def mcnemar(a, b):
    n01 = n10 = 0
    for sid, y in label.items():
        if sid not in a or sid not in b:
            continue
        ca, cb = int(a[sid] == y), int(b[sid] == y)
        if ca and not cb:
            n01 += 1
        elif cb and not ca:
            n10 += 1
    n = n01 + n10
    p = sum(comb(n, k) for k in range(min(n01, n10) + 1)) * 2 / 2 ** n if n else 1.0
    return n01, n10, min(p, 1.0)


pm = load("qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_official_test_mem-pattern.jsonl")
zs = load("qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_official_test.jsonl")
kg = load("qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_official_test_mem-kg.jsonl")

for name, other in [("Zero-shot", zs), ("KG", kg)]:
    n01, n10, p = mcnemar(other, pm)
    print(f"PatternMem vs {name:<10} 对方对/我错={n01:<4} 我对/对方错={n10:<4} McNemar p={p:.2e}")
