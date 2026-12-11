"""Intent confusion analysis: which category pairs the errors concentrate on."""
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT
from proagent.data import load_pool

pool = {s["sid"]: s for s in load_pool()}
run = sys.argv[1] if len(sys.argv) > 1 else "qwen3-max_zeroshot_n500_seed0"

pairs = []
for line in open(OUTPUT_ROOT / "proagent" / f"{run}.jsonl", encoding="utf-8"):
    rec = json.loads(line)
    s = pool.get(rec["sid"])
    if not s or s["label"] != 1 or not s["queries"]:
        continue
    pairs.append((s["intent"], rec["pred"].get("intent")))

print(f"run={run}  n={len(pairs)}  acc={sum(a == b for a, b in pairs) / len(pairs):.3f}")
print("\n错误 top15（真值 -> 预测）:")
errs = Counter((a, b) for a, b in pairs if a != b)
for (a, b), c in errs.most_common(15):
    print(f"  {a} -> {b}: {c}")
print("\n真值分布:", dict(Counter(a for a, _ in pairs).most_common()))
