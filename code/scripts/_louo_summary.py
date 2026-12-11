"""Summary over the LOUO users: zero-shot versus SIMPL-LOUO When/What metrics with McNemar tests."""
import io
import json
import sys
from math import comb
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT
from proagent.data import load_pool

D = OUTPUT_ROOT / "proagent"
label = {s["sid"]: s["label"] for s in load_pool()}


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


USERS = [
    ("P01", "user-P01"),
    ("P05", "user-P05"),
]
for uname, tag in USERS:
    zs = load(f"qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_{tag}.jsonl")
    ar = load(f"qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_{tag}_mem-arch-custom.jsonl")
    n01, n10, p = mcnemar(zs, ar)
    mz = json.load(open(D / f"qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_{tag}_metrics.json", encoding="utf-8"))
    ma = json.load(open(D / f"qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_{tag}_mem-arch-custom_metrics.json", encoding="utf-8"))
    print(f"== {uname} (n={mz['when']['n']}) ==")
    print(f"  ZS  : Acc={mz['when']['accuracy']*100:.1f} F1={mz['when']['f1']*100:.1f} "
          f"Intent={mz['intent']['intent_acc']*100:.1f} SemSim={mz['semsim']['sem_sim']:.3f}")
    print(f"  Arch: Acc={ma['when']['accuracy']*100:.1f} F1={ma['when']['f1']*100:.1f} "
          f"Intent={ma['intent']['intent_acc']*100:.1f} SemSim={ma['semsim']['sem_sim']:.3f}")
    print(f"  McNemar: ZS对/Arch错={n01} Arch对/ZS错={n10} p={p:.2e}")
