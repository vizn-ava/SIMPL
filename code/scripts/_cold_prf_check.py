import io, json, sys
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"<PROJECT_ROOT>")
from proagent.data import load_pool
from proagent.metrics import when_metrics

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
cold = {s["sid"] for s in test if not recent_ai(s)}
npos = sum(1 for s in test if s["sid"] in cold and s["label"] == 1)
print("cold n=", len(cold), "pos=", npos, "alwaysNo Acc=", round(1 - npos / len(cold), 3))

root = Path(r"<PROJECT_ROOT>")
for tag, fname in [
    ("ZS", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test.jsonl"),
    ("KG", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-kg.jsonl"),
    ("Arch", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch.jsonl"),
    ("Plain", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-plain.jsonl"),
]:
    rows = []
    for line in open(root / fname, encoding="utf-8"):
        r = json.loads(line)
        if r["sid"] not in cold:
            continue
        s = sid2[r["sid"]]
        rows.append({"label": s["label"], "pred_need_help": r["pred"].get("need_help")})
    m = when_metrics(rows)
    print(f"{tag}: Acc={m['accuracy']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
