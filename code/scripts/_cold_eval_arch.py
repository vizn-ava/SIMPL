import io, json, sys
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"<PROJECT_ROOT>")
from proagent.data import load_pool
from proagent.metrics import when_metrics, intent_accuracy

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
print("cold", len(cold), "pos", sum(1 for s in test if s["sid"] in cold and s["label"] == 1))

root = Path(r"<PROJECT_ROOT>")
for tag, fname in [
    ("Zero-shot", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test.jsonl"),
    ("ArchMemory", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch.jsonl"),
]:
    rows = []
    for line in open(root / fname, encoding="utf-8"):
        r = json.loads(line)
        if r["sid"] not in cold:
            continue
        s = sid2[r["sid"]]
        p = r["pred"]
        rows.append({
            "label": s["label"], "intent": s["intent"], "queries": s.get("queries"),
            "pred_need_help": p.get("need_help"), "pred_intent": p.get("intent"),
            "pred_query": p.get("query"),
        })
    m = when_metrics(rows)
    mi = intent_accuracy(rows)
    print(f"{tag}: cold When Acc={m['accuracy']:.3f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} F1={m['f1']:.3f} | Intent={mi['intent_acc']:.3f} (n={mi['n']})")
