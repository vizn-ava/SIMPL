import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
D = Path(r"outputs/proagent")
runs = [
    ("Zero-shot", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_metrics.json"),
    ("KG memory", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-kg_metrics.json"),
    ("GA-SAE (mainline)", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-how2_metrics.json"),
    ("GA-SAE + app-intent", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-kg_metrics.json"),
    ("ReLU-SAE prior", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-custom_relu_metrics.json"),
    ("TopK-SAE prior", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-custom_topk_metrics.json"),
    ("kNN hybrid", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-hybrid_metrics.json"),
]
print(f"{'系统':<22}{'Acc':>6}{'F1':>6}{'Intent':>8}{'SemSim':>8}")
for name, f in runs:
    p = D / f
    if not p.exists():
        print(f"{name:<22}  (无文件)")
        continue
    m = json.load(open(p, encoding="utf-8"))
    w, i = m["when"], m["intent"]
    ss = m.get("semsim", {}).get("sem_sim")
    ss = f"{ss:.3f}" if ss is not None else "--"
    print(f"{name:<22}{w['accuracy']*100:>6.1f}{w['f1']*100:>6.1f}"
          f"{i['intent_acc']*100:>8.1f}{ss:>8}")
