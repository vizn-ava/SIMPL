"""Sanity checks: TopK-prior cold start, prior-following rate, and a three-user LOUO comparison."""
import io, json, sys
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"<PROJECT_ROOT>")
import numpy as np
from proagent.data import load_pool
from proagent.metrics import when_metrics

ROOT = Path(r"<PROJECT_ROOT>")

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

def load_preds(fname):
    d = {}
    for line in open(ROOT / fname, encoding="utf-8"):
        r = json.loads(line)
        d[r["sid"]] = r["pred"].get("need_help")
    return d

print("== time7030 test: GA-Arch vs TopK-Arch ==")
ga = load_preds("qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch.jsonl")
tk = load_preds("qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-custom_topk.jsonl")
for tag, preds in [("GA-Arch", ga), ("TopK-Arch", tk)]:
    rows = [{"label": sid2[sid]["label"], "pred_need_help": p} for sid, p in preds.items() if sid in sid2]
    m = when_metrics(rows)
    crows = [{"label": sid2[sid]["label"], "pred_need_help": p} for sid, p in preds.items() if sid in cold]
    mc = when_metrics(crows)
    print(f"{tag}: Acc={m['accuracy']:.3f} F1={m['f1']:.3f} | cold Acc={mc['accuracy']:.3f} F1={mc['f1']:.3f} (n={len(crows)})")

# McNemar GA vs TopK
b = c = 0
for sid in ga:
    if sid not in tk or sid not in sid2:
        continue
    y = sid2[sid]["label"]
    g_ok = int(ga[sid] == y)
    t_ok = int(tk[sid] == y)
    if g_ok and not t_ok:
        b += 1
    elif t_ok and not g_ok:
        c += 1
from math import exp
chi = (abs(b - c) - 1) ** 2 / max(b + c, 1)
print(f"McNemar GA vs TopK: n01={b} n10={c} chi2={chi:.1f}")

print("\n== LOUO 三用户 ==")
runs = [
    ("P10(hg,293)", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_official_test.jsonl",
     "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_official_test_mem-arch-louo_hg.jsonl"),
    ("P12(468)", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_user-P12.jsonl",
     "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_user-P12_mem-arch-custom_louo.jsonl"),
    ("P06(298)", "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_user-P06.jsonl",
     "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_user-P06_mem-arch-custom_louo.jsonl"),
]
from proagent.data import load_official_split
off = {s["sid"]: s for s in load_official_split("test")}
lab = dict(sid2)
lab.update(off)

for tag, zs_f, ar_f in runs:
    try:
        zs, ar = load_preds(zs_f), load_preds(ar_f)
    except FileNotFoundError as e:
        print(tag, "missing:", e)
        continue
    rz = [{"label": lab[sid]["label"], "pred_need_help": p} for sid, p in zs.items() if sid in lab]
    ra = [{"label": lab[sid]["label"], "pred_need_help": p} for sid, p in ar.items() if sid in lab]
    mz, ma = when_metrics(rz), when_metrics(ra)
    # McNemar
    b = c = 0
    for sid in zs:
        if sid not in ar or sid not in lab:
            continue
        y = lab[sid]["label"]
        z_ok, a_ok = int(zs[sid] == y), int(ar[sid] == y)
        if z_ok and not a_ok:
            b += 1
        elif a_ok and not z_ok:
            c += 1
    chi = (abs(b - c) - 1) ** 2 / max(b + c, 1)
    print(f"{tag}: ZS Acc={mz['accuracy']:.3f} F1={mz['f1']:.3f} -> Arch Acc={ma['accuracy']:.3f} "
          f"F1={ma['f1']:.3f} | ΔAcc={ma['accuracy']-mz['accuracy']:+.3f} McNemar n01={b} n10={c} chi2={chi:.1f}")
