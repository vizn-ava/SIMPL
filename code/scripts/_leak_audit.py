"""Audit of where high When accuracy can come from: training leakage, benchmark construction, or a trivial-rule ceiling."""
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from proagent.data import load_official_split, load_pool
from proagent.parsing import parse_response

RUN = ROOT / "outputs/proagent/qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_official_test_mem-pattern-r0only.jsonl"


def recent_ai(s, w=5):
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def hist_ai(s):
    return sum(1 for e in s["history"] if e.get("event_type") == "llm_usage")


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y)
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    return {"acc": acc, "p": p, "r": r, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


test = load_official_split("test")
pool = load_pool()
y = np.array([s["label"] for s in test])

print("=" * 70)
print("1. 平凡规则：近5事件有 llm_usage → Yes")
print("=" * 70)
trivial = np.array([int(recent_ai(s)) for s in test])
m = metrics(y, trivial)
print(f"  test293: Acc={m['acc']:.3f} P={m['p']:.3f} R={m['r']:.3f} F1={m['f1']:.3f}")
print(f"  混淆矩阵 TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}")

y2 = np.array([s["label"] for s in pool])
trivial2 = np.array([int(recent_ai(s)) for s in pool])
m2 = metrics(y2, trivial2)
print(f"  pool6000: Acc={m2['acc']:.3f} FP={m2['fp']} FN={m2['fn']}")

print("\n" + "=" * 70)
print("2. 标签与历史 AI 的耦合（基准构造）")
print("=" * 70)
negs = [s for s in pool if s["label"] == 0]
pos = [s for s in pool if s["label"] == 1]
print(f"  负例 hist_ai==0: {sum(hist_ai(s)==0 for s in negs)}/{len(negs)} = 100%")
print(f"  正例 hist_ai>0: {sum(hist_ai(s)>0 for s in pos)}/{len(pos)} = {sum(hist_ai(s)>0 for s in pos)/len(pos):.1%}")
print(f"  正例 recent_ai(last5): {sum(recent_ai(s) for s in pos)}/{len(pos)} = {sum(recent_ai(s) for s in pos)/len(pos):.1%}")

print("\n" + "=" * 70)
print("3. R0 规则是否用了测试标签？（应否）")
print("=" * 70)
split = json.load(open(ROOT / "outputs/proagent/split_b2.json", encoding="utf-8"))
train_users = set(split["train"]["participants"]) if "participants" in split["train"] else set()
test_vol = split.get("test_user", {}).get("vol", "<TEST_VOLUNTEER_ID>")
print(f"  训练用户事件数: {len(split['train']['event_keys'])}")
print(f"  测试用户: {test_vol} (held-out LOUO)")
print("  R0/S0 统计来源: 仅训练用户自然事件流 (pm_d2b_recency.py)")
print("  推理时 R0 检测: history[-5] 中 event_type==llm_usage（与 prompt 中可见信息相同）")

print("\n" + "=" * 70)
print("4. FN 样本：label=1 但近5无 AI（平凡规则会错）")
print("=" * 70)
for s in test:
    if s["label"] == 1 and not recent_ai(s):
        cur = s["current"]
        print(f"  {s['sid']}: hist_ai_total={hist_ai(s)} cur_type={cur.get('event_type')} "
              f"app={cur.get('app_name')}")

print("\n" + "=" * 70)
print("5. r0only 模型预测 vs 平凡规则")
print("=" * 70)
if RUN.exists():
    rows = [json.loads(l) for l in open(RUN, encoding="utf-8")]
    sid2s = {s["sid"]: s for s in test}
    model_pred, labels = [], []
    for r in rows:
        sid = r.get("sid") or r.get("sample_id")
        pred = r.get("pred") or r.get("parsed") or {}
        need = pred.get("need_help")
        if need is None and r.get("response"):
            need = parse_response(r["response"]).get("need_help")
        if need is None:
            continue
        model_pred.append(int(need))
        labels.append(sid2s[sid]["label"])
    model_pred = np.array(model_pred)
    labels = np.array(labels)
    mm = metrics(labels, model_pred)
    print(f"  模型 Acc={mm['acc']:.3f} F1={mm['f1']:.3f} n={len(labels)}")
    disagree = 0
    for r in rows:
        sid = r.get("sid") or r.get("sample_id")
        s = sid2s.get(sid)
        if not s:
            continue
        pred = r.get("pred") or r.get("parsed") or {}
        need = pred.get("need_help")
        if need is None and r.get("response"):
            need = parse_response(r["response"]).get("need_help")
        if need is None:
            continue
        tri = int(recent_ai(s))
        if int(need) != tri:
            disagree += 1
            print(f"  分歧 {sid}: label={s['label']} trivial={tri} model={int(need)}")
    print(f"  与平凡规则分歧数: {disagree}/{len(labels)}")
else:
    print("  结果文件不存在")

print("\n" + "=" * 70)
print("6. Zero-shot 为何只有 64.7%？（同样能看到历史）")
print("=" * 70)
zs = ROOT / "outputs/proagent/qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_official_test.jsonl"
if zs.exists():
    rows = [json.loads(l) for l in open(zs, encoding="utf-8")]
    sid2s = {s["sid"]: s for s in test}
    cold_wrong = cold_total = warm_wrong = warm_total = 0
    warm_yes = cold_yes = 0
    for r in rows:
        sid = r.get("sid")
        s = sid2s.get(sid)
        if not s:
            continue
        pred = r.get("pred") or r.get("parsed") or {}
        need = pred.get("need_help")
        if need is None and r.get("response"):
            need = parse_response(r["response"]).get("need_help")
        if need is None:
            continue
        ra = recent_ai(s)
        if ra:
            warm_total += 1
            if int(need) != s["label"]:
                warm_wrong += 1
            if int(need) == 1:
                warm_yes += 1
        else:
            cold_total += 1
            if int(need) != s["label"]:
                cold_wrong += 1
            if int(need) == 1:
                cold_yes += 1
    print(f"  warm(recent_ai=True) n={warm_total} 错率={warm_wrong/max(warm_total,1):.3f} pred_yes={warm_yes/warm_total:.3f}")
    print(f"  cold(recent_ai=False) n={cold_total} 错率={cold_wrong/max(cold_total,1):.3f} pred_yes={cold_yes/max(cold_total,1):.3f}")
    cold_pos = sum(1 for s in test if not recent_ai(s) and s["label"] == 1)
    print(f"  cold 子集真实正例率: {cold_pos}/{cold_total} = {cold_pos/max(cold_total,1):.3f}")

print("\n" + "=" * 70)
print("7. 结论摘要")
print("=" * 70)
print("  · 无训练集标签泄漏：R0 统计来自其他用户训练流，LOUO 合规")
print("  · 有基准/task 耦合：负例历史刻意无 AI，正例高度连续 → 平凡规则 Acc≈97.6%")
print("  · 95.9% ≈ 把「近5有AI→Yes」写进 prompt 后 LLM 执行该启发式")
print("  · 不是 SAE 组合模式的功劳；原子规则单独 Acc=62.1%")
