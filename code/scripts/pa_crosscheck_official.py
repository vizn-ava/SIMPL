#!/usr/bin/env python3
"""Cross-checks per-sample results of the official inference.py against the official evaluator and this re-implementation."""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, r"<PROJECT_ROOT>")

from proagent.metrics import intent_metrics_official, when_metrics  # noqa: E402
from proactive_env import evaluate_predictions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    args = ap.parse_args()

    data = json.load(open(args.result, encoding="utf-8"))
    results = data["results"]
    print(f"官方结果文件: {Path(args.result).name}  n={len(results)}  "
          f"config={data['config']['memory_model']}+{data['config']['action_model']}")

    m_env = evaluate_predictions(
        [r["gt_help"] for r in results],
        [r["need_help"] for r in results],
        [r["gt_intention"] for r in results],
        [r["intention"] for r in results],
    )

    rows = [{
        "label": 1 if r["gt_help"] else 0,
        "intent": r["gt_intention"] or None,
        "queries": ["x"],
        "pred_need_help": 1 if r["need_help"] else 0,
        "pred_intent": r["intention"],
    } for r in results]
    m_when = when_metrics([{"label": x["label"], "pred_need_help": x["pred_need_help"]} for x in rows])
    m_int = intent_metrics_official(rows)

    h = m_env["help"]
    i = m_env["intention"]
    print("\n{:<26}{:>10}{:>10}".format("指标", "官方复原版", "proagent版"))
    for k, a, b in [
        ("When Accuracy", h["accuracy"], m_when["accuracy"]),
        ("When Precision", h["precision"], m_when["precision"]),
        ("When Recall", h["recall"], m_when["recall"]),
        ("When F1", h["f1"], m_when["f1"]),
        ("Intent Acc (GT正例)", i["accuracy"], m_int["intent_acc"]),
        ("Intent macro-F1", i["f1"], m_int["macro_f1"]),
        ("Intent N", i["samples"], m_int["n"]),
    ]:
        ok = "一致" if abs(float(a) - float(b)) < 1e-9 else "!!! 不一致"
        print(f"{k:<26}{a:>10.4f}{b:>10.4f}   {ok}")

    n_yes = sum(1 for r in results if r["need_help"])
    n_parse_fail = sum(1 for r in results if not r.get("action_parse_ok", True))
    mem_ms = sorted(r["memory_time_ms"] for r in results)
    act_ms = sorted(r["action_time_ms"] for r in results)
    print(f"\npipeline 画像: yes率={n_yes/len(results):.1%}  解析失败={n_parse_fail}  "
          f"memory中位={mem_ms[len(mem_ms)//2]:.0f}ms  action中位={act_ms[len(act_ms)//2]:.0f}ms")
    empty_mem = sum(1 for r in results if not (r.get("memory_summary") or "").strip())
    print(f"memory 摘要为空: {empty_mem}")


if __name__ == "__main__":
    main()
