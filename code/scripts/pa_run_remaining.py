#!/usr/bin/env python3
"""Runs the remaining ProAgentBench experiments in sequence (resumable)."""
from __future__ import annotations

import io
import subprocess
import sys
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str], title: str):
    print("\n" + "=" * 72, flush=True)
    print(f">>> {title}", flush=True)
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(ROOT))
    print(f"<<< {title} exit={r.returncode} {time.time()-t0:.0f}s", flush=True)
    if r.returncode != 0:
        print(f"[WARN] 失败，继续后续（可重跑本脚本续）", flush=True)
    return r.returncode


def main():
    eval_base = [
        PY, "scripts/pa_run_eval.py",
        "--model", "qwen3-max-2025-09-23",
        "--method", "zeroshot", "--n", "0", "--seed", "0",
        "--protocol", "paperd", "--workers", "3", "--no-semsim",
    ]

    # 1 LOUO train + mine
    run([PY, "scripts/ga_sae_run_louo.py"], "B1 LOUO SIMPL train")
    run([PY, "scripts/ga_sae_mine_patterns.py",
         "--ckpt-dir", str(ROOT / "outputs/proagent/ga_sae_louo"),
         "--split", "louo"], "B2 LOUO pattern cards")

    # 2 time7030 KG
    run(eval_base + ["--split", "time7030_test", "--memory", "kg"],
        "A3 time7030 KG")

    # 3 LOUO Arch on official_test
    run(eval_base + ["--split", "official_test", "--memory", "arch-louo"],
        "B4 official_test Arch-LOUO")
    run(eval_base + ["--split", "official_test", "--memory", "none"],
        "B3 official_test ZS confirm")

    # 4 ablations
    run(eval_base + ["--split", "time7030_test", "--memory", "arch-no-intent"],
        "D1 Arch no-intent")
    run(eval_base + ["--split", "time7030_test", "--memory", "arch-prior-only"],
        "D3 Arch prior-only")

    # 5 masked
    run([PY, "scripts/ga_sae_masked_pipeline.py"], "D2 masked embed+train")
    run(eval_base + ["--split", "time7030_test", "--memory", "arch-masked"],
        "D2 Arch masked eval")

    # 6 qwen3-8b
    e8 = [
        PY, "scripts/pa_run_eval.py",
        "--model", "qwen3-8b", "--method", "zeroshot", "--n", "0", "--seed", "0",
        "--protocol", "paperd", "--workers", "3", "--no-semsim",
        "--split", "time7030_test",
    ]
    run(e8 + ["--memory", "none"], "C1 qwen3-8b ZS")
    run(e8 + ["--memory", "arch"], "C1 qwen3-8b Arch")

    # 7 CoT
    cot = [
        PY, "scripts/pa_run_eval.py",
        "--model", "qwen3-max-2025-09-23", "--method", "cot", "--n", "0", "--seed", "0",
        "--protocol", "paperd", "--workers", "3", "--no-semsim",
        "--split", "time7030_test",
    ]
    run(cot + ["--memory", "none"], "C2 CoT ZS")
    run(cot + ["--memory", "arch"], "C2 CoT Arch")

    # 8 offline stats
    run([PY, "scripts/pa_offline_stats.py"], "A6/C3 McNemar+SemSim+cold")

    print("\n全部步骤已调度完毕。请检查 outputs/proagent/*_metrics.json")


if __name__ == "__main__":
    main()
