#!/usr/bin/env python3
"""Batch sweep over L x K for the early pipeline (including LLM labeling and pattern mining).

Usage:
    python scripts/batch_LK.py                 # L in {8,16} x K in {32,64,128,512}"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config.py"
PY = sys.executable

L_LIST = [8, 16]
K_LIST = [32, 64, 128, 512]


def set_config(L: int | None = None, K: int | None = None):
    txt = CONFIG.read_text(encoding="utf-8")
    if L is not None:
        txt = re.sub(r"SEGMENT_LENGTH = \d+", f"SEGMENT_LENGTH = {L}", txt)
    if K is not None:
        txt = re.sub(r"DICT_RANK = \d+", f"DICT_RANK = {K}", txt)
    CONFIG.write_text(txt, encoding="utf-8")


def run(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.run([PY] + cmd, cwd=ROOT).returncode


def snapshot(dst_name: str):
    dst = ROOT / "outputs" / "_compare" / dst_name
    dst.mkdir(parents=True, exist_ok=True)
    src = ROOT / "outputs" / "torch_dict"
    for f in src.glob("*.csv"):
        shutil.copy(f, dst)
    for name in ["atom_labels.json", "dict_train_meta.json"]:
        p = src / name
        if p.exists():
            shutil.copy(p, dst)
    meta = ROOT / "outputs" / "T_global_meta.json"
    if meta.exists():
        shutil.copy(meta, dst)
    print(f"[snapshot] -> {dst}", flush=True)


def main():
    t0 = time.time()
    done, failed = [], []
    for L in L_LIST:
        set_config(L=L, K=K_LIST[0])
        print(f"\n========== L={L} 数据切分 ==========", flush=True)
        if run(["scripts/run_pipeline.py", "--skip-embed"]) != 0:
            print(f"[FAIL] L={L} 数据阶段失败，跳过该 L", flush=True)
            failed.append(f"L{L}-data")
            continue
        for K in K_LIST:
            tag = f"L{L}_K{K}"
            print(f"\n========== {tag} 完整 pipeline ==========", flush=True)
            set_config(L=L, K=K)
            rc = run(["research/run_all.py", "--from", "dict", "--skip-embed"])
            if rc != 0:
                print(f"[FAIL] {tag} 失败（rc={rc}）", flush=True)
                failed.append(tag)
                continue
            snapshot(tag)
            done.append(tag)

    print("\n========== 恢复 L=32, K=32 主配置 ==========", flush=True)
    set_config(L=32, K=32)
    run(["scripts/run_pipeline.py", "--skip-embed"])
    run(["research/run_all.py", "--from", "dict", "--skip-embed"])

    dt = (time.time() - t0) / 60
    print(f"\n[ALL DONE] 用时 {dt:.1f} 分钟；成功 {done}；失败 {failed}", flush=True)


if __name__ == "__main__":
    main()
