"""Time analysis of segments: duration, time-of-day and weekday effects, and drift."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.load_events import load_all_events  # noqa: E402
from src.segment import build_segments  # noqa: E402

CMP = ROOT / "outputs" / "_compare"
LIVE = ROOT / "outputs" / "torch_dict"
OUT = []


def log(s=""):
    OUT.append(str(s))
    print(s)


def seg_time_table(events, L):
    seg = build_segments(events, segment_length=L)
    seg["t0"] = pd.to_datetime(seg["start_time_first"])
    seg["t1"] = pd.to_datetime(seg["end_time_last"])
    seg["dur_min"] = (seg["t1"] - seg["t0"]).dt.total_seconds() / 60.0
    seg["hour"] = seg["t0"].dt.hour
    seg["dow"] = seg["t0"].dt.dayofweek  # 0=Mon
    seg["date"] = seg["t0"].dt.normalize()
    return seg


def cfg_dir(L, K):
    return LIVE if (L == 32 and K == 32) else CMP / (f"K{K}" if L == 32 else f"L{L}_K{K}")


def load_atoms(L, K):
    d = cfg_dir(L, K)
    sa = pd.read_csv(d / "segment_atoms.csv")[["segment_id", "top1_atom"]]
    lab = pd.read_csv(d / "atom_single_labeled.csv")
    m = dict(zip(lab["atom_id"], lab["label"]))
    sa["label"] = sa["top1_atom"].map(lambda i: m.get(int(i), f"原子{int(i)}"))
    return sa


def bucket(h):
    if 6 <= h < 12:
        return "上午(6-12)"
    if 12 <= h < 18:
        return "午后(12-18)"
    if 18 <= h < 24:
        return "晚间(18-24)"
    return "凌晨(0-6)"


def top_labels(df, n=3):
    vc = df["label"].value_counts().head(n)
    return "; ".join(f"{k}({v})" for k, v in vc.items())


def main():
    events = load_all_events()
    log(f"# 时间维度分析（事件 {len(events)}，志愿者 {events['participant'].nunique()}）\n")

    log("## 1. 段真实时长（分钟）随 L")
    log(f"{'L':>4}{'段数':>8}{'中位时长':>10}{'均值':>8}{'P25':>8}{'P75':>8}")
    segtabs = {}
    for L in [8, 16, 32]:
        seg = seg_time_table(events, L)
        segtabs[L] = seg
        d = seg["dur_min"]
        log(f"{L:>4}{len(seg):>8}{d.median():>10.1f}{d.mean():>8.1f}{d.quantile(.25):>8.1f}{d.quantile(.75):>8.1f}")
    log("")

    # ---- 2/3/4 atom-level by time, for selected configs ----
    for L, K in [(32, 32), (8, 64)]:
        seg = segtabs[L].merge(load_atoms(L, K), on="segment_id", how="inner")
        wk0 = seg["date"].min()
        seg["week"] = ((seg["date"] - wk0).dt.days // 7) + 1
        log(f"## 配置 L={L} / K={K}（段数 {len(seg)}）")

        log("### 2. 时段效应（按段起始小时）")
        log(f"{'时段':>12}{'段数':>7}{'LLM比':>8}  主导app / top原子")
        for b in ["上午(6-12)", "午后(12-18)", "晚间(18-24)", "凌晨(0-6)"]:
            sub = seg[seg["hour"].map(bucket) == b]
            if len(sub) == 0:
                continue
            app = sub["dominant_app"].mode().iloc[0] if len(sub) else ""
            log(f"{b:>12}{len(sub):>7}{sub['llm_ratio'].mean():>8.2f}  {app} | {top_labels(sub)}")
        log("")

        log("### 3. 星期效应（工作日 vs 周末）")
        for name, mask in [("工作日", seg["dow"] < 5), ("周末", seg["dow"] >= 5)]:
            sub = seg[mask]
            log(f"{name}: 段数 {len(sub)}, LLM比 {sub['llm_ratio'].mean():.2f}, top: {top_labels(sub)}")
        log("")

        log("### 4. 行为漂移（按周）")
        log(f"{'周':>4}{'段数':>7}{'LLM比':>8}  top原子")
        for w, sub in seg.groupby("week"):
            if len(sub) < 5:
                continue
            log(f"{w:>4}{len(sub):>7}{sub['llm_ratio'].mean():>8.2f}  {top_labels(sub, 2)}")
        log("")

    (CMP / "time_analysis.txt").write_text("\n".join(OUT), encoding="utf-8")
    log(f"[saved] {CMP/'time_analysis.txt'}")


if __name__ == "__main__":
    main()
