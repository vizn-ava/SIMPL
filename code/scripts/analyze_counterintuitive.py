"""Exploratory tests of literature-inspired hypotheses on segment timelines (persistence, long-range AI use, task switching)."""
from __future__ import annotations

import sys
from math import log
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.load_events import load_all_events  # noqa: E402
from src.segment import build_segments  # noqa: E402

CMP = ROOT / "outputs" / "_compare"
LIVE = ROOT / "outputs" / "torch_dict"
OUT = []


def log_(s=""):
    OUT.append(str(s))
    print(s)


def cfg_dir(L, K):
    return LIVE if (L == 32 and K == 32) else (CMP / (f"K{K}" if L == 32 else f"L{L}_K{K}"))


def build(L, K):
    events = load_all_events()
    seg = build_segments(events, segment_length=L)
    seg["t0"] = pd.to_datetime(seg["start_time_first"])
    sa = pd.read_csv(cfg_dir(L, K) / "segment_atoms.csv")
    df = seg.merge(sa, on=["segment_id", "participant", "segment_local_idx"], how="inner")
    df = df.sort_values(["participant", "segment_local_idx"]).reset_index(drop=True)
    return df


def coef_entropy(s):
    v = np.array([float(x) for x in str(s).split(",")])
    v = v / v.sum()
    return -np.sum(v * np.log(v + 1e-12)) / log(len(v))


def hyp_stickiness(df):
    log_("## 假设1：行为是“黏”的还是“碎片化”的？（自转移 vs 随机）")
    obs, base = [], []
    for p, g in df.groupby("participant"):
        a = g["top1_atom"].to_numpy()
        if len(a) < 5:
            continue
        obs.append(np.mean(a[:-1] == a[1:]))
        freq = pd.Series(a).value_counts(normalize=True)
        base.append((freq ** 2).sum())
    o, b = np.mean(obs), np.mean(base)
    log_(f"观测自转移率(相邻段主原子相同) = {o:.3f}；随机期望 = {b:.3f}；倍数 = {o/b:.2f}×")
    log_(f"→ {'黏性远高于随机：行为是“成块”持续的，并非逐段碎片化' if o/b>1.3 else '接近随机'}\n")
    return o, b


def hyp_llm_autocorr(df):
    log_("## 假设2：AI 使用是“长程/成簇”的吗？（llm_ratio 自相关 vs 打乱）")
    lags = [1, 2, 3, 5, 8]
    real = {l: [] for l in lags}
    for p, g in df.groupby("participant"):
        x = g["llm_ratio"].to_numpy()
        if len(x) < 12 or np.std(x) < 1e-6:
            continue
        for l in lags:
            if len(x) > l:
                c = np.corrcoef(x[:-l], x[l:])[0, 1]
                if not np.isnan(c):
                    real[l].append(c)
    rng = np.random.default_rng(0)
    shuf = []
    for p, g in df.groupby("participant"):
        x = g["llm_ratio"].to_numpy()
        if len(x) < 12 or np.std(x) < 1e-6:
            continue
        y = x.copy()
        rng.shuffle(y)
        c = np.corrcoef(y[:-1], y[1:])[0, 1]
        if not np.isnan(c):
            shuf.append(c)
    log_(f"{'lag':>4}{'自相关均值':>12}")
    for l in lags:
        log_(f"{l:>4}{np.mean(real[l]):>12.3f}")
    log_(f"打乱后 lag1 基线 = {np.mean(shuf):.3f}")
    log_("→ 若 lag1 明显>打乱、且 lag>1 仍为正，说明 AI 使用成簇且有长程记忆\n")


def hyp_ai_then_switch(df):
    log_("## 假设3：用了 AI 之后，下一段更可能“换任务”还是“接着干”？")
    med = df["llm_ratio"].median()
    sw_hi, sw_lo = [], []
    for p, g in df.groupby("participant"):
        a = g["top1_atom"].to_numpy()
        lr = g["llm_ratio"].to_numpy()
        for t in range(len(a) - 1):
            switched = int(a[t] != a[t + 1])
            (sw_hi if lr[t] > med else sw_lo).append(switched)
    log_(f"前一段高AI → 下段换任务概率 = {np.mean(sw_hi):.3f} (n={len(sw_hi)})")
    log_(f"前一段低AI → 下段换任务概率 = {np.mean(sw_lo):.3f} (n={len(sw_lo)})")
    log_(f"→ {'高AI后更倾向换任务（AI=收尾/碎片化触发）' if np.mean(sw_hi)>np.mean(sw_lo)+0.02 else ('高AI后更倾向接着干（AI=深入推进）' if np.mean(sw_lo)>np.mean(sw_hi)+0.02 else '无明显差异')}\n")


def hyp_ai_diversity(df):
    log_("## 假设4：高 AI 段是更“专注”还是更“多任务发散”？（top5系数熵）")
    df = df.copy()
    df["ent"] = df["top_coefs"].map(coef_entropy)
    med = df["llm_ratio"].median()
    hi = df[df["llm_ratio"] > med]["ent"]
    lo = df[df["llm_ratio"] <= med]["ent"]
    c = np.corrcoef(df["llm_ratio"], df["ent"])[0, 1]
    log_(f"高AI段 主原子熵均值 = {hi.mean():.3f}；低AI段 = {lo.mean():.3f}；corr(llm,熵) = {c:.3f}")
    log_(f"→ {'高AI段更发散（多任务，支持 brain-fry）' if hi.mean()>lo.mean()+0.01 else ('高AI段更专注（熵更低）' if lo.mean()>hi.mean()+0.01 else '无差异')}\n")


def main():
    for L, K in [(32, 32), (8, 64)]:
        log_(f"==================== L={L} / K={K} ====================")
        df = build(L, K)
        log_(f"段数 {len(df)}\n")
        hyp_stickiness(df)
        hyp_llm_autocorr(df)
        hyp_ai_then_switch(df)
        hyp_ai_diversity(df)
    (CMP / "counterintuitive.txt").write_text("\n".join(OUT), encoding="utf-8")
    log_(f"[saved] {CMP/'counterintuitive.txt'}")


if __name__ == "__main__":
    main()
