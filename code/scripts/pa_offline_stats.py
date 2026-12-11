#!/usr/bin/env python3
"""Offline statistics from existing run files: McNemar tests, cold-start subset, and SemSim."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from proagent.metrics import EmbeddingCache, semantic_similarity, when_metrics  # noqa: E402

OUT = OUTPUT_ROOT / "proagent"


def load_preds(path: Path) -> dict[str, dict]:
    done = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        done[r["sid"]] = r["pred"]
    return done


def mcnemar(y, a, b):
    a_ok = (a == y)
    b_ok = (b == y)
    n01 = int((~a_ok & b_ok).sum())  # A wrong, B right
    n10 = int((a_ok & ~b_ok).sum())  # A right, B wrong
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "chi2": 0.0, "p": 1.0}
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    from math import erfc, sqrt
    z = abs(n01 - n10) / sqrt(n) if n else 0
    p = float(erfc(z / sqrt(2)))
    return {"n01": n01, "n10": n10, "chi2": float(chi2), "p_approx": p, "n_discordant": n}


def recent_ai(s, w=5):
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def time7030_test(pool):
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    out = []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        out.extend(ss[int(len(ss) * 0.7):])
    return out


def eval_pair(name_a, path_a, name_b, path_b, samples, tag=""):
    pa, pb = load_preds(path_a), load_preds(path_b)
    sids = [s["sid"] for s in samples if s["sid"] in pa and s["sid"] in pb]
    y = np.array([next(s["label"] for s in samples if s["sid"] == sid) for sid in sids])
    # faster: dict
    lab = {s["sid"]: s["label"] for s in samples}
    y = np.array([lab[sid] for sid in sids])
    a = np.array([pa[sid].get("need_help") for sid in sids], dtype=object)
    b = np.array([pb[sid].get("need_help") for sid in sids], dtype=object)
    # drop unparsed
    mask = np.array([(x is not None and y_ is not None) for x, y_ in zip(a, b)])
    # actually need_help None
    mask = np.array([pa[sid].get("need_help") is not None and pb[sid].get("need_help") is not None
                     for sid in sids])
    sids = [sid for sid, m in zip(sids, mask) if m]
    y = np.array([lab[sid] for sid in sids])
    a = np.array([int(pa[sid]["need_help"]) for sid in sids])
    b = np.array([int(pb[sid]["need_help"]) for sid in sids])
    ma = when_metrics([{"label": int(yi), "pred_need_help": int(ai)} for yi, ai in zip(y, a)])
    mb = when_metrics([{"label": int(yi), "pred_need_help": int(bi)} for yi, bi in zip(y, b)])
    mc = mcnemar(y, a, b)
    print(f"\n=== McNemar {name_a} vs {name_b} {tag} n={len(sids)} ===")
    print(f"  {name_a}: Acc={ma['accuracy']:.3f}")
    print(f"  {name_b}: Acc={mb['accuracy']:.3f}")
    print(f"  discordant n01(A错B对)={mc['n01']} n10(A对B错)={mc['n10']} "
          f"chi2={mc['chi2']:.2f} p≈{mc['p_approx']:.4g}")
    return {"a": name_a, "b": name_b, "tag": tag, "n": len(sids),
            "acc_a": ma["accuracy"], "acc_b": mb["accuracy"], **mc}


def cold_metrics(path, samples, tag):
    preds = load_preds(path)
    cold = [s for s in samples if not recent_ai(s) and s["sid"] in preds]
    rows = [{"label": s["label"], "pred_need_help": preds[s["sid"]].get("need_help")}
            for s in cold]
    m = when_metrics(rows)
    print(f"cold {tag}: n={m['n']} Acc={m['accuracy']:.3f} "
          f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
          f"pos={sum(s['label'] for s in cold)}")
    return {"tag": tag, **m, "n_pos": sum(s["label"] for s in cold)}


def semsim_from_jsonl(path, samples, tag):
    preds = load_preds(path)
    lab = {s["sid"]: s for s in samples}
    rows = []
    for sid, p in preds.items():
        if sid not in lab:
            continue
        s = lab[sid]
        rows.append({
            "label": s["label"], "intent": s["intent"], "queries": s["queries"],
            "pred_need_help": p.get("need_help"), "pred_intent": p.get("intent"),
            "pred_query": p.get("query"),
        })
    from src.qwen_embed import embed_texts
    cache = EmbeddingCache(OUT / "emb_cache.json",
                           lambda ts: embed_texts(ts, show_progress=False))
    ms = semantic_similarity(rows, cache)
    print(f"SemSim {tag}: {ms['sem_sim']:.3f} nonempty={ms['sem_sim_nonempty']:.3f} "
          f"pred_q={ms['n_pred_query']}/{ms['n']}")
    return {"tag": tag, **ms}


def main():
    pool = load_pool()
    test = time7030_test(pool)
    zs = OUT / "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test.jsonl"
    arch = OUT / "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch.jsonl"
    results = {"mcnemar": [], "cold": [], "semsim": []}

    if zs.exists() and arch.exists():
        results["mcnemar"].append(eval_pair("ZS", zs, "Arch", arch, test, "time7030"))
        results["cold"].append(cold_metrics(zs, test, "ZS"))
        results["cold"].append(cold_metrics(arch, test, "Arch"))

    kg = OUT / "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-kg.jsonl"
    if kg.exists() and arch.exists():
        results["mcnemar"].append(eval_pair("KG", kg, "Arch", arch, test, "time7030"))
        results["cold"].append(cold_metrics(kg, test, "KG"))

    try:
        if zs.exists():
            results["semsim"].append(semsim_from_jsonl(zs, test, "ZS"))
        if arch.exists():
            results["semsim"].append(semsim_from_jsonl(arch, test, "Arch"))
        if kg.exists():
            results["semsim"].append(semsim_from_jsonl(kg, test, "KG"))
    except Exception as e:
        print(f"[SemSim skip] {e}")

    out_path = OUT / "offline_stats_time7030.json"
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n写入 {out_path}")


if __name__ == "__main__":
    main()
