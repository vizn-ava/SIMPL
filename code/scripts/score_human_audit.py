#!/usr/bin/env python3
"""Scores human audits: accuracy, Wilson intervals, Fleiss' kappa, and agreement with the LLM judge."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402

PA = OUTPUT_ROOT / "proagent"


def wilson(ok: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = ok / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return c - hw, c + hw


def fleiss_kappa(mat):
    import numpy as np
    mat = np.asarray(mat, float)
    n_r = mat.sum(1)[0]
    P_i = ((mat * (mat - 1)).sum(1)) / (n_r * (n_r - 1))
    P_bar = P_i.mean()
    p_j = mat.sum(0) / mat.sum()
    P_e = (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else 1.0


def main():
    tasks = json.load(open(PA / "human_audit_tasks.json", encoding="utf-8"))
    answer = {t["id"]: t["answer"] for t in tasks["tasksA"] + tasks["tasksB"]}

    files = sys.argv[1:]
    if not files:
        print("用法: python scripts/score_human_audit.py card_audit_*.json")
        return
    annos = {}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        annos[d["annotator"]] = d["answers"]
        print(f"载入 {d['annotator']}: {len(d['answers'])} 题")

    llm = {}
    jf = PA / "card_name_judge.json"
    if jf.exists():
        jd = json.load(open(jf, encoding="utf-8"))
        llm = {f"A{k}": v["pick"] for k, v in jd["results"].items()}

    for kind, label in (("A", "任务 A 命名匹配(chance 25%)"),
                        ("B", "任务 B intruder(chance 25%)")):
        ids = [t["id"] for t in tasks["tasks" + kind]]
        print(f"\n== {label} ==")
        for name, ans in annos.items():
            got = [(i, ans.get(i)) for i in ids if ans.get(i)]
            ok = sum(1 for i, a in got if a == answer[i])
            lo, hi = wilson(ok, len(got))
            print(f"  {name}: {ok}/{len(got)} = {ok/max(len(got),1)*100:.1f}%  "
                  f"95%CI [{lo*100:.1f}, {hi*100:.1f}]")
        if len(annos) >= 2:
            ok_maj, n_maj = 0, 0
            import collections
            for i in ids:
                votes = [ans.get(i) for ans in annos.values() if ans.get(i)]
                if not votes:
                    continue
                maj = collections.Counter(votes).most_common(1)[0][0]
                n_maj += 1
                ok_maj += int(maj == answer[i])
            print(f"  多数投票: {ok_maj}/{n_maj} = {ok_maj/max(n_maj,1)*100:.1f}%")
        # Fleiss kappa
        if len(annos) >= 2:
            import numpy as np
            rows = []
            for i in ids:
                votes = [ans.get(i) for ans in annos.values()]
                if any(v is None for v in votes):
                    continue
                cnt = [0, 0, 0, 0]
                for v in votes:
                    cnt[v - 1] += 1
                rows.append(cnt)
            if rows:
                print(f"  Fleiss kappa = {fleiss_kappa(np.array(rows)):.3f} (n={len(rows)})")
        if kind == "A" and llm:
            for name, ans in annos.items():
                both = [(i, ans.get(i), llm.get(i)) for i in ids
                        if ans.get(i) and llm.get(i, -1) > 0]
                agree = sum(1 for _, h, m in both if h == m)
                print(f"  {name} vs LLM裁判一致: {agree}/{len(both)} = "
                      f"{agree/max(len(both),1)*100:.1f}%")


if __name__ == "__main__":
    main()
