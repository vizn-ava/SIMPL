"""Exploratory search for asymmetric, high-lift, and cross-domain atom patterns."""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_labels(d: Path) -> dict:
    p = d / "atom_labels.json"
    if not p.exists():
        return {}
    out = {}
    for l in json.load(open(p, encoding="utf-8")):
        raw = l.get("raw_llm", "")
        try:
            obj = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            out[l["atom_id"]] = str(obj.get("label_zh", "?")).strip()
        except Exception:
            m = re.search(r"label_zh[\"'\s:：]+([^\"',}\n]+)", raw)
            out[l["atom_id"]] = m.group(1).strip() if m else f"原子{l['atom_id']}"
    return out


def dump(tag: str, lines: list):
    d = ROOT / "outputs" / "_compare" / tag
    lab = load_labels(d)

    def L(aid):
        return lab.get(int(aid), f"原子{int(aid)}")

    ca = pd.read_csv(d / "causal_directional.csv")
    if ca.empty:
        lines.append(f"\n##### {tag}: 无显著因果（K 太大）")
        return
    sig = ca[ca["p_value"] < 0.05].copy()

    lines.append(f"\n========== {tag} ==========")
    lines.append("--- [A] 显著因果，按条件提升排序（top15）---")
    top = sig.sort_values("cond_lift", ascending=False).head(15)
    for _, r in top.iterrows():
        lines.append(f"{L(r['from_atom'])} -> {L(r['to_atom'])} | lift={r['cond_lift']} dir={r['dir_score']} p={r['p_value']} 跨{r['n_participants']}人")

    lines.append("--- [B] 强方向不对称（|dir|>=0.5 且显著）---")
    asym = sig[sig["dir_score"].abs() >= 0.5].sort_values("dir_score", ascending=False)
    for _, r in asym.head(15).iterrows():
        lines.append(f"{L(r['from_atom'])} ==> {L(r['to_atom'])} | dir={r['dir_score']} (A->B {r['n_AtoB']}次, B->A {r['n_BtoA']}次) lift={r['cond_lift']} p={r['p_value']}")

    co = pd.read_csv(d / "higher_order_coactivation.csv")
    if not co.empty:
        lines.append("--- [C] 共激活 top10 ---")
        for _, r in co.sort_values("co_count", ascending=False).head(10).iterrows():
            lines.append(f"{L(r['atom_a'])} + {L(r['atom_b'])} | {r['co_count']}次 跨{r['n_participants']}人")


def dump_personal(tag: str, lines: list):
    d = ROOT / "outputs" / "_compare" / tag
    lab = load_labels(d)

    def L(aid):
        return lab.get(int(aid), f"原子{int(aid)}")

    lines.append(f"\n===== {tag} 个体 motif（每人主导相邻转移）=====")
    mp = d / "person_top_motif.csv"
    if mp.exists():
        m = pd.read_csv(mp)
        for _, r in m.iterrows():
            lines.append(f"{r['participant']}(段{r['n_segments']}): {r['motif']} x{r['count']}")
    sg = d / "person_signature_atoms.csv"
    if sg.exists():
        s = pd.read_csv(sg).sort_values("lift", ascending=False)
        lines.append(f"--- {tag} 签名原子（lift 高=个人专属）---")
        for _, r in s.head(12).iterrows():
            lines.append(f"{r['participant']}: {L(r['atom_id'])} lift={round(r['lift'],2)} (个人{round(r['personal_freq'],3)} vs 全局{round(r['global_freq'],3)})")


def main():
    lines = []
    for tag in ["K32", "K64", "K128", "L8_K64", "L16_K64"]:
        dump(tag, lines)
    for tag in ["K32", "K512"]:
        dump_personal(tag, lines)
    (ROOT / "outputs" / "_compare" / "interesting.txt").write_text("\n".join(lines), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
