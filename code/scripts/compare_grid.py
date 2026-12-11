"""Summarizes key metrics over the L x K grid of the early pipeline."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CMP = ROOT / "outputs" / "_compare"


def tag_dir(L, K):
    return CMP / (f"K{K}" if L == 32 else f"L{L}_K{K}")


def stats(L, K):
    d = tag_dir(L, K)
    if not d.exists():
        return None
    m = json.load(open(d / "dict_train_meta.json", encoding="utf-8"))
    N = m["R_shape"][1]
    co = pd.read_csv(d / "higher_order_coactivation.csv")
    sq = pd.read_csv(d / "higher_order_sequential.csv")
    ca = pd.read_csv(d / "causal_directional.csv")
    sig = pd.read_csv(d / "person_signature_atoms.csv")
    return {
        "N": N,
        "rel_err": round(m["rel_err"], 3),
        "co6": int((co["n_participants"] >= 6).sum()) if len(co) else 0,
        "seq6": int((sq["n_participants"] >= 6).sum()) if len(sq) else 0,
        "causalP": int((ca["p_value"] < 0.05).sum()) if len(ca) else 0,
        "sigLiftMean": round(float(sig["lift"].mean()), 2) if len(sig) else 0,
        "sigLiftMax": round(float(sig["lift"].max()), 2) if len(sig) else 0,
    }


def main():
    Ls = [8, 16, 32]
    Ks = [32, 64, 128, 512]
    metrics = ["N", "rel_err", "co6", "seq6", "causalP", "sigLiftMean", "sigLiftMax"]
    for met in metrics:
        print(f"\n=== {met} ===")
        print(f'{"L\\K":>6}' + "".join(f"{k:>10}" for k in Ks))
        for L in Ls:
            row = f"{L:>6}"
            for K in Ks:
                s = stats(L, K)
                row += f"{(str(s[met]) if s else '-'):>10}"
            print(row)


if __name__ == "__main__":
    main()
