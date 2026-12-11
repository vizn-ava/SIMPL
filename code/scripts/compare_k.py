import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def stats(tag: str) -> dict:
    d = ROOT / "outputs" / "_compare" / tag
    m = json.load(open(d / "dict_train_meta.json", encoding="utf-8"))
    co = pd.read_csv(d / "higher_order_coactivation.csv")
    sq = pd.read_csv(d / "higher_order_sequential.csv")
    ca = pd.read_csv(d / "causal_directional.csv")
    tr = pd.read_csv(d / "causal_triples.csv")
    sig = pd.read_csv(d / "person_signature_atoms.csv")
    sp = pd.read_csv(d / "person_specialization.csv")
    ar = pd.read_csv(d / "atom_report_top5.csv")
    sh = pd.read_csv(d / "patterns_shared_atoms.csv")
    return {
        "K": m["rank"],
        "rel_err": round(m["rel_err"], 3),
        "active_atoms": len(ar),
        "shared_atoms": len(sh),
        "co_ge6": int((co["n_participants"] >= 6).sum()) if len(co) else 0,
        "co_ge8": int((co["n_participants"] >= 8).sum()) if len(co) else 0,
        "seq_ge6": int((sq["n_participants"] >= 6).sum()) if len(sq) else 0,
        "causal_support": len(ca),
        "causal_sig_p05": int((ca["p_value"] < 0.05).sum()) if len(ca) else 0,
        "triples_ge2": int((tr["n_participants"] >= 2).sum()) if len(tr) else 0,
        "sig_lift_max": round(float(sig["lift"].max()), 2) if len(sig) else 0,
        "sig_lift_mean": round(float(sig["lift"].mean()), 2) if len(sig) else 0,
        "spec_entropy_mean": round(float(sp["entropy_norm"].mean()), 3) if len(sp) else 0,
    }


tags = ["K32", "K64", "K128", "K512"]
res = {t: stats(t) for t in tags}
metrics = list(res[tags[0]].keys())
header = f'{"metric":<20}' + "".join(f"{t:>10}" for t in tags)
print(header)
for m in metrics:
    print(f"{m:<20}" + "".join(f"{str(res[t][m]):>10}" for t in tags))
