"""Common atoms, segment transitions, and frequent n-grams."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DICT_OUTPUT_DIR, OUTPUT_ROOT, SEGMENT_LENGTH  # noqa: E402
from src.experiments import load_experiments  # noqa: E402
from src.load_dict import load_dictionary  # noqa: E402
from src.load_events import load_all_events  # noqa: E402


def main():
    exp = load_experiments()
    m = exp.get("mining", {})
    act = exp.get("activation", {})
    th = act.get("threshold", 0.65)
    top_k = act.get("top_k_per_segment", 5)
    min_seg = m.get("min_atom_segments", 10)
    min_p = m.get("min_participants", 8)
    ngram_n = m.get("ngram_n", 3)
    trans_min = m.get("transition_min_count", 3)

    dict_dir = DICT_OUTPUT_DIR
    _, R = load_dictionary(dict_dir)
    segments = pd.read_csv(OUTPUT_ROOT / "segments_L64.csv")
    events = load_all_events()

    K, N = R.shape
    seg_top = np.argsort(-R, axis=0)[:top_k, :]  # (top_k, N)
    active_mask = np.zeros((K, N), dtype=bool)
    for n in range(N):
        active_mask[seg_top[:, n], n] = True

    rows = []
    for k in range(K):
        mask = active_mask[k, :]
        if not mask.any():
            continue
        parts = segments.iloc[np.where(mask)[0]]
        rows.append(
            {
                "atom_id": k,
                "n_segments": int(mask.sum()),
                "n_participants": int(parts["participant"].nunique()),
                "mean_coef": float(R[k, mask].mean()),
            }
        )
    shared = pd.DataFrame(rows)
    shared_f = shared[
        (shared["n_segments"] >= min_seg) & (shared["n_participants"] >= min_p)
    ].sort_values(["n_participants", "n_segments"], ascending=False)
    shared_f.to_csv(dict_dir / "patterns_shared_atoms.csv", index=False, encoding="utf-8-sig")

    seg_atoms = []
    for n in range(N):
        idx = np.argsort(-R[:, n])[:top_k]
        seg_atoms.append(idx.tolist())

    trans = Counter()
    for participant, grp in segments.groupby("participant"):
        grp = grp.sort_values("segment_local_idx")
        ids = [int(i) for i in grp.index]
        for i in range(len(ids) - 1):
            a_list = seg_atoms[ids[i]]
            b_list = seg_atoms[ids[i + 1]]
            for a in a_list[:1]:
                for b in b_list[:1]:
                    trans[(a, b)] += 1

    trans_rows = [
        {"from_atom": a, "to_atom": b, "count": c}
        for (a, b), c in trans.items()
        if c >= trans_min
    ]
    trans_df = pd.DataFrame(trans_rows, columns=["from_atom", "to_atom", "count"])
    if not trans_df.empty:
        trans_df = trans_df.sort_values("count", ascending=False)
    trans_df.to_csv(dict_dir / "transitions.csv", index=False, encoding="utf-8-sig")

    ngrams = Counter()
    for participant, grp in segments.groupby("participant"):
        grp = grp.sort_values("segment_local_idx")
        seq = [seg_atoms[int(i)][0] for i in grp.index]
        for i in range(len(seq) - ngram_n + 1):
            ngrams[tuple(seq[i : i + ngram_n])] += 1
    ng_rows = [{"ngram": "→".join(map(str, ng)), "count": c} for ng, c in ngrams.most_common(50)]
    pd.DataFrame(ng_rows).to_csv(dict_dir / "frequent_ngrams.csv", index=False, encoding="utf-8-sig")

    key_to_llm = {}
    for _, row in events.iterrows():
        key_to_llm[row["event_key"]] = bool(row.get("is_llm_event", False))
    llm_rows = []
    import json as _json

    for n in range(N):
        keys = _json.loads(segments.iloc[n]["event_keys"])
        llm_ratio = sum(key_to_llm.get(k, False) for k in keys) / max(len(keys), 1)
        llm_rows.append({"segment_id": n, "llm_ratio": llm_ratio, "top1_atom": seg_atoms[n][0]})
    llm_df = pd.DataFrame(llm_rows)
    llm_df.groupby("top1_atom")["llm_ratio"].mean().reset_index().to_csv(
        dict_dir / "llm_correlated_atoms.csv", index=False, encoding="utf-8-sig"
    )

    print(
        f"通行原子 {len(shared_f)} 个 → patterns_shared_atoms.csv; "
        f"转移 {len(trans_rows)} 条; ngram top50"
    )


if __name__ == "__main__":
    main()
