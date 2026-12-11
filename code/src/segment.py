"""Non-overlapping segments of L events; rows within a segment are in time order."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DISCARD_PARTIAL_TAIL, OUTPUT_ROOT, SEGMENT_LENGTH


def build_segments(
    events_df: pd.DataFrame,
    segment_length: int = SEGMENT_LENGTH,
    discard_partial_tail: bool = DISCARD_PARTIAL_TAIL,
) -> pd.DataFrame:
    rows: list[dict] = []
    global_seg_idx = 0

    for participant, grp in events_df.groupby("participant", sort=False):
        grp = grp.sort_values(["start_time", "id"]).reset_index(drop=True)
        n = len(grp)
        n_full = n // segment_length
        if n_full == 0:
            continue

        for seg_local_idx in range(n_full):
            start = seg_local_idx * segment_length
            end = start + segment_length
            chunk = grp.iloc[start:end]

            event_keys = chunk["event_key"].tolist()
            event_db_ids = chunk["id"].astype(int).tolist()
            summaries = chunk["event_summary"].tolist()
            apps = chunk["app_name"].fillna("").tolist()
            llm_flags = chunk["is_llm_event"].astype(bool).tolist()

            rows.append(
                {
                    "segment_id": global_seg_idx,
                    "participant": participant,
                    "segment_local_idx": seg_local_idx,
                    "n_events": segment_length,
                    "start_time_first": chunk.iloc[0]["start_time"],
                    "end_time_last": chunk.iloc[-1]["start_time"],
                    "event_keys": json.dumps(event_keys, ensure_ascii=False),
                    "event_db_ids": json.dumps(event_db_ids),
                    "llm_ratio": float(np.mean(llm_flags)),
                    "dominant_app": (
                        pd.Series(apps).mode().iloc[0]
                        if len(apps) else ""
                    ),
                    "text_preview": summaries[0][:120] if summaries else "",
                }
            )
            global_seg_idx += 1

        if not discard_partial_tail:
            remainder = n % segment_length
            if remainder > 0:
                pass

    return pd.DataFrame(rows)


def save_segments_table(segments_df: pd.DataFrame, out_dir: Path = OUTPUT_ROOT) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "segments_L64.csv"
    segments_df.to_csv(path, index=False, encoding="utf-8-sig")
    return path
