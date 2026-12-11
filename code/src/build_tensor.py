"""Segments to ordered tensors X in R^{L x d}, flattened into dictionary-learning rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import EMBED_DIMENSIONS, OUTPUT_ROOT, SEGMENT_LENGTH


def _parse_json_list(s: str) -> list:
    return json.loads(s)


def build_segment_tensors(
    segments_df: pd.DataFrame,
    embeddings_df: pd.DataFrame,
    segment_length: int = SEGMENT_LENGTH,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    key_to_vec = {
        row["event_key"]: np.asarray(row["embedding"], dtype=np.float32)
        for _, row in embeddings_df.iterrows()
    }

    n_seg = len(segments_df)
    d = EMBED_DIMENSIONS
    L = segment_length
    X = np.zeros((n_seg, L, d), dtype=np.float32)
    missing = 0

    for i, seg in segments_df.iterrows():
        keys = _parse_json_list(seg["event_keys"])
        if len(keys) != L:
            raise ValueError(f"段 {seg['segment_id']} 长度 {len(keys)} != {L}")
        for t, ek in enumerate(keys):
            if ek not in key_to_vec:
                missing += 1
                continue
            X[i, t] = key_to_vec[ek]

    if missing:
        raise RuntimeError(f"有 {missing} 个 event_key 缺少 embedding，请先跑 02_embed")

    X_flat = X.reshape(n_seg, L * d)
    return X, X_flat, segments_df.reset_index(drop=True)


def save_global_T(
    X_tensor: np.ndarray,
    X_flat: np.ndarray,
    segments_df: pd.DataFrame,
    out_dir: Path = OUTPUT_ROOT,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "X_tensor": out_dir / "T_global_X_L64.npy",
        "X_flat": out_dir / "T_global_flat_L64.npy",
        "segments": out_dir / "segments_L64.csv",
    }
    np.save(paths["X_tensor"], X_tensor)
    np.save(paths["X_flat"], X_flat)
    segments_df.to_csv(paths["segments"], index=False, encoding="utf-8-sig")

    meta = {
        "segment_length": SEGMENT_LENGTH,
        "embed_dim": EMBED_DIMENSIONS,
        "n_segments": int(X_tensor.shape[0]),
        "tensor_shape": list(X_tensor.shape),
        "flat_shape": list(X_flat.shape),
        "time_order": "row axis t=0..L-1 follows event start_time ascending within segment",
    }
    import json as _json

    with open(out_dir / "T_global_meta.json", "w", encoding="utf-8") as f:
        _json.dump(meta, f, ensure_ascii=False, indent=2)

    return paths
