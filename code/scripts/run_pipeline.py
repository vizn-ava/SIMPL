#!/usr/bin/env python3
"""Early pipeline: read events, cut L=64 segments, embed, export T_global."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT, SEGMENT_LENGTH  # noqa: E402
from src.build_tensor import build_segment_tensors, save_global_T  # noqa: E402
from src.load_events import load_all_events  # noqa: E402
from src.qwen_embed import embed_events_dataframe  # noqa: E402
from src.segment import build_segments, save_segments_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="SIMPL 全局段张量管道")
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="跳过 API，使用已有 outputs/event_embeddings.parquet",
    )
    parser.add_argument(
        "--force-embed",
        action="store_true",
        help="强制重新调用 Embedding API",
    )
    parser.add_argument(
        "--embed-only",
        action="store_true",
        help="只跑 embedding（需已有 segments 或会先切分）",
    )
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=== 1/4 加载 events（按时间排序）===")
    events = load_all_events()
    print(f"总事件数: {len(events)}, 志愿者: {events['participant'].nunique()}")

    print(f"\n=== 2/4 切分 L={SEGMENT_LENGTH} 非重叠段 ===")
    segments = build_segments(events)
    seg_path = save_segments_table(segments)
    print(f"段数: {len(segments)}, 已保存 {seg_path}")
    per_p = segments.groupby("participant").size()
    print(per_p.to_string())

    if args.embed_only:
        print("\n=== 仅 Embedding ===")
        embed_events_dataframe(events, force_refresh=args.force_embed)
        return

    print("\n=== 3/4 Qwen Embedding（全库事件，带缓存）===")
    if args.skip_embed:
        cache = OUTPUT_ROOT / "event_embeddings.parquet"
        if not cache.exists():
            raise FileNotFoundError(f"未找到缓存 {cache}，请去掉 --skip-embed")
        import pandas as pd

        emb_df = pd.read_parquet(cache)
        print(f"使用缓存: {cache}, {len(emb_df)} 条")
    else:
        emb_df = embed_events_dataframe(events, force_refresh=args.force_embed)

    print("\n=== 4/4 组装张量 T (N, L, d) + flat ===")
    X, X_flat, meta_df = build_segment_tensors(segments, emb_df)
    paths = save_global_T(X, X_flat, meta_df)
    print("完成:")
    for k, p in paths.items():
        print(f"  {k}: {p}")
    print(f"  meta: {OUTPUT_ROOT / 'T_global_meta.json'}")


if __name__ == "__main__":
    main()
