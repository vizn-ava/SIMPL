"""Reads events from each participant's SQLite file, sorted by start_time."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import DATA_ROOT, DB_FILENAME, VOLUNTEER_PREFIX


@dataclass(frozen=True)
class EventRow:
    participant: str
    event_db_id: int
    start_time: str
    app_name: str
    is_llm_event: bool
    event_summary: str


def list_volunteer_dirs(data_root: Path = DATA_ROOT) -> list[Path]:
    dirs = sorted(
        p for p in data_root.iterdir()
        if p.is_dir() and p.name.startswith(VOLUNTEER_PREFIX)
    )
    return dirs


def load_participant_events(volunteer_dir: Path) -> pd.DataFrame:
    db_path = volunteer_dir / DB_FILENAME
    if not db_path.exists():
        raise FileNotFoundError(f"缺少数据库: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT id, start_time, app_name, is_llm_event,
                   COALESCE(event_summary, '') AS event_summary
            FROM events
            ORDER BY start_time ASC, id ASC
            """,
            conn,
        )
    finally:
        conn.close()

    participant = volunteer_dir.name
    df.insert(0, "participant", participant)
    df["event_key"] = df.apply(
        lambda r: f"{participant}:{int(r['id'])}", axis=1
    )
    return df


def load_all_events(data_root: Path = DATA_ROOT) -> pd.DataFrame:
    frames = []
    for vdir in list_volunteer_dirs(data_root):
        frames.append(load_participant_events(vdir))
    if not frames:
        raise RuntimeError(f"未找到志愿者目录: {data_root}")
    all_df = pd.concat(frames, ignore_index=True)
    return all_df
