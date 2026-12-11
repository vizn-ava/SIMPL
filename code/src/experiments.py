"""Reads experiments.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

from config import PROJECT_ROOT

DEFAULT_EXP = PROJECT_ROOT / "experiments.yaml"


def load_experiments(path: Path | None = None) -> dict:
    p = path or DEFAULT_EXP
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)
