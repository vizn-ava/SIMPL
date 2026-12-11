"""Loads the main early dictionary results (PyTorch D/R)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from config import DICT_D_FILE, DICT_OUTPUT_DIR, DICT_R_FILE


def load_dictionary(dict_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    root = dict_dir or DICT_OUTPUT_DIR
    d_path = root / DICT_D_FILE
    r_path = root / DICT_R_FILE
    if not d_path.exists() or not r_path.exists():
        raise FileNotFoundError(
            f"未找到 PyTorch 字典: {d_path} / {r_path}，请先运行 train_dict.py"
        )
    D = torch.load(d_path, map_location="cpu", weights_only=True).numpy()
    R = torch.load(r_path, map_location="cpu", weights_only=True).numpy()
    return D, R
