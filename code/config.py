"""Paths, embedding model, and defaults for the early segment-level pipeline (fixed-length event segments, Qwen embeddings, single-layer dictionary learning)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    _cfg_dir = Path(__file__).resolve().parent
    for _env_name in (".env", ".env.example"):
        _p = _cfg_dir / _env_name
        if _p.exists():
            load_dotenv(_p, override=False)
except ImportError:
    pass

# The privacy-processed activity corpus is not redistributable; point
# SIMPL_DATA_ROOT at your own corpus (see README, "Data").
PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parent
DATA_ROOT = Path(
    os.environ.get("SIMPL_DATA_ROOT", REPO_ROOT / "dataset" / "privacy_processed")
)
OUTPUT_ROOT = Path(os.environ.get("SIMPL_OUTPUT_ROOT", PROJECT_ROOT / "outputs"))

DICT_OUTPUT_DIR = OUTPUT_ROOT / "torch_dict"
DICT_D_FILE = "D_global.pth"
DICT_R_FILE = "R_global.pth"

SEGMENT_LENGTH = 32
DISCARD_PARTIAL_TAIL = True

EMBED_MODEL = "text-embedding-v3"
EMBED_DIMENSIONS = 1024
EMBED_BATCH_SIZE = 10
EMBED_TEXT_FIELDS = ("event_summary",)

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

DICT_RANK = 32
DICT_SVD_DIM = 883
DICT_TRAIN_EPOCHS = 5_000
DICT_LR = 0.02
DICT_RECON_WEIGHT = 1.0
DICT_LAMBDA_SPARSE = 0.3
DICT_USAGE_WEIGHT = 0.05

# SQLite
DB_FILENAME = "simpl_privacy_processed.db"
VOLUNTEER_PREFIX = "志愿者"
