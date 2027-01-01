"""Central configuration and paths for the recommendation pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

ITEMS_CSV = DATA_DIR / "items.csv"
EVENTS_CSV = DATA_DIR / "events.csv"

TRAIN_PARQUET = DATA_DIR / "train.parquet"
VAL_PARQUET = DATA_DIR / "val.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"

FS_USERS_PARQUET = DATA_DIR / "fs_users.parquet"
FS_ITEMS_PARQUET = DATA_DIR / "fs_items.parquet"
FEATURE_STORE_DB = DATA_DIR / "feature_store.db"
RANK_TRAIN_PARQUET = DATA_DIR / "rank_train.parquet"

COOCC_MODEL_PATH = ARTIFACTS_DIR / "coocc_index.pkl"
ANN_MODEL_PATH = ARTIFACTS_DIR / "ann_index.pkl"
POP_MODEL_PATH = ARTIFACTS_DIR / "pop_index.pkl"
RANKER_LGB_PATH = ARTIFACTS_DIR / "lgb_ranker.txt"
RANKER_META_PATH = ARTIFACTS_DIR / "ranker_meta.pkl"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "eval_report.json"

EVENT_WEIGHTS = {
    "view": 1.0,
    "cart": 3.0,
    "purchase": 5.0,
}

VALID_EVENTS = set(EVENT_WEIGHTS.keys())
POSITIVE_TARGET_EVENTS = {"cart", "purchase"}

DEFAULT_TRAIN_QUANTILE = 0.80
DEFAULT_TOP_K = 20
DEFAULT_CANDIDATE_POOL = 200
DEFAULT_EXPLORE_EPSILON = 0.10
DEFAULT_MAX_PER_CATEGORY = 5
DEFAULT_MAX_PER_BRAND = 4
DEFAULT_MMR_LAMBDA = 0.75
RANDOM_SEED = 42


def ensure_dirs() -> None:
    """Create data and artifacts directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
