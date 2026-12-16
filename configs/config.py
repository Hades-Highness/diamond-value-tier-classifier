"""Central project settings and active model-version selection."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent
# Final release v2.0-final: model_v1.2 is the selected, frozen final model.
# DIAMOND_MODEL_VERSION may still select an earlier version to reproduce the record.
FINAL_MODEL_VERSION = "1.2"
MODEL_VERSION = os.environ.get("DIAMOND_MODEL_VERSION", FINAL_MODEL_VERSION)
MODEL_NAME = f"model_v{MODEL_VERSION}"
MODEL_CONFIG_PATH = CONFIG_DIR / f"{MODEL_NAME}.json"

if not MODEL_CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Configuration for active model version {MODEL_VERSION} is missing: "
        f"{MODEL_CONFIG_PATH}"
    )

MODEL_CONFIG = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
if MODEL_CONFIG.get("version") != MODEL_VERSION:
    raise ValueError(
        f"{MODEL_CONFIG_PATH} declares version {MODEL_CONFIG.get('version')!r}; "
        f"expected {MODEL_VERSION!r}"
    )

DATA_DIR = ROOT / "data" / "raw"
TRAIN_CSV = DATA_DIR / "train.csv"
DEV_CSV = DATA_DIR / "development.csv"
TEST_CSV = DATA_DIR / "final_test_features.csv"

EXPERIMENTS_ROOT = ROOT / "experiments"
EXPERIMENT_DIR = EXPERIMENTS_ROOT / MODEL_NAME
EXPERIMENT_INDEX = EXPERIMENTS_ROOT / "index.csv"
MODEL_DIR = ROOT / "models" / MODEL_NAME
MODEL_ARTIFACT_PATH = MODEL_DIR / "model.joblib"
MODEL_MANIFEST_PATH = MODEL_DIR / "manifest.json"
SUBMISSION_DIR = ROOT / "submissions" / MODEL_NAME
PREDICTIONS_PATH = SUBMISSION_DIR / "final_predictions.csv"

ID_COL = "record_id"
TARGET_COL = "value_band"
NUMERIC_COLS = ["carat", "depth", "table", "x", "y", "z"]
CATEGORICAL_COLS = ["cut", "color", "clarity"]
FEATURE_COLS = [
    "carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z",
]

LABELS = ["Budget", "Mid-range", "Premium"]
LABEL_TO_INT = {label: index for index, label in enumerate(LABELS)}

CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
CATEGORY_LEVELS = {
    "cut": CUT_ORDER,
    "color": COLOR_ORDER,
    "clarity": CLARITY_ORDER,
}

SEED = int(MODEL_CONFIG["seed"])
CV_FOLDS = int(MODEL_CONFIG["validation"]["folds"])
CV_REPEATS = int(MODEL_CONFIG["validation"]["repeats"])
CV_JOBS = int(MODEL_CONFIG["validation"]["n_jobs"])
