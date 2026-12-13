"""Load and validate labelled and prediction datasets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs.config import LABEL_TO_INT, TARGET_COL
from src.cleaning import load_csv


def load_labeled_data(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load one labelled CSV and encode its target in the configured class order."""
    data = load_csv(path)
    if TARGET_COL not in data.columns:
        raise ValueError(f"Required target column {TARGET_COL!r} is missing from {path}.")
    if data[TARGET_COL].isna().any():
        raise ValueError(f"Target column {TARGET_COL!r} contains missing values in {path}.")

    labels = data[TARGET_COL]
    unknown = sorted(set(labels) - set(LABEL_TO_INT))
    if unknown:
        raise ValueError(f"Unexpected target labels in {path}: {unknown}")
    return data, labels.map(LABEL_TO_INT).to_numpy()


def load_prediction_data(path: Path) -> pd.DataFrame:
    """Load an unlabelled feature CSV for prediction."""
    return load_csv(path)
