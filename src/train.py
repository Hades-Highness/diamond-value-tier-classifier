"""Fit the active model version on train + development and predict the test file."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from configs.config import (
    DEV_CSV,
    EXPERIMENT_DIR,
    MODEL_ARTIFACT_PATH,
    MODEL_CONFIG_PATH,
    MODEL_DIR,
    MODEL_MANIFEST_PATH,
    MODEL_NAME,
    PREDICTIONS_PATH,
    SUBMISSION_DIR,
    TEST_CSV,
    TRAIN_CSV,
    LABELS,
    LABEL_TO_INT,
    ID_COL,
)
from src.data import load_labeled_data, load_prediction_data
from src.pipeline import make_model
from src.provenance import build_metadata, sha256_file


def main() -> None:
    evaluation_path = EXPERIMENT_DIR / "development_metrics.json"
    if not evaluation_path.is_file():
        raise FileNotFoundError(
            f"No evaluation is recorded for {MODEL_NAME}. "
            "Run `python -m src.evaluate` before training the submission model."
        )
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    expected_config_hash = sha256_file(MODEL_CONFIG_PATH)
    if evaluation["provenance"]["model_config_sha256"] != expected_config_hash:
        raise ValueError(
            f"The saved evaluation does not match the active {MODEL_NAME} configuration. "
            "Re-run `python -m src.evaluate` before training."
        )
    expected_data_hashes = {
        "train.csv": sha256_file(TRAIN_CSV),
        "development.csv": sha256_file(DEV_CSV),
    }
    if evaluation["provenance"]["data_sha256"] != expected_data_hashes:
        raise ValueError(
            "The labelled data changed after evaluation. "
            "Re-run `python -m src.evaluate` before training."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    train, _ = load_labeled_data(TRAIN_CSV)
    development, _ = load_labeled_data(DEV_CSV)
    fit_data = pd.concat([train, development], ignore_index=True)
    targets = fit_data.value_band.map(LABEL_TO_INT).to_numpy()

    print(f"Fitting {MODEL_NAME} on {len(fit_data)} labelled records.")
    model = make_model().fit(fit_data, targets)

    test = load_prediction_data(TEST_CSV)
    predictions = model.predict(test)
    submission = pd.DataFrame(
        {
            ID_COL: test[ID_COL].astype(str).str.strip(),
            "predicted_label": np.asarray(LABELS)[predictions],
        }
    )
    if len(submission) != len(test):
        raise ValueError("Prediction count does not match the test data row count.")
    if not submission[ID_COL].is_unique:
        raise ValueError("Test record_id values are not unique.")
    if submission.isna().any().any():
        raise ValueError("Submission contains missing values.")

    submission.to_csv(PREDICTIONS_PATH, index=False)
    metadata = build_metadata(
        {
            "train.csv": TRAIN_CSV,
            "development.csv": DEV_CSV,
            "final_test_features.csv": TEST_CSV,
        }
    )
    manifest = {
        **metadata,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(fit_data)),
        "training_data": ["train.csv", "development.csv"],
        "prediction_file": str(PREDICTIONS_PATH.relative_to(MODEL_DIR.parents[1])),
        "prediction_rows": int(len(submission)),
        "predicted_distribution": submission.predicted_label.value_counts().to_dict(),
        "evaluation_metrics": evaluation,
    }
    joblib.dump({"model": model, "manifest": manifest}, MODEL_ARTIFACT_PATH, compress=3)
    MODEL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved model: {MODEL_ARTIFACT_PATH}")
    print(f"Saved manifest: {MODEL_MANIFEST_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")
    print(submission.predicted_label.value_counts().to_string())


if __name__ == "__main__":
    main()
