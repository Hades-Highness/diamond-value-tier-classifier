"""Predict diamond value tiers from a new CSV using the active model version."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from configs.config import (
    CATEGORY_LEVELS,
    FEATURE_COLS,
    ID_COL,
    LABELS,
    LABEL_TO_INT,
    MODEL_ARTIFACT_PATH,
    PREDICTIONS_PATH,
)
from src.cleaning import load_csv


def predict_file(input_path: Path, output_path: Path, proba: bool = False):
    if not MODEL_ARTIFACT_PATH.is_file():
        raise FileNotFoundError(
            f"No trained model for the active version: {MODEL_ARTIFACT_PATH}. "
            "Run `python -m src.train` first."
        )
    bundle = joblib.load(MODEL_ARTIFACT_PATH)
    model = bundle["model"]
    data, fixes = load_csv(input_path, return_report=True)

    if ID_COL not in data.columns:
        data.insert(0, ID_COL, [f"row{index + 1}" for index in range(len(data))])
    data[ID_COL] = data[ID_COL].astype(str).str.strip()

    probabilities = model.predict_proba(data)
    predicted = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    output = pd.DataFrame({ID_COL: data[ID_COL], "predicted_label": predicted})
    if proba:
        for index, label in enumerate(LABELS):
            output[f"p_{label}"] = probabilities[:, index].round(4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    quality = {
        "rows": int(len(data)),
        "rows_with_missing_features": int(data[FEATURE_COLS].isna().any(axis=1).sum()),
        "missing_after_parsing": {
            column: int(data[column].isna().sum()) for column in FEATURE_COLS
        },
        "parsing_fixes": {
            key: int(value)
            for key, value in fixes.items()
            if value and "missing after" not in key
        },
        "inconsistent_values_repaired": {
            column: int(count)
            for column, count in model.geo_.transform(data, return_flags=True)[1]
            .sum()
            .items()
            if count
        },
        "rows_with_missing_grades": int(
            data[list(CATEGORY_LEVELS)].isna().any(axis=1).sum()
        ),
        "duplicate_record_ids": int(data[ID_COL].duplicated().sum()),
        "predicted_distribution": output.predicted_label.value_counts().to_dict(),
    }
    if "value_band" in data.columns and data.value_band.notna().all():
        truth = data.value_band.map(LABEL_TO_INT).to_numpy()
        quality["macro_f1"] = float(
            f1_score(truth, probabilities.argmax(axis=1), average="macro")
        )
    quality_path = output_path.with_name(f"{output_path.stem}_quality.json")
    quality_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return output, quality


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input CSV file.")
    parser.add_argument(
        "--output",
        default=str(PREDICTIONS_PATH),
        help="Prediction CSV path (defaults to the active version's submission folder).",
    )
    parser.add_argument(
        "--proba", action="store_true", help="Include class probabilities in the output."
    )
    args = parser.parse_args(argv)
    output, quality = predict_file(Path(args.input), Path(args.output), args.proba)
    print(f"Predicted {len(output)} rows -> {args.output}")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
