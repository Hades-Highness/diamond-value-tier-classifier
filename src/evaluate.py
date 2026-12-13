"""Run repeated stratified CV and the held-out development evaluation."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from configs.config import (
    CV_FOLDS,
    CV_JOBS,
    CV_REPEATS,
    DEV_CSV,
    EXPERIMENT_DIR,
    EXPERIMENT_INDEX,
    LABELS,
    LABEL_TO_INT,
    MODEL_CONFIG_PATH,
    MODEL_NAME,
    SEED,
    TRAIN_CSV,
)
from src.data import load_labeled_data
from src.evaluation import bootstrap_ci, confusion, repeated_cv
from src.pipeline import make_model
from src.provenance import build_metadata


def main() -> None:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    train, y_train = load_labeled_data(TRAIN_CSV)
    development, y_development = load_labeled_data(DEV_CSV)

    fold_scores, out_of_fold = repeated_cv(
        make_model(),
        train,
        y_train,
        n_splits=CV_FOLDS,
        n_repeats=CV_REPEATS,
        seed=SEED,
        n_jobs=CV_JOBS,
    )

    model = make_model().fit(train, y_train)
    probabilities = model.predict_proba(development)
    predictions = probabilities.argmax(axis=1)
    macro_f1 = f1_score(y_development, predictions, average="macro")
    report = classification_report(
        y_development,
        predictions,
        labels=np.arange(len(LABELS)),
        target_names=LABELS,
        digits=4,
        zero_division=0,
    )
    matrix = confusion(y_development, predictions)

    pd.DataFrame(
        {
            "fold": np.arange(1, len(fold_scores) + 1),
            "macro_f1": fold_scores,
        }
    ).to_csv(EXPERIMENT_DIR / "cv_scores.csv", index=False)
    (EXPERIMENT_DIR / "classification_report.txt").write_text(
        report + "\n", encoding="utf-8"
    )
    matrix.to_csv(EXPERIMENT_DIR / "confusion_matrix.csv")
    (EXPERIMENT_DIR / "config_used.json").write_text(
        MODEL_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )

    cv_accuracy = float(
        np.mean([accuracy_score(y_train, repeat.argmax(axis=1)) for repeat in out_of_fold])
    )
    metadata = build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV})
    metrics = {
        "model_version": MODEL_NAME,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(train)),
        "development_rows": int(len(development)),
        "cross_validation": {
            "protocol": f"{CV_FOLDS}-fold stratified CV repeated {CV_REPEATS} times",
            "macro_f1_mean": float(fold_scores.mean()),
            "macro_f1_std": float(fold_scores.std(ddof=1)),
            "accuracy_mean": cv_accuracy,
            "fold_macro_f1": fold_scores.tolist(),
        },
        "development": {
            "macro_f1": float(macro_f1),
            "macro_f1_bootstrap_ci95": list(
                bootstrap_ci(y_development, predictions, seed=SEED)
            ),
            "accuracy": float(accuracy_score(y_development, predictions)),
            "per_class_f1": {
                label: float(score)
                for label, score in zip(
                    LABELS,
                    f1_score(
                        y_development,
                        predictions,
                        labels=np.arange(len(LABELS)),
                        average=None,
                    ),
                )
            },
        },
        "provenance": metadata,
    }
    (EXPERIMENT_DIR / "development_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    if EXPERIMENT_INDEX.exists():
        index = pd.read_csv(EXPERIMENT_INDEX)
        index = index[index.model_version != MODEL_NAME]
    else:
        index = pd.DataFrame()
    latest = pd.DataFrame(
        [
            {
                "model_version": MODEL_NAME,
                "evaluated_at_utc": metrics["evaluated_at_utc"],
                "cv_macro_f1_mean": metrics["cross_validation"]["macro_f1_mean"],
                "cv_macro_f1_std": metrics["cross_validation"]["macro_f1_std"],
                "development_macro_f1": macro_f1,
                "development_accuracy": metrics["development"]["accuracy"],
                "experiment_directory": str(EXPERIMENT_DIR.relative_to(EXPERIMENT_DIR.parents[1])),
            }
        ]
    )
    pd.concat([index, latest], ignore_index=True).to_csv(EXPERIMENT_INDEX, index=False)

    print(f"Version: {MODEL_NAME}")
    print(f"CV Macro-F1: {fold_scores.mean():.4f} +/- {fold_scores.std(ddof=1):.4f}")
    print(f"Development Macro-F1: {macro_f1:.4f}")
    print(f"Development accuracy: {metrics['development']['accuracy']:.4f}")
    print(f"Results saved in {EXPERIMENT_DIR}")
    print(report)
    print(matrix.to_string())


if __name__ == "__main__":
    main()
