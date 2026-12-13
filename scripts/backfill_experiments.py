"""Rebuild versioned evaluation, model, and submission artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "1.0")


def _index_timestamps() -> dict[str, str]:
    index_path = ROOT / "experiments" / "index.csv"
    with index_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    timestamps = {}
    for row in rows:
        version = row["model_version"]
        timestamp = row["evaluated_at_utc"]
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if version in timestamps:
            raise ValueError(f"Duplicate model version in experiment index: {version}")
        timestamps[version] = timestamp

    missing = [f"model_v{version}" for version in VERSIONS if f"model_v{version}" not in timestamps]
    if missing:
        raise ValueError(f"Missing versions in experiment index: {missing}")
    return timestamps


def _sync_index_timestamps() -> None:
    timestamps = _index_timestamps()
    for version in VERSIONS:
        model_name = f"model_v{version}"
        experiment_dir = ROOT / "experiments" / model_name
        metrics_path = experiment_dir / "development_metrics.json"
        manifest_path = ROOT / "models" / model_name / "manifest.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["evaluated_at_utc"] = timestamps[model_name]
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["trained_at_utc"] = timestamps[model_name]
        manifest["evaluation_metrics"] = metrics
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _effective_config(config: dict) -> dict:
    result = dict(config)
    result.pop("changelog_from_previous", None)
    result.pop("description", None)
    return result


def _run_worker(version: str) -> None:
    os.environ["DIAMOND_MODEL_VERSION"] = version
    sys.path.insert(0, str(ROOT))

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    from configs.config import (
        CV_FOLDS,
        CV_JOBS,
        CV_REPEATS,
        DEV_CSV,
        EXPERIMENT_DIR,
        LABELS,
        LABEL_TO_INT,
        MODEL_CONFIG,
        MODEL_CONFIG_PATH,
        MODEL_DIR,
        MODEL_MANIFEST_PATH,
        MODEL_NAME,
        MODEL_ARTIFACT_PATH,
        PREDICTIONS_PATH,
        SEED,
        SUBMISSION_DIR,
        TARGET_COL,
        TEST_CSV,
        TRAIN_CSV,
        ID_COL,
    )
    from src.data import load_labeled_data, load_prediction_data
    from src.evaluation import bootstrap_ci, confusion, repeated_cv
    from src.pipeline import make_model
    from src.provenance import build_metadata, sha256_file

    if MODEL_CONFIG["version"] != version:
        raise ValueError(f"Loaded configuration {MODEL_CONFIG['version']} for {version}.")

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    train, y_train = load_labeled_data(TRAIN_CSV)
    development, y_development = load_labeled_data(DEV_CSV)
    metrics_path = EXPERIMENT_DIR / "development_metrics.json"
    cv_path = EXPERIMENT_DIR / "cv_scores.csv"
    prior_metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.is_file()
        else {}
    )
    prior_provenance = prior_metrics.get("provenance", {})
    prior_data_hashes = prior_provenance.get("data_sha256", {})
    prior_config = prior_provenance.get("model_config")
    cv_record = prior_metrics.get("cross_validation", {})
    expected_cv_count = CV_FOLDS * CV_REPEATS

    reusable_cv = (
        isinstance(prior_config, dict)
        and _effective_config(prior_config) == _effective_config(MODEL_CONFIG)
        and prior_data_hashes.get("train.csv") == sha256_file(TRAIN_CSV)
        and isinstance(cv_record.get("fold_macro_f1"), list)
        and len(cv_record["fold_macro_f1"]) == expected_cv_count
    )
    if reusable_cv:
        fold_scores = np.asarray(cv_record["fold_macro_f1"], dtype=float)
        if cv_path.is_file():
            saved_scores = pd.read_csv(cv_path)["macro_f1"].to_numpy(dtype=float)
            reusable_cv = (
                len(saved_scores) == expected_cv_count
                and np.allclose(saved_scores, fold_scores)
            )
    if reusable_cv:
        cv_accuracy = float(cv_record["accuracy_mean"])
    else:
        fold_scores, out_of_fold = repeated_cv(
            make_model(),
            train,
            y_train,
            n_splits=CV_FOLDS,
            n_repeats=CV_REPEATS,
            seed=SEED,
            n_jobs=CV_JOBS,
        )
        cv_accuracy = float(
            np.mean(
                [
                    accuracy_score(y_train, repeat.argmax(axis=1))
                    for repeat in out_of_fold
                ]
            )
        )

    model = make_model().fit(train, y_train)
    predictions = model.predict(development)
    macro_f1 = float(f1_score(y_development, predictions, average="macro"))
    accuracy = float(accuracy_score(y_development, predictions))
    report = classification_report(
        y_development,
        predictions,
        labels=np.arange(len(LABELS)),
        target_names=LABELS,
        digits=4,
        zero_division=0,
    )
    metadata = build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV})
    metrics = {
        "model_version": MODEL_NAME,
        "evaluated_at_utc": _index_timestamps()[MODEL_NAME],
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
            "macro_f1": macro_f1,
            "macro_f1_bootstrap_ci95": list(
                bootstrap_ci(y_development, predictions, seed=SEED)
            ),
            "accuracy": accuracy,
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

    pd.DataFrame(
        {
            "fold": np.arange(1, len(fold_scores) + 1),
            "macro_f1": fold_scores,
        }
    ).to_csv(cv_path, index=False)
    (EXPERIMENT_DIR / "classification_report.txt").write_text(
        report + "\n", encoding="utf-8"
    )
    confusion(y_development, predictions).to_csv(
        EXPERIMENT_DIR / "confusion_matrix.csv"
    )
    (EXPERIMENT_DIR / "config_used.json").write_text(
        MODEL_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fit_data = pd.concat([train, development], ignore_index=True)
    fit_targets = fit_data[TARGET_COL].map(LABEL_TO_INT).to_numpy()
    submission_model = make_model().fit(fit_data, fit_targets)
    test = load_prediction_data(TEST_CSV)
    test_predictions = submission_model.predict(test)
    submission = pd.DataFrame(
        {
            ID_COL: test[ID_COL].astype(str).str.strip(),
            "predicted_label": np.asarray(LABELS)[test_predictions],
        }
    )
    if len(submission) != len(test):
        raise ValueError("Prediction count does not match the test data row count.")
    if not submission[ID_COL].is_unique:
        raise ValueError("Test record_id values are not unique.")
    if submission.isna().any().any():
        raise ValueError("Submission contains missing values.")
    submission.to_csv(PREDICTIONS_PATH, index=False)

    model_metadata = build_metadata(
        {
            "train.csv": TRAIN_CSV,
            "development.csv": DEV_CSV,
            "final_test_features.csv": TEST_CSV,
        }
    )
    manifest = {
        **model_metadata,
        "trained_at_utc": _index_timestamps()[MODEL_NAME],
        "training_rows": int(len(fit_data)),
        "training_data": ["train.csv", "development.csv"],
        "prediction_file": PREDICTIONS_PATH.relative_to(ROOT).as_posix(),
        "prediction_rows": int(len(submission)),
        "predicted_distribution": submission.predicted_label.value_counts().to_dict(),
        "evaluation_metrics": metrics,
    }
    joblib.dump(
        {"model": submission_model, "manifest": manifest},
        MODEL_ARTIFACT_PATH,
        compress=3,
    )
    MODEL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"{MODEL_NAME}: CV Macro-F1 {fold_scores.mean():.6f}; "
        f"development Macro-F1 {macro_f1:.6f}; wrote model and submission."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-version", choices=VERSIONS)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=VERSIONS)
    parser.add_argument(
        "--sync-index-timestamps",
        action="store_true",
        help="Align existing evaluation timestamps with experiments/index.csv.",
    )
    args = parser.parse_args()

    if args.sync_index_timestamps:
        if args.worker_version:
            parser.error("--sync-index-timestamps cannot be combined with --worker-version.")
        _sync_index_timestamps()
        return

    if args.worker_version:
        _run_worker(args.worker_version)
        return

    for version in args.versions:
        environment = os.environ.copy()
        environment["DIAMOND_MODEL_VERSION"] = version
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-version",
                version,
            ],
            cwd=ROOT,
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    main()
