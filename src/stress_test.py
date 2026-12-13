"""Stress-test every configured model version against controlled CSV damage.

Run all versions:
    python -m src.stress_test --all

Run only the active version:
    python -m src.stress_test

Each run fits only on train.csv, scores corrupted copies of development.csv,
and stores a UTC-dated record under that model version's experiment folder.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from configs.config import (
    CATEGORY_LEVELS,
    CONFIG_DIR,
    DEV_CSV,
    EXPERIMENT_DIR,
    FEATURE_COLS,
    LABEL_TO_INT,
    MODEL_CONFIG,
    MODEL_CONFIG_PATH,
    MODEL_NAME,
    NUMERIC_COLS,
    SEED,
    TRAIN_CSV,
)
from src.cleaning import standardize
from src.pipeline import make_model
from src.provenance import sha256_file

MISSING_TOKENS = ("", "NA", "?", "null", "-")
VERSIONS = tuple(
    sorted(
        (path.stem[len("model_v") :] for path in CONFIG_DIR.glob("model_v*.json")),
        key=lambda version: tuple(int(part) for part in version.split(".")),
    )
)
SCENARIOS = (
    ("clean", 0.0),
    ("missing", 0.10),
    ("missing", 0.30),
    ("outliers", 0.05),
    ("outliers", 0.10),
    ("messy", 0.20),
    ("messy", 0.50),
    ("combined", 0.10),
    ("combined", 0.20),
)


def corrupt(raw: pd.DataFrame, kind: str, rate: float, rng) -> pd.DataFrame:
    """Return a seeded, row-preserving corruption of raw CSV values."""
    if kind not in {"missing", "outliers", "messy", "combined"}:
        if kind == "clean" and rate == 0:
            return raw.copy()
        raise ValueError(f"Unknown corruption scenario: {kind!r}")
    if not 0 <= rate <= 1:
        raise ValueError("Corruption rate must be between 0 and 1.")

    damaged = raw.copy()
    if kind in {"missing", "combined"}:
        for column in FEATURE_COLS:
            mask = rng.random(len(damaged)) < rate
            damaged.loc[mask, column] = rng.choice(MISSING_TOKENS, int(mask.sum()))

    if kind in {"outliers", "combined"}:
        outlier_rate = rate if kind == "outliers" else rate / 2
        for column in NUMERIC_COLS:
            values = damaged[column].astype(str)
            eligible = values.str.strip().ne("") & ~values.str.lower().isin(
                MISSING_TOKENS
            )
            mask = (rng.random(len(damaged)) < outlier_rate) & eligible.to_numpy()
            for row in np.flatnonzero(mask):
                try:
                    value = float(str(damaged.at[row, column]).replace(",", "."))
                except ValueError:
                    continue
                operation = int(rng.integers(0, 5))
                if column == "carat" and operation == 4:
                    value *= 100
                elif column in {"x", "y"} and operation == 4:
                    damaged.at[row, column], damaged.at[row, "z"] = (
                        damaged.at[row, "z"],
                        damaged.at[row, column],
                    )
                    continue
                elif operation == 0:
                    value *= 10
                elif operation == 1:
                    value /= 10
                elif operation == 2:
                    value = 0.0
                else:
                    value = -value
                damaged.at[row, column] = f"{value:g}"

    if kind in {"messy", "combined"}:
        for column in CATEGORY_LEVELS:
            values = damaged[column].astype(str)
            eligible = values.str.strip().ne("") & ~values.str.lower().isin(
                MISSING_TOKENS
            )
            mask = (rng.random(len(damaged)) < rate) & eligible.to_numpy()
            for row in np.flatnonzero(mask):
                value = str(damaged.at[row, column]).strip()
                operation = int(rng.integers(0, 4))
                if column == "cut" and operation == 0:
                    damaged.at[row, column] = {
                        "Ideal": "Idael",
                        "Very Good": "VG",
                        "Premium": "Prem",
                    }.get(value, value.upper())
                elif column == "clarity" and operation == 0:
                    damaged.at[row, column] = value.replace("1", "l")
                elif column == "color" and operation == 0:
                    damaged.at[row, column] = f"Color: {value}"
                elif operation == 1:
                    damaged.at[row, column] = f"  {value.lower()} "
                elif operation == 2:
                    damaged.at[row, column] = value.upper()
                else:
                    damaged.at[row, column] = f"{column.capitalize()}: {value}"

        for column in NUMERIC_COLS:
            values = damaged[column].astype(str)
            eligible = values.str.strip().ne("") & ~values.str.lower().isin(
                MISSING_TOKENS
            )
            mask = (rng.random(len(damaged)) < rate) & eligible.to_numpy()
            for row in np.flatnonzero(mask):
                value = str(damaged.at[row, column]).strip()
                if "." in value and "," not in value:
                    damaged.at[row, column] = value.replace(".", ",", 1)
                else:
                    unit = {
                        "carat": " ct",
                        "depth": "%",
                        "table": "%",
                    }.get(column, " mm")
                    damaged.at[row, column] = f"{value}{unit}"

    return damaged


def run_stress_test(run_id: str, seeds: tuple[int, ...]) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError("Run id may contain only letters, digits, dots, underscores, and hyphens.")
    if not seeds:
        raise ValueError("At least one random seed is required.")

    raw_train = pd.read_csv(TRAIN_CSV, dtype=str, keep_default_na=False)
    raw_development = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
    train = standardize(raw_train)
    development = standardize(raw_development)
    y_train = train.value_band.map(LABEL_TO_INT).to_numpy()
    y_development = development.value_band.map(LABEL_TO_INT).to_numpy()
    if pd.isna(y_train).any() or pd.isna(y_development).any():
        raise ValueError("Unknown or missing labels in the supplied labelled data.")

    configured_model = make_model().fit(train, y_train)
    simple_preprocessing_model = make_model(
        cat_strategy="mode",
        repair=False,
        numeric_strategy="median",
    ).fit(train, y_train)
    pipelines = {
        "configured": configured_model,
        "median_mode_no_repair": simple_preprocessing_model,
    }

    records = []
    for kind, rate in SCENARIOS:
        scenario_seeds = (seeds[0],) if kind == "clean" else seeds
        for seed in scenario_seeds:
            rng = np.random.default_rng(SEED + seed)
            damaged = (
                raw_development.copy()
                if kind == "clean"
                else corrupt(raw_development, kind, rate, rng)
            )
            prepared = standardize(damaged)
            for pipeline_name, model in pipelines.items():
                predictions = model.predict(prepared)
                records.append(
                    {
                        "run_id": run_id,
                        "model_version": MODEL_NAME,
                        "scenario": kind,
                        "rate": rate,
                        "seed": seed,
                        "pipeline": pipeline_name,
                        "macro_f1": float(
                            f1_score(
                                y_development, predictions, average="macro"
                            )
                        ),
                        "accuracy": float(
                            accuracy_score(y_development, predictions)
                        ),
                    }
                )
        print(f"{MODEL_NAME}: {kind} at rate {rate:g} complete", flush=True)

    run_dir = EXPERIMENT_DIR / "stress_tests" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    results = pd.DataFrame(records)
    results.to_csv(run_dir / "results.csv", index=False)
    summary = (
        results.groupby(["scenario", "rate", "pipeline"], sort=False)
        .macro_f1.agg(["mean", "std"])
        .reset_index()
    )
    summary["std"] = summary["std"].fillna(0.0)
    summary.to_csv(run_dir / "summary.csv", index=False)

    clean_scores = summary[summary.scenario == "clean"].set_index("pipeline")["mean"]
    manifest = {
        "run_id": run_id,
        "model_version": MODEL_NAME,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(train)),
        "development_rows": int(len(development)),
        "seeds": list(seeds),
        "scenarios": [{"name": name, "rate": rate} for name, rate in SCENARIOS],
        "configured_preprocessing": MODEL_CONFIG["pipeline"],
        "clean_macro_f1": {
            pipeline: float(score) for pipeline, score in clean_scores.items()
        },
        "model_config_sha256": sha256_file(MODEL_CONFIG_PATH),
        "data_sha256": {
            "train.csv": sha256_file(TRAIN_CSV),
            "development.csv": sha256_file(DEV_CSV),
        },
        "result_files": ["results.csv", "summary.csv"],
        "stress_test_directory": str(run_dir.relative_to(EXPERIMENT_DIR.parents[1])),
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    stress_history_path = EXPERIMENT_DIR.parent / "stress_test_history.csv"
    configured_worst = summary[
        (summary.pipeline == "configured") & (summary.scenario != "clean")
    ]["mean"].min()
    simple_worst = summary[
        (summary.pipeline == "median_mode_no_repair")
        & (summary.scenario != "clean")
    ]["mean"].min()
    history_row = pd.DataFrame(
        [
            {
                "run_id": run_id,
                "model_version": MODEL_NAME,
                "evaluated_at_utc": manifest["evaluated_at_utc"],
                "stress_test_directory": manifest["stress_test_directory"],
                "clean_configured_macro_f1": clean_scores["configured"],
                "worst_configured_macro_f1": float(configured_worst),
                "worst_median_mode_macro_f1": float(simple_worst),
                "model_config_sha256": manifest["model_config_sha256"],
                "train_sha256": manifest["data_sha256"]["train.csv"],
                "development_sha256": manifest["data_sha256"]["development.csv"],
            }
        ]
    )
    if stress_history_path.exists():
        stress_history = pd.read_csv(stress_history_path)
        stress_history = pd.concat(
            [stress_history, history_row], ignore_index=True
        )
    else:
        stress_history = history_row
    stress_history.to_csv(stress_history_path, index=False)
    print(f"{MODEL_NAME}: stress-test results saved to {run_dir}")
    return run_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the stress test separately for every model configuration.",
    )
    parser.add_argument(
        "--worker-version",
        choices=VERSIONS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Deterministic corruption seeds (default: 0 1 2).",
    )
    parser.add_argument(
        "--run-id",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.all and args.worker_version:
        parser.error("--all cannot be combined with --worker-version.")
    if args.all:
        for version in VERSIONS:
            environment = os.environ.copy()
            environment["DIAMOND_MODEL_VERSION"] = version
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            print(f"Stress-testing model_v{version} ({run_id})", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.stress_test",
                    "--worker-version",
                    version,
                    "--run-id",
                    run_id,
                    "--seeds",
                    *[str(seed) for seed in args.seeds],
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=environment,
                check=True,
            )
        return

    version = args.worker_version or MODEL_CONFIG["version"]
    if version != MODEL_CONFIG["version"]:
        parser.error(
            f"Environment selected model_v{MODEL_CONFIG['version']}, "
            f"but worker requested model_v{version}."
        )
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_stress_test(run_id, tuple(args.seeds))


if __name__ == "__main__":
    main()
