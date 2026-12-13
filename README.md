# The Unseen Market Challenge

This repository contains our final group project for a university Machine
Learning course. It explores traditional machine-learning methods for
predicting diamond value tiers from their recorded characteristics.

## Project layout

- `configs/config.py` selects the active model version and central project paths.
- `configs/model_vX.Y.json` stores that version's model, pipeline, seed, and
  validation settings.
- `models/MODEL_VERSIONS.md` documents each version's complete feature
  specification, estimator inputs, results, limitations, and changes from its
  parent version.
- `data/raw/` contains the three course-provided CSV files; keep them unchanged.
- `src/` contains data cleaning, geometric repair, features, estimators,
  evaluation, training, and prediction code.
- `experiments/model_vX.Y/` contains the latest evaluation outputs for that
  version. Re-running evaluation replaces those outputs; there is no per-run
  directory.
- `models/model_vX.Y/` contains the fitted model and provenance manifest.
- `submissions/model_vX.Y/` contains the predictions created by that version.
- `reports/` contains the team declaration and final presentation deliverables.

## Environment

Python 3.13 is the project runtime. Create a local environment; do not include
the `.venv/` directory in the project archive or repository.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the project

Run commands from this project root.

```powershell
# Focused pipeline checks
python -m tests.test_pipeline

# Evaluate the active version: repeated CV on train.csv, then one held-out
# evaluation on development.csv. This writes the latest results for that version.
python -m src.evaluate

# Evaluate a specific saved version without editing source files.
$env:DIAMOND_MODEL_VERSION = "0.1"
python -m src.evaluate
$env:DIAMOND_MODEL_VERSION = "1.0"

# After model selection, fit on train + development and write the test predictions.
python -m src.train

# Predict another CSV using the active version's saved model.
python -m src.predict --input path\to\new_data.csv --output predictions.csv
```

`src.evaluate` must be run before `src.train` for the official development
evaluation: the training command then fits on both labelled files, so its
result is not an independent development score.

The submission CSV has exactly `record_id,predicted_label`, one row per test
record, with labels `Budget`, `Mid-range`, or `Premium`.

## Model versions

`DIAMOND_MODEL_VERSION` selects a version for a command; if it is unset, the
project uses `1.0`. Set it to `0.1` through `0.6` to reproduce the recorded
baseline and intermediate experiments. The matching
`configs/model_v<version>.json` is the authoritative configuration. A version
must have its own configuration file; a missing or mismatched version fails
explicitly. Evaluation and training create their version-specific output
directories automatically.

Create a new model version when the algorithm, features, preprocessing, or
training configuration changes. Results from different versions are recorded
separately. Re-running the same version refreshes its latest outputs.
When creating a version, add its JSON config and output directories, then add a
version entry to `models/MODEL_VERSIONS.md` using the template there. The
version registry describes the human-readable differences; the JSON config
remains authoritative for the exact executable parameters.

## Validation protocol

All recorded versions use stratified 5-fold cross-validation repeated 3 times
on `train.csv`, with fitted preprocessing refit inside each fold. Each model is
then fitted on `train.csv` and scored once on `development.csv`.
`final_test_features.csv` labels are not available and are not used to select
or tune a model.

The project uses traditional scikit-learn estimators and a custom ordinal
logistic model. Neural networks, XGBoost, LightGBM, CatBoost, external price
labels, and `record_id` as a feature are not used.

## Submission and team details

Fill in the two real team members and their actual contributions in
`reports/team.json` before preparing the final report and presentation. The
existing PDFs from the source project are intentionally not copied because
they contain four member placeholders and unverified team declarations.
