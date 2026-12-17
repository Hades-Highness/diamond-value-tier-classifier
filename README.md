# The Unseen Market Challenge

This repository contains our final group project for a university Machine
Learning course. It explores traditional machine-learning methods for
predicting diamond value tiers from their recorded characteristics.

## Final release: v1.2-final

**v1.2-final is the release of `model_v1.2`; the model itself is unchanged.**
`model_v1.2` already combines everything kept from the v1.x line (v1.0's
ensemble, v1.1's robust file reading, v1.2's monotone member), and every idea
tried after it failed the adoption rule fixed before running, including two
attempts at a `model_v2.0` (see below and `models/MODEL_VERSIONS.md`). The release
was first tagged `v2.0-final`; it was renamed `v1.2-final` because no v2.0 model
passed.

| | |
|---|---|
| Final model | soft vote of ordinal logit (own implementation), gradient boosting, extra-trees and monotone ordinal boosting, behind physics-based repair, imputation and grade marginalisation |
| CV Macro-F1, 5×3 on `train.csv` | 0.961 (0.960969 ± 0.004460) |
| CV Macro-F1, 5×3 on all 7,200 labelled rows | 0.960 (0.959648) |
| Held-out development Macro-F1 / accuracy | 0.951 (95% CI 0.941–0.961) / 95.2% |
| Budget ↔ Premium confusions on development | 0 |
| Final predictions | `final_predictions.csv` (1,400 rows: Budget 515, Mid-range 506, Premium 379) |

`final_predictions.csv` in the repository root is a copy of
`submissions/model_v1.2/final_predictions.csv`, the official submission.

## Experimental successor: `model_v2.0`

`model_v2.0` is an experimental candidate, not a replacement for the official
v1.2 model. It tests three live-challenge ideas: models that ignore a grade
when that grade is missing, adjacent-tier specialists when the main model's
confidence is below 0.7, and deviations from reference depth/table proportions
plus a five-seed Extra Trees average.

The supplied train, development, and test files contain tier labels but no
exact prices. Therefore v2.0 cannot identify stones literally near $1,500 or
$5,000; its border specialists instead distinguish the adjacent label pairs
(Budget/Mid-range and Mid-range/Premium). This proxy must be evaluated, not
treated as proof that the dollar thresholds are learned.

The full 5×3 CV validation scored 0.9538 Macro-F1 (v1.2: 0.9610); development
Macro-F1 was 0.9446 (v1.2: 0.9507). Its mean configured stress score was
0.9327 (v1.2: 0.9380). It fails both accuracy and robustness adoption checks,
so it is not the final model. v1.2 was re-evaluated on the same Python 3.13.1
runtime for this comparison; before any release decision, repeat validation on
the documented Python 3.14.8 runtime.

Evaluate the candidate before considering it for release:

```powershell
$env:DIAMOND_MODEL_VERSION = "2.0"
python -m src.evaluate
python -m src.stress_test
```

Keep v1.2 as the official model unless the candidate improves the
pre-established selection criteria and does not regress on held-out
development or robustness checks. `python -m src.train` writes v2.0 artifacts
only after its evaluation has been recorded; it does not change
`final_predictions.csv`.

A second, pre-registered v2.0 search tested eight variants of v1.2 with the
same rules as the earlier trials (missing-grade specialists, border models,
cut-proportion features, seed bagging, all combined, and two stronger grade
guessers): `python -m src.v2_search` and `python -m src.v2_grade_search`,
results in `experiments/v2_search/` and `experiments/v2_grade_search/`. None
passed; the best (a stronger grade guesser) matched v1.2 on clean data
(all-rows CV 0.9592 vs 0.9596) and changed only 9 of the 1,400 test
predictions. v1.2 therefore stays the final model.

Reproduce and check the release:

```powershell
pip install -r requirements.txt
python -m tests.test_pipeline           # quick self-checks
python -m src.train                      # refit on train + development; rewrites submissions/model_v1.2/
python -m tests.torture_test             # 26 messy file formats
```

On the day of the live challenge:

```powershell
python -m src.predict --input path\to\live.csv --output live_predictions.csv
```

## Project layout

- `configs/config.py` selects the active model version and central project paths.
- `configs/model_vX.Y.json` stores that version's model, pipeline, seed, and
  validation settings.
- `models/MODEL_VERSIONS.md` documents each version's complete feature
  specification, estimator inputs, results, limitations, and changes from its
  parent version.
- `data/raw/` contains the three course-provided CSV files; keep them unchanged.
- `src/eda.py` is the exploratory data analysis; its tables and figures are in
  `experiments/eda/` (missing values, correlations, the clarity Simpson's paradox,
  the physical relations between weight and dimensions).
- `src/` contains data cleaning, geometric repair, features, estimators,
  evaluation, training, and prediction code.
- `experiments/model_vX.Y/` contains the latest evaluation outputs for that
  version. Timestamped evaluations are also preserved under
  `experiments/model_vX.Y/runs/`.
- `experiments/model_vX.Y/stress_tests/` contains dated robustness runs for
  each model version.
- `experiments/run_history.csv` records the UTC date, scores, config hash, and
  data hashes for every evaluation run.
- `experiments/stress_test_history.csv` indexes dated stress-test runs across
  model versions.
- `experiments/model_vX.Y/torture_tests/` contains dated messy-file runs (26
  file-format scenarios), indexed in `experiments/torture_test_history.csv`.
- `models/model_vX.Y/` contains the fitted model and provenance manifest.
- `submissions/model_vX.Y/` contains the predictions created by that version.
- `final_predictions.csv` is the official submission (copy of `submissions/model_v1.2/`).
- `reports/` contains the final report (`report.pdf`), the presentation deck
  (`presentation.pptx`, `presentation.pdf`) and the team details (`team.json`).

## Environment

Python 3.14 (tested with 3.14.8) is the project runtime; `requirements.txt` pins
the exact package versions recorded in the model manifests. Create a local environment; do not include
the `.venv/` directory in the project archive or repository.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the project

Run commands from this project root.

```powershell
# Exploratory data analysis: tables and figures in experiments/eda/
python -m src.eda

# Focused pipeline checks
python -m tests.test_pipeline

# Evaluate the active version: repeated CV on train.csv, then one held-out
# evaluation on development.csv. The dated run is retained.
python -m src.evaluate

# Evaluate every configured version and keep a separate dated run for each.
python -m src.run_experiments

# Or evaluate selected versions without editing source files.
$env:DIAMOND_MODEL_VERSION = "1.2"
python -m src.run_experiments --versions 0.4 0.5 1.0 1.2

# Stress-test the active model or every configured version.
python -m src.stress_test
python -m src.stress_test --all

# Messy-file torture test of the active version (26 file formats: separators,
# encodings, junk lines, headers with units, columns in other units, ...).
python -m tests.torture_test

# Paired comparison of two versions on identical CV folds (add --all-labelled for
# 5x3 CV on train + development as well).
python -m src.compare_versions 1.0 1.2 --all-labelled

# Evaluate a specific saved version without editing source files.
$env:DIAMOND_MODEL_VERSION = "0.1"
python -m src.evaluate
$env:DIAMOND_MODEL_VERSION = "1.2"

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

From `model_v1.1`, input files may be messy: comma, semicolon, tab or pipe
separators; UTF-8, UTF-16 or Windows encodings; title lines above the header,
repeated header lines and "Total" lines; headers with units (`Carat (ct)`,
`Length (mm)`); and whole columns in other units (dimensions in cm, carat in
points or grams). Every fix is listed in the `_quality.json` report.

## Model versions

`DIAMOND_MODEL_VERSION` selects a version for a command; if it is unset, the
project uses the final model, `1.2` (`FINAL_MODEL_VERSION` in `configs/config.py`). Set it to `0.1` through `0.6`, `1.0`, `1.1`, or experimental `2.0` to reproduce or evaluate another version. The matching
`configs/model_v<version>.json` is the authoritative configuration. A version
must have its own configuration file; a missing or mismatched version fails
explicitly. Evaluation and training create their version-specific output
directories automatically.

Create a new model version when the algorithm, features, preprocessing, or
training configuration changes. Results from different versions are recorded
separately. Re-running a version refreshes its latest outputs and creates an
immutable timestamped run record.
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

`reports/team.json` lists the team (Nova Team) and its two members; each
member's contribution is still to be filled in. The final report
(`reports/report.pdf`) and slides (`reports/presentation.pptx`, `.pdf`) for
`model_v1.2` are in `reports/`. Student IDs are kept out of this public
repository.
