# Model Versions: Experimental Progression and Final Synthesis

This registry documents the hypotheses, methods, evidence, and selection
decisions behind every evaluated model. Each configuration in
`configs/model_vX.Y.json` is paired with its evaluation record under
`experiments/model_vX.Y/`, a fitted artifact and manifest under
`models/model_vX.Y/`, and a prediction file under
`submissions/model_vX.Y/`. The version-specific configuration and artifact
manifest are the machine-readable provenance records.

## Evaluation protocol and results

All versions use the same fixed training/development split and seed. Candidate
selection uses stratified five-fold cross-validation repeated three times on
the 5,400-row training set (15 fold-level Macro-F1 values), followed by one
held-out evaluation on the 1,800-row development set. The test labels are not
used in model development. Development scores below are therefore distinct
from the final-test predictions produced by models refit on all 7,200 labelled
rows.

| Version | Scientific role | CV Macro-F1 (mean ± fold SD) | Dev Macro-F1 | Dev accuracy |
|---|---|---:|---:|---:|
| `model_v0.1` | Majority-class reference | 0.180246 ± 0.000136 | 0.180246 | 0.370556 |
| `model_v0.2` | Carat-threshold baseline | 0.855905 ± 0.010256 | 0.843377 | 0.842778 |
| `model_v0.3` | Scaled K-nearest-neighbours trial | 0.936364 ± 0.006566 | 0.918449 | 0.920000 |
| `model_v0.4` | Geometry-aware ordinal model | 0.955329 ± 0.005443 | 0.946185 | 0.947778 |
| `model_v0.5` | Ordinal/gradient-boosting soft vote | 0.958590 ± 0.005372 | 0.950593 | 0.951667 |
| `model_v0.6` | Log-volume feature ablation | 0.959298 ± 0.004393 | 0.951486 | 0.952778 |
| `model_v1.0` | **Final Synthesis Model** | **0.959558 ± 0.004262** | **0.950370** | **0.951667** |
| `model_v1.1` | v1.0 + robust file reading (live challenge) | 0.959558 ± 0.004262 | 0.950370 | 0.951667 |
| `model_v1.2` | **v1.1 + monotone ordinal boosting (current default)** | **0.960969 ± 0.004460** | **0.950708** | **0.952222** |

Scores are reported to six decimal places from the recorded experiment index
and per-version metrics. Cross-validation standard deviations describe
variation across the 15 fold scores; they are not confidence intervals for
independent datasets.

## `model_v2.0` — experimental live-challenge candidate

This is an evaluated research candidate, not an approved replacement for
v1.2. It adds:

1. Three grade-omission specialists. Each is trained with one of cut, colour,
   or clarity held constant, and is used when that grade is absent; if several
   are absent, their specialist probabilities are averaged.
2. Two adjacent-tier specialists, one for Budget/Mid-range and one for
   Mid-range/Premium. When the main prediction's maximum probability is below
   0.7, the specialist for the more probable adjacent pair refines that pair's
   probabilities while retaining the main model's probability mass for the
   pair.
3. Absolute depth/table deviations from reference proportions (61.5% and
   56.5%) for the gradient-boosting and Extra Trees views, and an Extra Trees
   probability average over five fixed seeds.

The source files do not include exact prices, only the three value-band
labels. It is therefore impossible to isolate examples literally near the
$1,500 and $5,000 boundaries; adjacent-label specialists are an explicit
proxy, not price-threshold models. The full repeated-CV, held-out development,
and three-seed stress protocol was run on Python 3.13.1, with v1.2 re-evaluated
on the same runtime. The final-code v2.0 validation scored 0.953816 ± 0.005677
in 5×3 CV and 0.944568
development Macro-F1 (accuracy 0.945556). Relative to v1.2, its paired CV
difference was -0.007152 (p = 0.000041; v2.0 was better on 1/15 folds), and
development Macro-F1 was lower by 0.006140. The three-seed stress-test mean
was 0.932687 (v1.2: 0.938023), with worst configured scores of 0.903795 and
0.908880 respectively. It fails both accuracy and robustness adoption checks;
the active default and official submission therefore remain `model_v1.2`.
Before any release decision, repeat validation on the documented Python 3.14.8
runtime. Detailed results are under `experiments/model_v2.0/`. The v2.0
configuration is authoritative in `configs/model_v2.0.json`.

## Dated re-evaluation and robustness runs

Every configured version was re-evaluated on 2026-12-13 UTC (2026-12-14 in
the project's UTC+08:00 local time). Each evaluation used repeated
stratified 5-fold CV on `train.csv` and one held-out score on
`development.csv`. Stress runs used three deterministic corruption seeds;
the minimum is taken over missing, outlier, messy-text, and combined
scenarios. The simple-preprocessing column uses the same estimator with
median imputation, mode grade filling, and no geometric repair.

| Version | Evaluation UTC | Stress-test UTC | Clean dev Macro-F1 | Worst configured stress Macro-F1 | Worst simple-preprocessing Macro-F1 |
|---|---|---|---:|---:|---:|
| `model_v0.1` | 17:26 | 17:37 | 0.1802 | 0.1802 | 0.1802 |
| `model_v0.2` | 17:27 | 17:37 | 0.8434 | 0.6951 | 0.6951 |
| `model_v0.3` | 17:28 | 17:38 | 0.9184 | 0.7764 | 0.7764 |
| `model_v0.4` | 17:28 | 17:38 | 0.9462 | 0.9087 | 0.7298 |
| `model_v0.5` | 17:31 | 17:39 | 0.9506 | 0.9106 | 0.7377 |
| `model_v0.6` | 17:34 | 17:40 | 0.9515 | 0.9135 | 0.7401 |
| `model_v1.0` | 17:37 | 17:41 | 0.9504 | 0.9120 | 0.7397 |
| `model_v1.1` | 2026-12-14 07:28 | 2026-12-14 07:30 | 0.9504 | 0.9120 | 0.7397 |
| `model_v1.2` | 2026-12-14 07:45 | 2026-12-14 07:48 | 0.9507 | 0.9108 | 0.7408 |

These are dated reruns, not replacements for the original model-selection
history above. Full per-run fold scores, metrics, scenarios, seeds, and input
hashes are retained under `experiments/model_vX.Y/`; the cross-version
indexes are `experiments/run_history.csv` and
`experiments/stress_test_history.csv`. All versions' lowest stress score
occurred with 30% of cells missing, except the majority baseline, whose
predictions are unaffected by input corruption.

## Iterative experimental record

### `model_v0.1` — establish a meaningful baseline

The initial candidate always predicts the majority class, with median numeric
imputation and no geometry repair. Its development accuracy is 0.370556, but
its Macro-F1 is only 0.180246. This establishes that accuracy alone is not an
adequate selection criterion for the three-tier target. The model is retained
as a reference, not as a viable predictor.

### `model_v0.2` — test the dominant size signal

The majority predictor is replaced with two carat cutoffs learned to maximize
training-fold Macro-F1. Development Macro-F1 rises to 0.843377, demonstrating
that carat is a strong signal. The large improvement justifies more expressive
models, while the carat-only rule remains too limited to capture grade and
measurement information.

### `model_v0.3` — assess a local nonlinear model

Scaled, distance-weighted K-nearest neighbours (`k=15`) uses log-carat,
ordinal grades, depth, table, and dimensions. Development Macro-F1 is 0.918449:
better than the simple baselines, but below subsequent geometry-aware and
ensemble candidates. This trial motivates a model that can exploit
measurement structure without relying only on local distances.

### `model_v0.4` — incorporate physical consistency

This version introduces geometric consistency repair and
geometry-informed numeric imputation, together with probabilistic
marginalization over missing grades and a cumulative-logit ordinal estimator.
It reaches 0.955329 CV Macro-F1 and 0.946185 development Macro-F1. The
improvement supports retaining the geometry-aware preprocessing and ordinal
structure as the core of later candidates.

### `model_v0.5` — test complementary ensemble members

Gradient boosting is added to the v0.4 ordinal model, with class probabilities
combined by an unweighted soft vote. The development Macro-F1 increases to
0.950593 and CV Macro-F1 to 0.958590. The result supports combining the
interpretable ordinal component with a nonlinear tree-based learner.

### `model_v0.6` — isolate the contribution of log-volume

Extra Trees is added to the v0.5 ensemble, and its feature view is augmented
with `lvol = log(x * y * z)`. This is a targeted feature ablation, not an
independent modeling direction. The result is 0.959298 CV Macro-F1 and
0.951486 development Macro-F1. Relative to v1.0, the CV mean difference is
-0.000260 (paired-test p=0.534), while the development score is higher by
0.001116. Given the small, inconclusive CV difference and the single held-out
development comparison, the evidence does not establish a generalizable gain
from passing `lvol` to the final estimator. The trial is preserved because it
informs the final feature-selection decision.

## `model_v1.0` — Final Synthesis Model

Version 1.0 is the conclusion of the preceding experiments, not an unrelated
random model. It consolidates the geometry-aware imputation and repair first
introduced in v0.4, the soft-voting strategy supported by v0.5, and the
feature-engineering evidence from v0.6, including the explicit evaluation of
log-volume. The final feature set reflects the v0.6 ablation decision:
`lvol` is calculated by the shared feature pipeline but is not passed to the
selected Extra Trees estimator, because the measured improvement was small
and inconclusive. This distinction between an engineered candidate feature
and a selected estimator input is intentional and keeps the final choice
consistent with the recorded evidence.

### Final pipeline

The model predicts `Budget`, `Mid-range`, or `Premium` from carat, cut, color,
clarity, depth, table, and dimensions. `record_id` is preserved for matching
predictions to input rows and is excluded from estimator features.

1. **Input normalization:** numeric values and grade labels are standardized;
   missing and physically implausible measurements are represented as missing.
2. **Geometry-aware preprocessing:** fitted relations between dimensions,
   depth, carat, and volume identify inconsistent measurements and provide
   geometry-derived imputations. Training-fold fits are isolated during CV.
3. **Missing-grade uncertainty:** grade classifiers estimate probabilities
   for missing cut, color, or clarity values. The final model marginalizes
   predictions over plausible grades rather than committing to one guessed
   category.
4. **Soft-voting ensemble:** class probabilities from the three configured
   estimators are averaged without weights.

| Member | Principal inputs | Configuration |
|---|---|---|
| Cumulative-logit ordinal model | Log-carat, one-hot grades, depth, table | `knots=0`, `inter=false`, `alpha=0.0001` |
| Gradient boosting | Log-carat, ordinal grades, depth, table | `n_estimators=800`, `learning_rate=0.025`, `max_depth=2`, `subsample=0.8` |
| Extra Trees | Gradient-boosting feature set plus `x`, `y`, `z` | `n_estimators=500`, `min_samples_leaf=4`, `max_features=1.0` |

The deterministic seed is 42. The complete hyperparameters, validation
settings, and preprocessing choices are recorded in
`configs/model_v1.0.json`.

### Selection evidence and interpretation

The final model records 0.959558 mean CV Macro-F1 (fold SD 0.004262) and
0.950370 development Macro-F1 (95% bootstrap CI 0.940552–0.960572). The
development accuracy is 0.951667. v0.6 has a marginally higher development
score, but its paired CV comparison with v1.0 does not provide evidence of a
reliable improvement. Version 1.0 therefore selects the simpler estimator
feature view while retaining the geometric pipeline and ensemble combination
that were supported across the progression.

After model selection, the v1.0 deployment artifact is fitted on the combined
7,200-row train and development set. Its final-test predictions are stored in
`submissions/model_v1.0/final_predictions.csv`; they are not used to calculate
the development metrics above. The corresponding manifest records the
configuration and data hashes, software versions, training inputs, and
prediction-file details.

## `model_v1.1` — robust reading of messy input files

**Hypothesis.** The live in-class file has "more challenging data quality". The
v1.0 cell-level cleaning handles messy *values*, but a messy *file* could still
break prediction: before this version, a semicolon- or tab-separated file was
read as a single column (every feature missing, development Macro-F1 0.18), a
UTF-16 file was decoded as garbage, title or "Total" lines became extra
predicted rows, and a file combining these problems crashed.

**Change.** Only the input reader (`src/cleaning.py`) changes; the estimator
and every hyperparameter are those of v1.0.

- Encoding: byte-order marks, UTF-16 without BOM, UTF-8, then Windows-1252.
- Separator: comma, semicolon, tab or pipe, chosen as the one giving the most
  rows with the same number (>= 5) of fields.
- Header: the first line (within 30) naming at least four known columns; lines
  above it are skipped. Without a header, the standard column order is assumed.
- Repeated header lines and non-record lines (all features empty and an
  identifier unlike the others, e.g. "Total rows: 1800") are removed.
- Whole columns in another unit are rescaled per file: dimensions in cm (median
  0.15–1.2), carat in points (median >= 15) or grams (carat / (0.0061·x·y·z)
  between 0.14 and 0.28; 0.0061 is the jeweller's rule of thumb, a physical
  constant, not a fitted statistic). Single wrong cells are still left to the
  plausibility ranges and the geometric repair.
- More grade spellings: bracketed notes ("D (colorless)"), zeros typed for the
  letter O ("G00D"), one-letter cut codes.

**Evidence.** The three course files parse to identical frames before and after
the change, so CV (0.959558 ± 0.004262), development (0.950370) and the test
predictions are identical to v1.0 (byte-for-byte equal prediction files). The new
`tests/torture_test.py` rewrites development.csv in 26 file formats and scores
each with the version fitted on train.csv only:

| Scenario group | v1.1 development Macro-F1 |
|---|---:|
| Clean file | 0.9504 |
| `;` + decimal commas, tab, pipe separators | 0.9504 |
| UTF-8 BOM, UTF-16, Windows-1252 | 0.9504 |
| Title line, repeated header, "Total" line | 0.9504 |
| Headers with units, shuffled / extra columns, no `record_id` | 0.9504 |
| Dimensions in cm, carat in points or grams | 0.9504 |
| Messy grade spellings, cells with units, sentinels (999, -1, #N/A) | 0.9504 |
| Everything combined | 0.9499 |
| Whole `clarity` column absent | 0.8798 |

25 of 26 scenarios stay within 0.003 of the clean score. The exception is a file
without any clarity column: that information cannot be recovered from the other
columns, and marginalising over the possible grades is already the appropriate
treatment. The dated run is under `experiments/model_v1.1/torture_tests/`.

**Decision.** Keep: same accuracy, much safer on messy files. A
`.gitattributes` rule now keeps `data/raw/*.csv` byte-identical on checkout, so
the recorded SHA-256 hashes also match on Windows, where `core.autocrlf` would
otherwise rewrite line endings.

## `model_v1.2` — monotone ordinal boosting as a fourth member

**Hypothesis.** Price can only rise with carat, colour and clarity at otherwise
equal characteristics. A boosted model forced to respect this ordering should
behave more sensibly near the $1,500 and $5,000 boundaries, where all remaining
errors lie, and add a different view to the v1.0 ensemble.

**Change.** A fourth soft-vote member, `mono_boost`: Frank–Hall ordinal
decomposition (two binary models for P(tier > Budget) and P(tier > Mid-range))
with histogram gradient boosting constrained to be non-decreasing in log-carat,
colour and clarity; cut, depth and table are unconstrained. Settings: learning
rate 0.03, 600 iterations, 15 leaves, the best of four settings by CV (cut
constrained or not × two learning-rate/iteration pairs). The input reader and
the other three members are those of v1.1.

**Evidence.** Fold-level comparisons use identical CV splits
(`python -m src.compare_versions 1.0 1.2 --all-labelled`, run
`experiments/comparisons/20261214T075733.070896Z_v1.0_vs_v1.2/`):

| Comparison with v1.0 | v1.0 | v1.2 | Difference | Folds v1.2 better | Paired p |
|---|---:|---:|---:|---:|---:|
| 5×3 CV on `train.csv` | 0.959558 | 0.960969 | +0.001410 | 12/15 | 0.075 |
| 5×3 CV on train + development (7,200 rows) | 0.958085 | 0.959648 | +0.001563 | 12/15 | 0.013 |
| Held-out development Macro-F1 | 0.950370 | 0.950708 | +0.000338 | — | — |

Development accuracy 0.952222 (95% bootstrap CI for Macro-F1 0.940938–0.960923);
per-class F1 Budget 0.9819, Mid-range 0.9333, Premium 0.9369; still no
Budget↔Premium errors. Robustness is unchanged: worst stress-test score 0.9108
(v1.0 0.9120) and 25/26 torture-test scenarios at the clean score. Six of the
1,400 test predictions differ from v1.1 (Budget 515, Mid-range 506, Premium 379).
On its own, monotone boosting was not better than ordinary boosting
(0.9585 CV); its value is as an additional, differently constrained ensemble
member.

**Decision.** Adopt as the default version. The gain is small (about +0.15
points) and on `train.csv` alone it is suggestive rather than significant
(p = 0.075); on all 7,200 labelled rows the same comparison is significant
(p = 0.013) and v1.2 is better on 12 of 15 folds in both settings, while it is
never worse on development or under stress. The selection objective here is
the highest expected Macro-F1, because additional accuracy is rewarded; under
the "simplest model within one standard error" rule used for v1.0, v1.0 would
remain the choice. Both are retained, so either can be submitted.

## Trials after `model_v1.2` (not adopted)

**Question.** Can any further variation of the v1.2 ensemble raise accuracy?
Five candidates were scored on the same folds as the recorded v1.2 runs with
`python -m src.candidate_search` (run
`experiments/candidate_search/20261214T081316.937025Z/`). The adoption rule was
committed before running: on all 7,200 labelled rows the gain must exceed one
standard error of v1.2 (0.0014) with paired p < 0.05, and development Macro-F1
must not be lower. A reference run of v1.2 itself (C0) reproduced the recorded
scores exactly, confirming identical folds.

| Candidate | CV train (Δ vs v1.2) | CV all 7,200 rows (Δ, folds better, p) | Dev Macro-F1 | Decision |
|---|---:|---:|---:|---|
| C1: + calibrated RBF SVM | 0.9605 (−0.0005) | 0.9577 (−0.0019, 4/15, p = 0.023) | 0.9509 | Reject: worse |
| C2: + random forest | 0.9592 (−0.0018) | 0.9577 (−0.0020, 1/15, p < 0.001) | 0.9490 | Reject: worse |
| C3: log-volume in extra-trees | 0.9609 (−0.0000) | 0.9598 (+0.0002, 4/15, p = 0.21) | 0.9506 | Reject: no gain |
| C4: carat × grade interactions in GB | 0.9607 (−0.0002) | 0.9592 (−0.0005, 4/15, p = 0.14) | 0.9501 | Reject: no gain |
| C5: monotone member with 31 leaves | 0.9603 (−0.0007) | 0.9595 (−0.0001, 4/15, p = 0.67) | 0.9490 | Reject: no gain |

**Conclusion.** v1.2 remains the default. Adding more members of a kind already
present (a second forest, an SVM similar to the smooth ordinal model) dilutes
the ensemble, and extra features or capacity give nothing measurable. Together
with the error analysis (remaining errors concentrate at the price boundaries
and in rows with missing clarity), this indicates that the score is close to
the limit of what these columns allow.

### Training-data augmentation (not adopted)

**Question.** Does augmenting the training data raise accuracy, or make the model
more robust to messy files? Three variants of v1.2 were scored with
`python -m src.augmentation_search` (run
`experiments/augmentation_search/20261214T122544.355148Z/`). Augmented rows are
generated inside `fit`, from the training part of each fold only, so validation
folds and the development set never contribute. A no-augmentation run of the
wrapper reproduced v1.2's development score exactly.

Two rules were committed before running. **Accuracy:** the same rule as above.
**Robustness:** the mean Macro-F1 over all damaged development files (the
`src.stress_test` scenarios with seeds 0, 1, 2, plus three files with the whole
cut, colour or clarity column removed) must be at least +0.005 above v1.2, the
all-rows CV must not be significantly worse, and development Macro-F1 must be at
most 0.002 lower.

| Variant | CV all 7,200 rows (Δ, folds better, p) | Dev Macro-F1 | Damaged-file mean (Δ) | Decision |
|---|---:|---:|---:|---|
| v1.2 (reference) | 0.9596 | 0.9507 | 0.9353 | — |
| A1: noise copy (table ±0.5, depth ±0.2, z recomputed) | 0.9583 (−0.0014, 6/15, p = 0.009) | 0.9511 | 0.9363 (+0.0010) | Reject: CV worse |
| A2: SMOTE-style oversampling of Mid-range/Premium | 0.9591 (−0.0005, 5/15, p = 0.34) | 0.9492 | 0.9349 (−0.0005) | Reject: no gain |
| A3: copy with grades blanked (p = 0.3) | 0.9563 (−0.0033, 2/15, p < 0.001) | 0.9474 | 0.9340 (−0.0013) | Reject: worse |

**Conclusion.** v1.2 remains the default. The noise copy tracks the original rows
too closely to add information. The classes are already fairly balanced, so
oversampling has nothing to correct. Masking helps only where it was aimed (no
clarity column 0.8797 → 0.8812, no colour column 0.9254 → 0.9284), but it hurts
clean data. A likely reason: v1.2 already marginalises missing grades at
prediction time, while masked training rows are filled with a single imputed
grade, which adds noisy examples. The per-scenario scores are in
`robustness_summary.csv`.

### Learned combination and decision rules (not adopted)

**Question.** v1.2 averages its four members equally and predicts the most probable
tier. Does learning how to combine them, or shifting the decision towards some tiers,
raise Macro-F1? Four variants were scored with `python -m src.combination_search`
(run `experiments/combination_search/20261214T125418.151599Z/`) under the same
adoption rule as above, which was fixed before running.

The method is nested, so nothing leaks. In every outer fold (the same 5×3 folds as
v1.2), the combination is learned only from out-of-fold member probabilities, made by
an inner 5-fold CV on that fold's training part. The members are then refitted on the
whole training part and scored on the outer validation fold. The equal-weight
reference (B0) reproduced every recorded v1.2 fold score and the development score
exactly.

| Variant | CV all 7,200 rows (Δ, folds better, p) | Dev Macro-F1 | Decision |
|---|---:|---:|---|
| B0: equal average (= v1.2) | 0.9596 | 0.9507 | reference |
| B1: member weights minimising log-loss | 0.9580 (−0.0017, 5/15, p = 0.038) | 0.9482 | Reject: worse |
| B2: logistic-regression stacking | 0.9600 (+0.0003, 8/15, p = 0.71) | 0.9543 | Reject: no CV gain |
| B3: class multipliers tuned for Macro-F1 | 0.9587 (−0.0010, 3/15, p = 0.041) | 0.9510 | Reject: worse |
| B4: weights + class multipliers | 0.9581 (−0.0016, 5/15, p = 0.043) | 0.9495 | Reject: worse |

**Conclusion.** v1.2 remains the default.
- The learned weights put about 70 % on the monotone member and 0 % on gradient
  boosting, but this overfits the inner folds.
- The tuned class multipliers vary widely from fold to fold (Mid-range 0.72–1.02,
  Premium 0.74–1.32). There is no stable shift for them to learn.
- Stacking's higher development score (0.9543) is not supported by cross-validation
  (+0.0003, p = 0.71). It is within the ±0.01 sampling noise of an 1,800-row set, so
  adopting it on that basis would amount to tuning on the development set.

Equal averaging is the more reliable choice.

### Pre-registered v2.0 search (not adopted)

**Question.** Can a real `model_v2.0` be built from ideas aimed at the two weak spots
found by the error analysis: rows with a missing grade (about 10 % error vs 4.3 % on
complete rows) and stones near the price borders? This is the second v2.0 attempt,
next to the `model_v2.0` candidate above. Eight variants of v1.2 were scored with
`python -m src.v2_search` (run `experiments/v2_search/20261217T100649.727386Z/`) and
`python -m src.v2_grade_search` (run
`experiments/v2_grade_search/20261217T110816.403905Z/`). Both scripts were committed
before their full runs, with the same two rules as the augmentation search
(accuracy or robustness, see above). They wrap the unchanged v1.2 code, so no v1.2
file is modified.

| Variant | CV all 7,200 rows (Δ, folds better, p) | Dev Macro-F1 | Damaged-file mean (Δ) | Decision |
|---|---:|---:|---:|---|
| v1.2 (reference) | 0.9596 | 0.9507 | 0.9353 | — |
| D1_specialist: missing grades predicted by a v1.2 copy trained without them | 0.9592 (−0.0005, 3/15, p = 0.12) | 0.9517 | 0.9363 (+0.0010) | Reject: no gain |
| D1_blend: average of D1 and v1.2's marginalisation | 0.9592 (−0.0004, 2/15, p = 0.051) | 0.9512 | 0.9362 (+0.0009) | Reject: no gain |
| D2_border: local models for unsure stones between two neighbouring tiers | 0.9587 (−0.0010, 4/15, p = 0.053) | 0.9489 | 0.9344 (−0.0010) | Reject: worse |
| D3_features: \|depth − median\| and \|table − median\| in GB and ET | 0.9595 (−0.0001, 7/15, p = 0.64) | 0.9501 | 0.9350 (−0.0003) | Reject: no gain |
| D3_bagged: D3 + gradient boosting averaged over 5 seeds | 0.9594 (−0.0002, 8/15, p = 0.43) | 0.9513 | 0.9359 (+0.0005) | Reject: no gain |
| D4_combined: D3_bagged + D1_blend + D2_border | 0.9582 (−0.0015, 5/15, p = 0.022) | 0.9489 | 0.9352 (−0.0001) | Reject: worse |
| G1: stronger grade guesser (boosting, measurements + other grades) | 0.9592 (−0.0004, 7/15, p = 0.30) | 0.9523 | 0.9372 (+0.0019) | Reject: no gain |
| G2: stronger grade guesser (boosting, measurements only) | 0.9590 (−0.0006, 3/15, p = 0.048) | 0.9513 | 0.9363 (+0.0009) | Reject: worse |

**Conclusion.** No variant passes either rule, so there is no `model_v2.0` to adopt
and v1.2 stays final.
- The missing-grade ideas (D1, G1) help a little where they were aimed (damaged
  files +0.001 to +0.002, dev up to 0.9523), far below the +0.005 robustness rule.
  A stronger grade guesser is barely more accurate than v1.2's (colour 24.9 % vs
  22.6 %, cut and clarity unchanged; `grade_guess_diagnostic.csv`): the
  measurements carry little information about colour and clarity.
- Refitted on all 7,200 rows, G1 changes only 9 of the 1,400 test predictions, and
  none of the 82 test stones with a missing grade.
- Combining the ideas (D4) is significantly worse.
- The other v2.0 attempt (`model_v2.0` above) reached the same conclusion.

Together with the earlier trials, more than twenty ideas after v1.2 all land within
about ±0.002 of it, so v1.2 is taken as the limit of what these columns allow.
Testing further ideas until one passed by chance (about 1 in 20 under these rules)
would not be a real improvement, so the search was stopped here.

## Final release `v1.2-final` (`model_v1.2`, unchanged)

`v1.2-final` packages `model_v1.2` as the final model; no model, feature,
preprocessing or setting changes. It is a release, not a new version, so it
has no new configuration or evaluation record. It was first tagged `v2.0-final`
(2026-12-16); it was renamed on 2026-12-17 because a version number should name a
model, and both v2.0 attempts (the `model_v2.0` candidate and the pre-registered
v2.0 search above) failed, so the final model is v1.2.

**Why `model_v1.2` is final.** It is the consolidation of the v1.x line: the
v1.0 ensemble (ordinal logit, gradient boosting, extra-trees), v1.1's robust
reading of messy files, and v1.2's monotone ordinal boosting member. It has the
highest CV Macro-F1 of all versions (0.960969 on `train.csv`; 0.959648 on all
7,200 rows, ahead of v1.1 with paired p = 0.013) and is never worse on the
development set (0.950708) or under stress. Every candidate tried after it (a
fifth member, new features, training-data augmentation, stacking, learned
weights and class bias) failed the adoption rule fixed before running, and so did
both v2.0 attempts (the `model_v2.0` candidate and the eight-variant v2.0 search).

**Release contents.**

- `configs/config.py` names `FINAL_MODEL_VERSION = "1.2"` and uses it as the
  default; earlier versions can still be selected to reproduce the record.
- `final_predictions.csv` in the repository root is a copy of
  `submissions/model_v1.2/final_predictions.csv`.
- `reports/` holds the team details and the presentation deck.
- `requirements.txt` pins the exact package versions recorded in the manifests
  (Python 3.14.8), and `src/eda.py` with its outputs in `experiments/eda/`
  documents the exploratory data analysis behind the design.

**Release check (2026-12-16).** In a clean copy of this branch,
`python -m src.train` refitted `model_v1.2` on train + development and wrote
predictions byte-for-byte identical to the committed
`submissions/model_v1.2/final_predictions.csv` (Budget 515, Mid-range 506,
Premium 379). `python -m tests.test_pipeline` passed all checks, and
`python -m tests.torture_test` gave 25 of 26 file scenarios at full score; the
exception is a file without a clarity column (Macro-F1 0.880), as recorded on
2026-12-14. The check ran outside the repository, so no recorded result,
artifact or timestamp was changed.

## Reproducibility and traceability

For each version, `experiments/model_vX.Y/` contains the configuration used,
fold scores, development metrics, classification report, and confusion
matrix. `models/model_vX.Y/manifest.json` records provenance for the fitted
artifact, and `submissions/model_vX.Y/final_predictions.csv` is the output
from the fit on train plus development data. The backfill utility reuses
recorded CV scores only when the effective configuration and training-data
hash match; otherwise it reruns CV. It recomputes development results and
refits the submission artifact from the version-specific configuration.
