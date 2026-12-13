# Model version registry

This file is the human-readable record of what each model version does and how
it differs from the previous one. The matching
`configs/model_vX.Y.json` is the machine-readable source of model parameters.
Keep this registry, configuration, evaluation outputs, model artifact, and
submission in sync.

## Versioning policy

- **Patch** (`1.0.1`): a reproducibility, packaging, or implementation fix
  that is not intended to change the model method or its behavior.
- **Minor** (`1.1`): a deliberate change to preprocessing, features, estimator,
  or training parameters while preserving the same task and prediction schema.
- **Major** (`2.0`): a substantial incompatible change, such as changing the
  target definition, class schema, or overall modeling contract.
- **Pre-1.0** (`0.x`): experimental baselines and intermediate candidates
  evaluated before selecting the current `1.0` model.

Every evaluated version has its own JSON configuration and
`experiments/model_vX.Y/` outputs. Only a selected model that is fitted for
prediction needs a saved model and submission artifact; exploratory versions
do not need duplicate deployment artifacts. Add a new section here when
introducing a version. Do not overwrite an existing version's description to
make a new approach look like the old one.

## Evaluated progression

All candidates below use the same stratified 5-fold CV repeated three times on
`train.csv`, followed by one evaluation on `development.csv`. Exact run
timestamps and provenance are in each experiment's `development_metrics.json`.

| Version | Candidate | CV Macro-F1 (SD) | Development Macro-F1 | Development accuracy |
|---|---|---:|---:|---:|
| `model_v0.1` | Majority-class baseline | 0.180246 (0.000136) | 0.180246 | 0.370556 |
| `model_v0.2` | Carat threshold rule | 0.855905 (0.010256) | 0.843377 | 0.842778 |
| `model_v0.3` | K-nearest neighbours | 0.936364 (0.006566) | 0.918449 | 0.920000 |
| `model_v0.4` | Geometry-aware ordinal logistic | 0.955329 (0.005443) | 0.946185 | 0.947778 |
| `model_v0.5` | Ordinal + gradient-boosting soft vote | 0.958590 (0.005372) | 0.950593 | 0.951667 |
| `model_v0.6` | v1.0 ensemble with `lvol` added to Extra Trees | 0.959298 (0.004393) | 0.951486 | 0.952778 |
| `model_v1.0` | Selected three-model soft-voting ensemble | 0.959558 (0.004262) | 0.950370 | 0.951667 |

### `model_v0.1` — majority baseline

- **Purpose:** Establish a minimal reference and show the weakness of accuracy
  alone.
- **Method:** Always predict the majority training class; median numeric
  imputation; no geometry repair.
- **Result:** 0.180246 development Macro-F1 despite 0.370556 accuracy.
- **Decision:** Reject as a predictive model; retain as the baseline.

### `model_v0.2` — carat thresholds

- **Parent:** `model_v0.1`
- **Change:** Learn two carat cutoffs on each training fold and predict the
  three tiers from carat alone.
- **Result:** 0.843377 development Macro-F1 and 0.842778 accuracy.
- **Decision:** Keep as an interpretable baseline; size carries strong signal,
  but richer models perform better.

### `model_v0.3` — K-nearest neighbours trial

- **Parent:** `model_v0.2`
- **Change:** Use scaled log-carat, ordinal grades, depth, table, and dimensions
  with distance-weighted KNN (`k=15`).
- **Result:** 0.918449 development Macro-F1, below the later ordinal and
  ensemble candidates.
- **Decision:** Reject in favor of the stronger ordinal model. This is the
  unsuccessful model-selection trial.

### `model_v0.4` — geometry-aware ordinal model

- **Parent:** `model_v0.3`
- **Change:** Add geometric consistency repair and imputation, probabilistic
  missing-grade handling, and a cumulative-logit ordinal classifier.
- **Result:** 0.955329 CV Macro-F1; 0.946185 development Macro-F1.
- **Decision:** Keep as a strong interpretable single-model candidate.

### `model_v0.5` — ordinal and gradient-boosting ensemble

- **Parent:** `model_v0.4`
- **Change:** Add gradient boosting to the ordinal model using an unweighted
  soft vote.
- **Result:** 0.958590 CV Macro-F1; 0.950593 development Macro-F1.
- **Decision:** Keep; the ensemble improves CV over v0.4.

### `model_v0.6` — volume-feature trial

- **Parent:** `model_v0.5`
- **Change:** Match the v1.0 ensemble and add `lvol = log(x*y*z)` to Extra
  Trees.
- **Result:** 0.959298 CV Macro-F1 and 0.951486 development Macro-F1. Against
  v1.0, its paired CV mean difference is -0.000260 (p=0.534); its development
  score is higher by 0.001116.
- **Decision:** Do not adopt; evidence for a generalization gain is
  inconclusive, so retain the simpler v1.0 feature set.

## `model_v1.0` — robust geometry-aware soft-voting ensemble

### Goal and data contract

Predict one ordered value tier from the nine provided diamond measurements and
grades:

`carat`, `cut`, `color`, `clarity`, `depth`, `table`, `x`, `y`, `z`.

The target order is `Budget` < `Mid-range` < `Premium`. `record_id` is retained
for matching predictions to input rows; it is not a model feature.

### Input cleaning

- Read CSV columns as text, normalize header spelling/aliases, and supply absent
  feature columns as missing.
- Parse numeric strings, decimal commas, units, and common missing tokens.
- Convert fractional `depth` and `table` values to percentages.
- Convert physically implausible numeric values to missing so the downstream
  geometry step can reconstruct them.
- Normalize common grade spellings, abbreviations, and typos into the fixed
  category vocabularies in `configs/config.py`.

### Geometry repair and numeric imputation

The fitted geometry step checks four relations:

1. `x / y` is close to the training-set ratio for round stones.
2. `z = depth * (x + y) / 200`.
3. `log(carat) = a + b * log(x * y * z)`, with `a` and `b` fitted on training
   rows.
4. The volume relation with `z` replaced by the depth-derived estimate.

Residual scales are learned on the training partition. A parity-check rule uses
the pattern of violated relations to identify a suspect measurement; it marks
that value missing and imputes it from the remaining geometry. The imputer uses
geometry-derived estimates first and training medians only as a last resort.
All fitted geometry parameters are learned inside each CV training fold.

### Missing-grade treatment

Three seeded Random Forest classifiers estimate each of `cut`, `color`, and
`clarity` from:

- `log(carat)`
- `depth`
- `table`
- `log(x / y)`

Each grade model has 150 trees and `min_samples_leaf=10`. At prediction time,
an unknown grade is marginalized over its possible levels: class probabilities
are averaged using the estimated grade probabilities, rather than filling the
missing grade with a single guess.

### Derived feature frame

`src/features.py` constructs the following 17 columns after imputation:

| Feature | Definition |
|---|---|
| `lcarat` | `log(carat)` |
| `carat` | cleaned/imputed carat |
| `cut_o` | cut grade encoded in configured ordinal order |
| `cut` | categorical cut grade |
| `color_o` | color grade encoded in configured ordinal order |
| `color` | categorical color grade |
| `clarity_o` | clarity grade encoded in configured ordinal order |
| `clarity` | categorical clarity grade |
| `depth` | depth percentage |
| `table` | table percentage |
| `x`, `y`, `z` | cleaned/repaired/imputed dimensions |
| `lvol` | `log(x * y * z)` |
| `lxy` | `log(x / y)` |
| `lcarat_x_color` | `lcarat * color_o` |
| `lcarat_x_clarity` | `lcarat * clarity_o` |

This is the complete engineered frame, not a claim that every estimator uses
all 17 columns. The final ensemble's members use the following feature views:

| Ensemble member | Features actually passed to estimator |
|---|---|
| Ordinal logistic regression | `lcarat`, one-hot `cut`/`color`/`clarity` (drop-first), `depth`, `table`; scaled before fitting |
| Gradient boosting | `lcarat`, `cut_o`, `color_o`, `clarity_o`, `depth`, `table` |
| Extra Trees | the Gradient Boosting feature set plus `x`, `y`, `z` |

Consequently, `carat`, `lvol`, `lxy`, and the two interaction columns are
available in the engineered frame but are **not** passed to the selected
version's three estimator branches.

### Estimators and parameters

The class probabilities from the three members are combined by an unweighted
soft vote:

| Member | Configuration |
|---|---|
| Custom cumulative-logit ordinal model | `knots=0`, `inter=False`, `alpha=0.0001`; 20 design-matrix weights and 2 ordered cut points |
| scikit-learn Gradient Boosting | `n_estimators=800`, `learning_rate=0.025`, `max_depth=2`, `subsample=0.8` |
| scikit-learn Extra Trees | `n_estimators=500`, `min_samples_leaf=4`, `max_features=1.0` |

The configured seed is `42`. See `configs/model_v1.0.json` for the
machine-readable settings.

### Validation and recorded result

- Stratified 5-fold cross-validation repeated 3 times on the 5,400 training
  rows; the fitted preprocessing is refit within each fold.
- One held-out evaluation on the 1,800 development rows after fitting on
  `train.csv` only.
- The final test labels are not used in model selection.

Recorded in `experiments/model_v1.0/development_metrics.json`:

| Metric | Result |
|---|---:|
| CV Macro-F1, mean | 0.959558 |
| CV Macro-F1, fold standard deviation | 0.004262 |
| Development Macro-F1 | 0.950370 |
| Development accuracy | 0.951667 |
| Development Macro-F1, bootstrap 95% CI | 0.940552–0.960572 |

The submission model is then refit on all 7,200 labeled training and
development rows. Its predictions are recorded under
`submissions/model_v1.0/`; the held-out development score above is from the
separate train-only evaluation, not that refitted submission artifact.

### Known limitations

- Most classification errors occur between adjacent tiers; the classes are
  price bands inferred from measurements, not exact price predictions.
- Missing-grade cases are more difficult than complete cases.
- Validation estimates are based on the provided sample and do not guarantee
  the same performance on a new market or on the instructor's live challenge.

## Future version entry template

Copy this section for each new model version and replace every placeholder.

### `model_vX.Y` — `<short name>`

- **Parent version:** `model_v<previous>`
- **Change type:** patch / minor / major
- **Reason for change:** `<problem or hypothesis>`
- **Changed preprocessing/features:** `<exact additions, removals, or changes>`
- **Changed estimators/parameters:** `<exact changes>`
- **Unchanged components:** `<important parts retained>`
- **Validation protocol:** `<same protocol or a justified change>`
- **CV Macro-F1:** `<mean ± fold standard deviation>`
- **Development Macro-F1 and accuracy:** `<values>`
- **Decision:** adopt / reject / investigate
- **Evidence and caveats:** `<paths under experiments/model_vX.Y and explanation>`
