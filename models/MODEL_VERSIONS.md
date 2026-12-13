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

Every model version has its own JSON configuration and its own
`experiments/model_vX.Y/`, `models/model_vX.Y/`, and
`submissions/model_vX.Y/` directories. Add a new section here when introducing
a version. Do not overwrite an existing version's description to make a new
approach look like the old one.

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
