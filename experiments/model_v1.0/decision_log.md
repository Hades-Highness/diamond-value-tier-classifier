# Model v1.0 — decision record

## Scope

This version reproduces the selected solution from the supplied project:
geometric measurement repair and imputation, probabilistic handling of missing
grades, and a soft-voting ensemble of ordinal logistic regression, gradient
boosting, and extra trees.

## Validation

- Stratified 5-fold cross-validation repeated three times on `train.csv`.
- Every fitted preprocessing step is trained inside each training fold.
- `development.csv` is scored once after fitting on `train.csv`.
- The final test labels are unavailable and are not used for model selection.
- The configured seed is 42.

Run `python -m src.evaluate` to write the latest fold scores, development
classification report, confusion matrix, and metrics into this directory.
Those generated results are authoritative for this clean project.

## Prior evidence to reproduce

The source project reported a development Macro-F1 of 0.9504 and repeated-CV
Macro-F1 of 0.9596 for the selected ensemble. These are historical reference
values, not results from this clean project's runtime. Compare them with the
generated metrics after evaluation; do not assume they reproduce exactly across
Python and library versions.

## Clean-project reproduction

Evaluated in the new project's Python 3.13.1 environment with scikit-learn
1.10.0:

- Repeated-CV Macro-F1: 0.959558 (standard deviation 0.004262).
- Development Macro-F1: 0.950370; accuracy: 0.951667.
- The development classification report and confusion matrix are saved beside
  `development_metrics.json`.
- Refit on all 7,200 labelled rows, the model produced 1,400 predictions:
  Budget 515, Mid-range 510, Premium 375.

## Unsuccessful and surprising experiments retained from the source work

- The first measurement-repair rule missed clearly inconsistent rows because
  it required every independent estimate to agree. The replacement uses the
  pattern of violations across four physical relations.
- k-nearest neighbours scored about 0.905 CV on all features, but about 0.944
  after restricting the feature set to log-carat, colour, and clarity.
- More flexible ordinal splines/interactions, Frank–Hall decomposition, and
  stacking did not reliably improve the simpler selected model.
- Class-weight tuning produced different weights on different out-of-fold
  samples, so the apparent gain was not adopted.
