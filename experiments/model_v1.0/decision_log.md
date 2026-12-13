# Model progression and decision record

## Validation protocol

- Stratified 5-fold cross-validation repeated three times on `train.csv`.
- All fitted preprocessing is refit inside each fold.
- Each candidate is fitted on `train.csv` and evaluated once on `development.csv`.
- The seed is 42. The hidden final-test labels are never used.
- All comparisons use the same data, splits, software environment, and Macro-F1
  metric. Exact timestamps, fold scores, configurations, and provenance are in
  each version's `development_metrics.json` and related files.

## Staged experiments

| Version | Model change | CV Macro-F1 (SD) | Development Macro-F1 | Accuracy | Decision |
|---|---|---:|---:|---:|---|
| v0.1 | Majority-class baseline | 0.180246 (0.000136) | 0.180246 | 0.370556 | Reject; accuracy hides failure on two classes. |
| v0.2 | Carat threshold rule | 0.855905 (0.010256) | 0.843377 | 0.842778 | Keep as an interpretable baseline. |
| v0.3 | K-nearest neighbours on core and geometry features | 0.936364 (0.006566) | 0.918449 | 0.920000 | Reject; weaker than later candidates. |
| v0.4 | Geometry-aware ordinal logistic model | 0.955329 (0.005443) | 0.946185 | 0.947778 | Keep as a strong single-model candidate. |
| v0.5 | Add gradient boosting to the ordinal model | 0.958590 (0.005372) | 0.950593 | 0.951667 | Keep; ensemble improves CV over v0.4. |
| v0.6 | Add `lvol` to the Extra Trees branch of the final ensemble | 0.959298 (0.004393) | 0.951486 | 0.952778 | Do not adopt; small dev gain, no reliable CV gain. |
| v1.0 | Ordinal + gradient boosting + Extra Trees, without `lvol` | 0.959558 (0.004262) | 0.950370 | 0.951667 | Select; best mean CV Macro-F1 with the simpler feature set. |

The v0.6 vs v1.0 paired comparison on the same 15 CV folds gives a mean
Macro-F1 difference of -0.000260 (v0.6 minus v1.0; paired t-test p=0.534).
The development score favors v0.6 by 0.001116, but that small difference is
not enough evidence to add a redundant feature. `lvol` is already computed in
the feature frame; v0.6 explicitly tests passing it to Extra Trees.

## Lessons

- The majority baseline gets 37% accuracy by predicting only Budget, while its
  Macro-F1 is 0.18. This confirms why the official Macro-F1 matters.
- Carat alone is highly informative, but does not match the final ensemble.
- KNN is a credible traditional-model trial, but trails the ordinal model and
  ensemble on both CV and development data.
- The ordinal model provides a strong interpretable foundation. Adding
  gradient boosting improves the repeated-CV mean.
- Adding `lvol` produces a slightly better single development result but a
  slightly worse CV mean. The evidence is inconclusive, so v1.0 keeps the
  simpler feature set.

## Reproduction

Select a configuration without editing code, for example:

```powershell
$env:DIAMOND_MODEL_VERSION = "0.3"
python -m src.evaluate
$env:DIAMOND_MODEL_VERSION = "1.0"
python -m src.evaluate
```

The final v1.0 evaluation was rerun after the candidate trials. Its CV
Macro-F1 was 0.959558 (SD 0.004262); development Macro-F1 was 0.950370 and
accuracy was 0.951667. The existing final model artifact predicts all 1,400
test rows as Budget 515, Mid-range 510, and Premium 375.
