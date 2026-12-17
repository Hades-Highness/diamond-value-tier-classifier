"""Pre-registered search for a real model_v2.0 (three new ideas, fixed 2026-12-17).

The error analysis of v1.2 shows where the remaining errors are: (i) rows with a missing
grade (about 10 % error vs 4.3 % on complete rows) and (ii) stones near the $1,500 and
$5,000 price borders. The live challenge uses messier files, so (i) matters most there.
Each idea below targets one of these weak spots. The v1.2 code is not changed: every
variant wraps or rebuilds the v1.2 pipeline here, so v1.2 stays exactly reproducible.

Variants (fixed before running):
  D1_specialist  Reduced-feature models (Saar-Tsechansky & Provost, 2007). For a row whose
                 missing grades are the set S, predict with a copy of v1.2 trained WITHOUT
                 the grades in S, instead of averaging v1.2 over guessed grades
                 (marginalisation). The copies are trained on the same training rows only,
                 when a pattern S is first met.
  D1_blend       Average of the D1 specialist and v1.2's marginalised probabilities.
  D2_border      Border specialists. For each border (Budget/Mid-range and
                 Mid-range/Premium) a local binary model (one-hot logistic regression with
                 carat x grade interactions + depth-3 gradient boosting) is trained only on
                 the two neighbouring tiers inside the carat window where they overlap
                 (5th percentile of the upper tier to 95th percentile of the lower tier).
                 When v1.2 is unsure (top probability < 0.7) between those two tiers and the
                 stone is inside the window, the split between the two tiers is averaged
                 with the local model.
  D3_features    Cut-quality features: |depth - median depth| and |table - median table|
                 (medians from the training rows) added to the gradient boosting and
                 extra-trees members.
  D3_bagged      D3_features, with the gradient boosting member averaged over 5 random
                 seeds (its rows are subsampled, so seeds differ); weights keep the four
                 model families equal.
  D4_combined    D3_bagged + D1_blend + D2_border together.

Scores (same folds and seeds as the recorded v1.2 runs):
  * 5x3 CV on train.csv and on all 7,200 labelled rows, paired with the v1.2 scores
  * one fit on train.csv scored on development.csv
  * robustness: the same fit scored on damaged copies of development.csv (the
    src.stress_test scenarios, seeds 0 1 2) plus three files with a whole grade column
    removed, exactly as in src/augmentation_search.py

Adoption rules, fixed BEFORE running (the same as src/augmentation_search.py):
  ACCURACY    all-rows CV gain > 1 SE of v1.2 and paired p < 0.05 and development
              Macro-F1 not lower than v1.2.
  ROBUSTNESS  mean Macro-F1 over all damaged files at least +0.005 above v1.2, AND
              all-rows CV not significantly worse (not: gain < 0 with p < 0.05), AND
              development Macro-F1 at most 0.002 below v1.2.
If several variants pass, the one with the highest all-rows CV becomes model_v2.0. If none
passes, all are recorded as unsuccessful trials and v1.2 stays the final model.

    python -m src.v2_search            # full run
    python -m src.v2_search --smoke    # quick check that every variant runs
Writes experiments/v2_search/<run_id>/ (results.csv, folds.csv, robustness.csv,
robustness_summary.csv, manifest.json).
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("DIAMOND_MODEL_VERSION", "1.2")

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from configs.config import (CATEGORY_LEVELS, CV_FOLDS, CV_REPEATS, DEV_CSV, EXPERIMENTS_ROOT,
                            MODEL_CONFIG, MODEL_NAME, SEED, TRAIN_CSV)
from src.augmentation_search import damaged_sets, robustness
from src.candidate_search import reference_scores
from src.data import load_labeled_data
from src.evaluation import repeated_cv
from src.geometry import GeometryImputer
from src.models import CORE, CORE_GEOM, DiamondTierClassifier, build_model
from src.pipeline import make_model

assert MODEL_NAME == "model_v1.2", "variants are defined relative to v1.2"
CATS = list(CATEGORY_LEVELS)
MP = MODEL_CONFIG["ensemble"]["member_params"]
PIPE = MODEL_CONFIG["pipeline"]


# --------------------------------------------------------------------------- D3 pieces
class CutQuality(TransformerMixin, BaseEstimator):
    """Select ``cols`` and add |depth - median| and |table - median| (medians from fit)."""

    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, F, y=None):
        self.depth_med_ = float(np.nanmedian(F["depth"]))
        self.table_med_ = float(np.nanmedian(F["table"]))
        return self

    def transform(self, F):
        out = F[self.cols].copy()
        out["depth_dev"] = (F["depth"] - self.depth_med_).abs()
        out["table_dev"] = (F["table"] - self.table_med_).abs()
        return out


def _gb(seed=SEED):
    p = MP["grad_boost"]
    return make_pipeline(CutQuality(CORE), GradientBoostingClassifier(
        n_estimators=p["n"], learning_rate=p["lr"], max_depth=p["depth"], subsample=p["sub"],
        random_state=seed))


def _et():
    p = MP["extra_trees"]
    return make_pipeline(CutQuality(CORE_GEOM), ExtraTreesClassifier(
        n_estimators=p["n"], min_samples_leaf=p["leaf"], max_features=p["mf"], n_jobs=1,
        random_state=SEED))


def _ordinal():
    p = MP["ordinal_logit"]
    return build_model("ordinal_logit", knots=p["knots"], inter=p["inter"], alpha=p["alpha"])


def _mono():
    p = {k: v for k, v in MP["mono"].items() if k != "model"}
    return build_model("mono_boost", **p)


def d3_model(bagged: bool) -> DiamondTierClassifier:
    if bagged:
        gbs = [(f"gb{s}", _gb(SEED + s)) for s in range(5)]
        est = VotingClassifier([("ordinal_logit", _ordinal())] + gbs +
                               [("extra_trees", _et()), ("mono", _mono())], voting="soft",
                               weights=[1.0] + [0.2] * 5 + [1.0, 1.0])
    else:
        est = VotingClassifier([("ordinal_logit", _ordinal()), ("grad_boost", _gb()),
                                ("extra_trees", _et()), ("mono", _mono())], voting="soft")
    return DiamondTierClassifier(est, cat_strategy=PIPE["categorical_strategy"],
                                 repair=PIPE["repair_inconsistent_measurements"],
                                 numeric_strategy=PIPE["numeric_strategy"])


# --------------------------------------------------------------------------- D1
class ReducedFeatureClassifier(ClassifierMixin, BaseEstimator):
    """Rows with missing grades S are predicted by a copy of ``base`` trained without S.

    A grade is removed by setting it to its first level in every training row, so the
    one-hot columns are all zero and the trees cannot split on it. Copies are fitted on
    the stored training rows the first time a pattern is met (training data only).
    ``mode='specialist'`` uses the copy alone; ``'blend'`` averages it with ``base``.
    """

    def __init__(self, base=None, mode="specialist"):
        self.base = base
        self.mode = mode

    def fit(self, X, y):
        self.X_ = X.reset_index(drop=True).copy()
        self.y_ = np.asarray(y)
        self.full_ = clone(self.base).fit(self.X_, self.y_)
        self.classes_ = self.full_.classes_
        self.reduced_ = {}
        return self

    def _reduced(self, S):
        if S not in self.reduced_:
            Xr = self.X_.copy()
            for c in S:
                Xr[c] = CATEGORY_LEVELS[c][0]
            self.reduced_[S] = clone(self.base).fit(Xr, self.y_)
        return self.reduced_[S]

    def predict_proba(self, X):
        X = X.reset_index(drop=True)
        P = self.full_.predict_proba(X)
        miss = X[CATS].isna()
        for pattern, rows in X[miss.any(axis=1)].groupby([miss[c] for c in CATS]).groups.items():
            S = tuple(c for c, m in zip(CATS, pattern) if m)
            sub = X.loc[rows].copy()
            for c in S:
                sub[c] = CATEGORY_LEVELS[c][0]
            Q = self._reduced(S).predict_proba(sub)
            idx = np.asarray(rows)
            P[idx] = Q if self.mode == "specialist" else 0.5 * (P[idx] + Q)
        return P

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# --------------------------------------------------------------------------- D2
def _local_model():
    est = VotingClassifier([
        ("lr", build_model("logreg_onehot", knots=0, inter=True, C=1.0)),
        ("gb", build_model("grad_boost", n=400, lr=0.05, depth=3, sub=0.8))], voting="soft")
    return DiamondTierClassifier(est, cat_strategy=PIPE["categorical_strategy"],
                                 repair=PIPE["repair_inconsistent_measurements"],
                                 numeric_strategy=PIPE["numeric_strategy"])


class BorderClassifier(ClassifierMixin, BaseEstimator):
    """Refine unsure predictions between two neighbouring tiers with a local model."""

    def __init__(self, base=None, threshold=0.7):
        self.base = base
        self.threshold = threshold

    def _carat(self, X):
        return self.geo_.transform(X)["carat"].to_numpy(float)

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y = np.asarray(y)
        self.base_ = clone(self.base).fit(X, y)
        self.classes_ = self.base_.classes_
        self.geo_ = GeometryImputer(repair=PIPE["repair_inconsistent_measurements"],
                                    strategy=PIPE["numeric_strategy"]).fit(X)
        carat = self._carat(X)
        self.windows_, self.local_ = {}, {}
        for k in (0, 1):
            lo = float(np.quantile(carat[y == k + 1], 0.05))
            hi = float(np.quantile(carat[y == k], 0.95))
            keep = np.isin(y, (k, k + 1)) & (carat >= lo) & (carat <= hi)
            self.windows_[k] = (lo, hi)
            self.local_[k] = clone(_local_model()).fit(X[keep], (y[keep] == k + 1).astype(int))
        return self

    def predict_proba(self, X):
        X = X.reset_index(drop=True)
        P = self.base_.predict_proba(X).copy()
        carat = self._carat(X)
        top2 = np.sort(np.argsort(P, axis=1)[:, -2:], axis=1)
        unsure = P.max(axis=1) < self.threshold
        for k in (0, 1):
            lo, hi = self.windows_[k]
            rows = np.where(unsure & (top2[:, 0] == k) & (top2[:, 1] == k + 1)
                            & (carat >= lo) & (carat <= hi))[0]
            if len(rows) == 0:
                continue
            q = self.local_[k].predict_proba(X.iloc[rows])[:, 1]
            mass = P[rows, k] + P[rows, k + 1]
            upper = mass * (0.5 * P[rows, k + 1] / mass + 0.5 * q)
            P[rows, k + 1], P[rows, k] = upper, mass - upper
        return P

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# --------------------------------------------------------------------------- variants
VARIANTS = {
    "D1_specialist": "rows with missing grades predicted by a v1.2 copy trained without them",
    "D1_blend": "average of the D1 specialist and v1.2's marginalised probabilities",
    "D2_border": "local border models refine unsure predictions (top p < 0.7) near the borders",
    "D3_features": "|depth - median| and |table - median| added to gradient boosting and "
                   "extra-trees",
    "D3_bagged": "D3_features + gradient boosting averaged over 5 seeds",
    "D4_combined": "D3_bagged + D1_blend + D2_border",
}


def make_variant(vid):
    if vid == "D1_specialist":
        return ReducedFeatureClassifier(make_model(), "specialist")
    if vid == "D1_blend":
        return ReducedFeatureClassifier(make_model(), "blend")
    if vid == "D2_border":
        return BorderClassifier(make_model())
    if vid == "D3_features":
        return d3_model(bagged=False)
    if vid == "D3_bagged":
        return d3_model(bagged=True)
    if vid == "D4_combined":
        return BorderClassifier(ReducedFeatureClassifier(d3_model(bagged=True), "blend"))
    raise ValueError(vid)


def smoke():
    """Fit every variant on 1,500 training rows and score development + damaged files."""
    tr, ytr = load_labeled_data(TRAIN_CSV)
    dv, ydv = load_labeled_data(DEV_CSV)
    tr, ytr = tr.iloc[:1500], ytr[:1500]
    raw_dev = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
    sets = damaged_sets(raw_dev)[::6]
    for vid in VARIANTS:
        t = time.time()
        m = make_variant(vid).fit(tr, ytr)
        P = m.predict_proba(dv)
        assert np.allclose(P.sum(1), 1) and np.all(P >= 0), vid
        r = pd.DataFrame(robustness(m, sets, ydv, vid)).macro_f1.mean()
        print(f"{vid:14s} dev {f1_score(ydv, P.argmax(1), average='macro'):.4f} "
              f"damaged {r:.4f} ({time.time() - t:.0f}s)", flush=True)


def main():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    tr, ytr = load_labeled_data(TRAIN_CSV)
    dv, ydv = load_labeled_data(DEV_CSV)
    X_all, y_all = pd.concat([tr, dv], ignore_index=True), np.r_[ytr, ydv]
    ref_train, ref_all, ref_dev, comp_name = reference_scores()
    se_all = ref_all.std(ddof=1) / np.sqrt(len(ref_all))
    cv = dict(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, seed=SEED, n_jobs=15)

    raw_dev = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
    sets = damaged_sets(raw_dev)

    ref_model = make_model().fit(tr, ytr)
    ref_dev_check = f1_score(ydv, ref_model.predict(dv), average="macro")
    assert abs(ref_dev_check - ref_dev) < 1e-12, (ref_dev_check, ref_dev)
    rob = robustness(ref_model, sets, ydv, "v1.2")
    ref_rob = pd.DataFrame(rob).macro_f1.mean()
    print(f"v1.2 reference: cv_all {ref_all.mean():.4f} (1 SE {se_all:.4f}) | dev {ref_dev:.4f}"
          f" | damaged mean {ref_rob:.4f}", flush=True)

    rows, folds = [], []
    for vid, desc in VARIANTS.items():
        t0 = time.time()
        clf = make_variant(vid)
        s_tr, _ = repeated_cv(clf, tr, ytr, **cv)
        s_all, _ = repeated_cv(clf, X_all, y_all, **cv)
        m = clone(clf).fit(tr, ytr)
        p = m.predict(dv)
        dev_f1 = f1_score(ydv, p, average="macro")
        r_rows = robustness(m, sets, ydv, vid)
        rob += r_rows
        rob_mean = pd.DataFrame(r_rows).macro_f1.mean()
        gain = s_all.mean() - ref_all.mean()
        p_all = ttest_rel(s_all, ref_all).pvalue
        acc_rule = bool(gain > se_all and p_all < 0.05 and dev_f1 >= ref_dev)
        rob_rule = bool(rob_mean - ref_rob >= 0.005 and not (gain < 0 and p_all < 0.05)
                        and dev_f1 >= ref_dev - 0.002)
        rows.append({"variant": vid, "description": desc,
                     "cv_train": s_tr.mean(), "gain_train": s_tr.mean() - ref_train.mean(),
                     "p_train": ttest_rel(s_tr, ref_train).pvalue,
                     "cv_all": s_all.mean(), "gain_all": gain, "p_all": p_all,
                     "folds_better_all": int((s_all > ref_all).sum()),
                     "dev_macro_f1": dev_f1, "dev_accuracy": accuracy_score(ydv, p),
                     "damaged_mean_f1": rob_mean, "damaged_gain": rob_mean - ref_rob,
                     "accuracy_rule": acc_rule, "robustness_rule": rob_rule,
                     "minutes": (time.time() - t0) / 60})
        folds += [{"variant": vid, "setting": st, "fold": i + 1, "score": v}
                  for st, arr in (("train_cv", s_tr), ("all_labelled_cv", s_all))
                  for i, v in enumerate(arr)]
        r = rows[-1]
        print(f"{vid:14s} train {r['cv_train']:.4f} ({r['gain_train']:+.4f}, p={r['p_train']:.3f})"
              f" | all {r['cv_all']:.4f} ({gain:+.4f}, p={p_all:.3f}, {r['folds_better_all']}/15)"
              f" | dev {dev_f1:.4f} | damaged {rob_mean:.4f} ({rob_mean - ref_rob:+.4f}) -> "
              f"{'PASS' if acc_rule or rob_rule else 'keep v1.2'} [{r['minutes']:.1f} min]",
              flush=True)

    res = pd.DataFrame(rows)
    passing = res[res.accuracy_rule | res.robustness_rule]
    winner = None if passing.empty else str(passing.sort_values("cv_all").variant.iloc[-1])
    print(f"winner: {winner or 'none (v1.2 stays final)'}", flush=True)

    out = EXPERIMENTS_ROOT / "v2_search" / run_id
    out.mkdir(parents=True)
    res.to_csv(out / "results.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    robdf = pd.DataFrame(rob)
    robdf.to_csv(out / "robustness.csv", index=False)
    robdf.groupby(["scenario", "rate", "variant"], sort=False).macro_f1.mean().unstack() \
        .to_csv(out / "robustness_summary.csv")
    from src.provenance import build_metadata
    manifest = {"run_id": run_id, "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "reference": {"version": MODEL_NAME, "cv_train": float(ref_train.mean()),
                              "cv_all": float(ref_all.mean()), "one_se_all": float(se_all),
                              "dev_macro_f1": float(ref_dev), "damaged_mean_f1": float(ref_rob),
                              "all_rows_comparison": comp_name},
                "rules": {"accuracy": "all-rows gain > 1 SE of v1.2 and paired p < 0.05 and "
                                      "development Macro-F1 not lower than v1.2",
                          "robustness": "damaged mean Macro-F1 >= v1.2 + 0.005 and all-rows "
                                        "CV not significantly worse and development "
                                        "Macro-F1 >= v1.2 - 0.002",
                          "tie_break": "highest all-rows CV among passing variants"},
                "variants": VARIANTS, "winner": winner,
                **build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV})}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(EXPERIMENTS_ROOT.parent)}")


if __name__ == "__main__":
    smoke() if "--smoke" in sys.argv else main()
