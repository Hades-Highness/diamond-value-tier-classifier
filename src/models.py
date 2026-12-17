"""End-to-end classifier wrapper and the model zoo used in the experiments.

``DiamondTierClassifier`` bundles every fitted step so that ONE object is
trained, cross-validated, saved with joblib and used for prediction:

    standardised frame
      -> GeometryImputer      (consistency repair + physics-based imputation)
      -> missing categories   ('mode' | 'model' | 'marginalize')
      -> make_features        (log-carat, ordinal grades, interactions, ...)
      -> any scikit-learn classifier (or our OrdinalLogisticRegression)

With ``cat_strategy='marginalize'`` a missing cut/colour/clarity is not
guessed: the class probabilities are averaged over every possible value,
weighted by P(value | measured numerics):

    P(tier | x_obs) = sum_v P(tier | x_obs, cat=v) * P(cat=v | x_obs)
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.svm import SVC

from configs.config import CATEGORY_LEVELS, SEED
from .features import CategoricalImputer, make_features
from .geometry import GeometryImputer
from .ordinal import OrdinalLogisticRegression

# Feature views --------------------------------------------------------------
ORD = ["cut_o", "color_o", "clarity_o"]
CORE = ["lcarat"] + ORD + ["depth", "table"]                 # 6 core features
CORE_GEOM = CORE + ["x", "y", "z"]                           # + raw dimensions
CATS = list(CATEGORY_LEVELS)


def _onehot():
    """One-hot encoder with the fixed grade levels (first level = reference)."""
    return OneHotEncoder(categories=[CATEGORY_LEVELS[c] for c in CATS], drop="first",
                         handle_unknown="ignore", sparse_output=False)


class ColumnSelector(TransformerMixin, BaseEstimator):
    """Select a fixed list of DataFrame columns (first step of a pipeline)."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.columns]


def _select(cols):
    return ColumnSelector(cols)


# ---------------------------------------------------------------------------
# Baseline: two carat thresholds (a "rule of thumb" a jeweller might use)
# ---------------------------------------------------------------------------
class CaratThresholdRule(ClassifierMixin, BaseEstimator):
    """Predict the tier from carat alone with two cut-offs chosen to maximise
    training Macro-F1 (grid over observed carat values)."""

    def fit(self, X, y):
        c = np.asarray(X["carat"], dtype=float)
        y = np.asarray(y)
        grid = np.unique(np.round(c, 2))
        # below[k, i] = number of class-k stones with carat < grid[i]
        below = np.stack([np.searchsorted(np.sort(c[y == k]), grid) for k in range(3)])
        n = below[:, -1:] * 0 + np.array([[np.sum(y == k)] for k in range(3)])
        i1, i2 = np.triu_indices(len(grid), k=1)          # all pairs t1 < t2

        def f1(tp, fp, fn):
            return 2 * tp / np.maximum(2 * tp + fp + fn, 1)

        b1, b2 = below[:, i1], below[:, i2]
        seg = [b1, b2 - b1, n - b2]                       # counts per predicted tier
        macro = sum(f1(seg[k][k], seg[k].sum(0) - seg[k][k], n[k] - seg[k][k])
                    for k in range(3)) / 3
        best = int(np.argmax(macro))
        self.t1_, self.t2_ = float(grid[i1[best]]), float(grid[i2[best]])
        self.classes_ = np.array([0, 1, 2])
        return self

    def predict_proba(self, X):
        p = np.digitize(np.asarray(X["carat"]), [self.t1_, self.t2_])
        return np.eye(3)[p]

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# ---------------------------------------------------------------------------
# Model zoo (all operate on the make_features() frame)
# ---------------------------------------------------------------------------
def ordinal_design(spline_knots: int = 6, interactions: bool = True):
    """Design matrix for the linear/ordinal models: spline(log-carat) +
    one-hot grades (+ log-carat x grade interactions) + depth/table.
    ``spline_knots=0`` keeps log-carat linear (fully interpretable model)."""
    num = ["depth", "table"] + (["lcarat_x_color", "lcarat_x_clarity"] if interactions else [])
    if spline_knots:
        size = ("spline", SplineTransformer(n_knots=spline_knots, degree=3, knots="quantile",
                                            extrapolation="linear"), ["lcarat"])
    else:
        size = ("size", "passthrough", ["lcarat"])
    return ColumnTransformer([size, ("onehot", _onehot(), CATS), ("num", "passthrough", num)])


class OrdinalDecomposition(ClassifierMixin, BaseEstimator):
    """Frank & Hall (2001) ordinal decomposition: K-1 binary models estimate
    P(y > k); class probabilities are their successive differences."""

    def __init__(self, base=None):
        self.base = base

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = [clone(self.base).fit(X, (y > k).astype(int))
                        for k in self.classes_[:-1]]
        return self

    def predict_proba(self, X):
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        gt = np.minimum.accumulate(gt, axis=1)          # enforce P(y>0) >= P(y>1)
        P = np.column_stack([1 - gt[:, 0], gt[:, :-1] - gt[:, 1:], gt[:, -1]])
        P = np.clip(P, 0, None)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class SeedBaggingClassifier(ClassifierMixin, BaseEstimator):
    """Average one estimator fitted with each configured random seed."""

    def __init__(self, estimator=None, seeds=(42, 43, 44, 45, 46)):
        self.estimator = estimator
        self.seeds = seeds

    def fit(self, X, y):
        if len(self.seeds) == 0:
            raise ValueError("At least one seed is required.")
        self.estimators_ = []
        for seed in self.seeds:
            params = self.estimator.get_params(deep=True)
            seeded_params = {
                name: seed
                for name in params
                if name == "random_state" or name.endswith("__random_state")
            }
            model = clone(self.estimator).set_params(**seeded_params).fit(X, y)
            self.estimators_.append(model)
        self.classes_ = self.estimators_[0].classes_
        return self

    def predict_proba(self, X):
        return np.mean([model.predict_proba(X) for model in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_model(name: str, n_jobs: int = 1, **params):
    """Return an unfitted estimator for the engineered feature frame."""
    if name == "majority":
        return make_pipeline(_select(CORE), DummyClassifier(strategy="most_frequent"))
    if name == "carat_rule":
        return CaratThresholdRule()
    if name == "logreg_raw":               # LR on untransformed features
        return make_pipeline(_select(["carat"] + ORD + ["depth", "table", "x", "y", "z"]),
                             StandardScaler(),
                             LogisticRegression(C=params.get("C", 10.0), max_iter=5000))
    if name == "logreg_ordinal_codes":     # multinomial LR on ordinal codes
        return make_pipeline(_select(CORE), StandardScaler(),
                             LogisticRegression(C=params.get("C", 10.0), max_iter=5000))
    if name == "logreg_onehot":            # multinomial LR, hedonic design
        return make_pipeline(ordinal_design(params.get("knots", 6), params.get("inter", True)),
                             StandardScaler(),
                             LogisticRegression(C=params.get("C", 10.0), max_iter=10000))
    if name == "ordinal_logit":            # our cumulative-logit model
        return make_pipeline(ordinal_design(params.get("knots", 6), params.get("inter", True)),
                             StandardScaler(),
                             OrdinalLogisticRegression(alpha=params.get("alpha", 1e-4)))
    if name == "knn":
        return make_pipeline(_select(params.get("cols", CORE)), StandardScaler(),
                             KNeighborsClassifier(params.get("k", 15), weights="distance"))
    if name == "svc_rbf":
        # Platt-scaled probabilities (5-fold internal calibration)
        svc = SVC(C=params.get("C", 10.0), gamma=params.get("gamma", "scale"))
        return make_pipeline(_select(CORE), StandardScaler(),
                             CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False))
    if name == "random_forest":
        return make_pipeline(_select(params.get("cols", CORE_GEOM)), RandomForestClassifier(
            n_estimators=params.get("n", 500), min_samples_leaf=params.get("leaf", 1),
            max_features=params.get("mf", "sqrt"), n_jobs=n_jobs,
            random_state=params.get("random_state", SEED)))
    if name == "extra_trees":
        return make_pipeline(_select(params.get("cols", CORE_GEOM)), ExtraTreesClassifier(
            n_estimators=params.get("n", 500), min_samples_leaf=params.get("leaf", 2),
            max_features=params.get("mf", "sqrt"), n_jobs=n_jobs,
            random_state=params.get("random_state", SEED)))
    if name == "grad_boost":
        return make_pipeline(_select(params.get("cols", CORE)), GradientBoostingClassifier(
            n_estimators=params.get("n", 300), learning_rate=params.get("lr", 0.05),
            max_depth=params.get("depth", 3), subsample=params.get("sub", 0.8),
            random_state=params.get("random_state", SEED)))
    if name == "hist_grad_boost":
        return make_pipeline(_select(params.get("cols", CORE)), HistGradientBoostingClassifier(
            learning_rate=params.get("lr", 0.05), max_iter=params.get("n", 300),
            max_leaf_nodes=params.get("leaves", 15), l2_regularization=1.0,
            monotonic_cst=params.get("mono"), random_state=params.get("random_state", SEED)))
    if name == "mono_boost":
        # Monotone ordinal boosting: Frank-Hall binary models P(tier > k), each a
        # histogram gradient boosting constrained so that a larger carat or a better
        # colour / clarity (and cut, if mono_cut) can never LOWER the predicted tier.
        # Features: CORE = lcarat, cut_o, color_o, clarity_o, depth, table (grade
        # codes increase with quality); depth and table are unconstrained.
        mono = [1, 1 if params.get("mono_cut", True) else 0, 1, 1, 0, 0]
        base = build_model("hist_grad_boost", n_jobs=n_jobs, cols=CORE, mono=mono,
                           **{k: v for k, v in params.items() if k in ("lr", "n", "leaves")})
        return OrdinalDecomposition(base)
    if name == "ordinal_decomp":           # Frank & Hall wrapper around a base model
        base = params.get("base", "grad_boost")
        return OrdinalDecomposition(build_model(base, n_jobs=n_jobs,
                                                **params.get("base_params", {})))
    if name == "seed_bagged":
        base = params.get("base", "extra_trees")
        base_params = params.get("base_params", {})
        return SeedBaggingClassifier(
            build_model(base, n_jobs=n_jobs, **base_params),
            seeds=tuple(params.get("seeds", (42, 43, 44, 45, 46))),
        )
    if name in ("soft_vote", "stacking"):  # heterogeneous ensembles
        members = params.get("members", ["ordinal_logit", "svc_rbf", "grad_boost"])
        member_params = params.get("member_params", {})
        # a member's params may name the model to build ("model"), so one zoo model can
        # appear under a descriptive member name (e.g. "mono" -> "mono_boost")
        est = [(m, build_model(member_params.get(m, {}).get("model", m), n_jobs=n_jobs,
                               **{k: v for k, v in member_params.get(m, {}).items()
                                  if k != "model"}))
               for m in members]
        if name == "soft_vote":
            return VotingClassifier(est, voting="soft", weights=params.get("weights"))
        return StackingClassifier(est, final_estimator=LogisticRegression(C=1.0, max_iter=5000),
                                  stack_method="predict_proba", cv=5)
    raise ValueError(f"unknown model {name!r}")


# ---------------------------------------------------------------------------
# End-to-end wrapper
# ---------------------------------------------------------------------------
class DiamondTierClassifier(ClassifierMixin, BaseEstimator):
    """Full pipeline from a standardised frame to tier probabilities.

    Parameters
    ----------
    estimator : sklearn classifier operating on ``make_features`` output.
    cat_strategy : 'mode' | 'model' | 'marginalize' | 'none'
        How missing cut / colour / clarity values are handled ('none' keeps
        NaN for estimators with native missing-value support).
    repair : bool
        Run the geometric consistency repair before imputation.
    numeric_strategy : 'geometric' | 'median' | 'none'
        Physics-based imputation (ours), naive training-median imputation, or
        no imputation at all (native NaN handling, e.g. histogram boosting).
    """

    def __init__(
        self,
        estimator=None,
        cat_strategy: str = "marginalize",
        repair: bool = True,
        numeric_strategy: str = "geometric",
        missing_grade_estimator=None,
        boundary_estimator=None,
        missing_grade_specialists: bool = False,
        boundary_specialists: bool = False,
        confidence_threshold: float = 0.7,
    ):
        self.estimator = estimator
        self.cat_strategy = cat_strategy
        self.repair = repair
        self.numeric_strategy = numeric_strategy
        self.missing_grade_estimator = missing_grade_estimator
        self.boundary_estimator = boundary_estimator
        self.missing_grade_specialists = missing_grade_specialists
        self.boundary_specialists = boundary_specialists
        self.confidence_threshold = confidence_threshold

    def fit(self, X: pd.DataFrame, y):
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        y = np.asarray(y)
        self.geo_ = GeometryImputer(repair=self.repair, strategy=self.numeric_strategy).fit(X)
        Xg = self.geo_.transform(X)
        fill = {"mode": "mode", "none": "none"}.get(self.cat_strategy, "model")
        self.cat_ = CategoricalImputer(strategy=fill, random_state=SEED).fit(Xg)
        F = self._make_features(Xg)
        self.est_ = clone(self.estimator).fit(F, y)
        self.classes_ = np.asarray(self.est_.classes_)

        self.missing_grade_estimators_ = {}
        if self.missing_grade_specialists:
            specialist = (
                self.missing_grade_estimator
                if self.missing_grade_estimator is not None
                else self.estimator
            )
            for column in CATS:
                specialist_features = self._make_features(Xg, ignored_category=column)
                self.missing_grade_estimators_[column] = clone(specialist).fit(
                    specialist_features, y
                )

        self.boundary_estimators_ = {}
        if self.boundary_specialists:
            specialist = (
                self.boundary_estimator
                if self.boundary_estimator is not None
                else self.estimator
            )
            for pair in ((0, 1), (1, 2)):
                rows = np.isin(y, pair)
                self.boundary_estimators_[pair] = clone(specialist).fit(
                    F.loc[rows], y[rows]
                )
        return self

    def _make_features(self, X: pd.DataFrame, ignored_category: str | None = None):
        features = make_features(self.cat_.transform(X))
        if ignored_category is not None:
            features[ignored_category] = CATEGORY_LEVELS[ignored_category][0]
            features[f"{ignored_category}_o"] = 0.0
        return features

    def _aligned_proba(self, estimator, features):
        probabilities = estimator.predict_proba(features)
        aligned = np.zeros((len(features), len(self.classes_)))
        for index, label in enumerate(estimator.classes_):
            aligned[:, np.flatnonzero(self.classes_ == label)[0]] = probabilities[:, index]
        return aligned

    def _predict_with_estimator(
        self,
        Xg: pd.DataFrame,
        estimator,
        ignored_category: str | None = None,
    ) -> np.ndarray:
        """Predict with optional grade masking and marginalize other missing grades."""
        Xg = Xg.reset_index(drop=True)
        if self.cat_strategy != "marginalize":
            return self._aligned_proba(
                estimator, self._make_features(Xg, ignored_category)
            )

        miss = Xg[CATS].isna()
        P = np.zeros((len(Xg), len(self.classes_)))
        complete = ~miss.any(axis=1)
        if complete.any():
            P[complete.to_numpy()] = self._aligned_proba(
                estimator, self._make_features(Xg.loc[complete], ignored_category)
            )
        for pattern, rows in Xg[~complete].groupby(
            [miss.loc[~complete, column] for column in CATS]
        ).groups.items():
            missing_cols = [column for column, missing in zip(CATS, pattern) if missing]
            sub = Xg.loc[rows]
            probabilities = {
                column: self.cat_.proba(sub, column) for column in missing_cols
            }
            combos = list(
                itertools.product(*[CATEGORY_LEVELS[column] for column in missing_cols])
            )
            weights = np.ones((len(combos), len(sub)))
            for index, combo in enumerate(combos):
                for column, value in zip(missing_cols, combo):
                    weights[index] *= probabilities[column][value].to_numpy()
            keep = weights.max(axis=1) >= 1e-6
            combos = [combo for combo, include in zip(combos, keep) if include]
            weights = weights[keep]
            filled = pd.concat(
                [
                    sub.assign(**dict(zip(missing_cols, combo)))
                    for combo in combos
                ],
                ignore_index=True,
            )
            probabilities_all = self._aligned_proba(
                estimator, self._make_features(filled, ignored_category)
            )
            probabilities_all = probabilities_all.reshape(
                len(combos), len(sub), len(self.classes_)
            )
            accumulated = np.einsum("kn,knc->nc", weights, probabilities_all)
            P[np.asarray(rows)] = accumulated / accumulated.sum(axis=1, keepdims=True)
        return P

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xg = self.geo_.transform(X).reset_index(drop=True)
        if self.missing_grade_estimators_:
            missing = Xg[CATS].isna()
            P = np.zeros((len(Xg), len(self.classes_)))
            complete = np.flatnonzero(~missing.any(axis=1).to_numpy())
            if len(complete):
                P[complete] = self._predict_with_estimator(
                    Xg.iloc[complete], self.est_
                )
            incomplete = Xg[missing.any(axis=1)]
            for pattern, rows in incomplete.groupby(
                [missing.loc[incomplete.index, column] for column in CATS]
            ).groups.items():
                specialists = [
                    column for column, is_missing in zip(CATS, pattern) if is_missing
                ]
                estimates = [
                    self._predict_with_estimator(
                        Xg.loc[rows],
                        self.missing_grade_estimators_[column],
                        ignored_category=column,
                    )
                    for column in specialists
                ]
                P[np.asarray(rows)] = np.mean(estimates, axis=0)
        else:
            P = self._predict_with_estimator(Xg, self.est_)

        if self.boundary_estimators_:
            uncertain = np.flatnonzero(P.max(axis=1) < self.confidence_threshold)
            if len(uncertain):
                first_pair_mass = P[uncertain][:, [0, 1]].sum(axis=1)
                second_pair_mass = P[uncertain][:, [1, 2]].sum(axis=1)
                use_first_pair = first_pair_mass >= second_pair_mass
                for use_first, pair in ((True, (0, 1)), (False, (1, 2))):
                    rows = uncertain[use_first_pair == use_first]
                    if not len(rows):
                        continue
                    pair_proba = self._predict_with_estimator(
                        Xg.iloc[rows], self.boundary_estimators_[pair]
                    )
                    pair_mass = P[rows][:, list(pair)].sum(axis=1)
                    P[rows, pair[0]] = pair_mass * pair_proba[:, pair[0]]
                    P[rows, pair[1]] = pair_mass * pair_proba[:, pair[1]]
                    P[rows] /= P[rows].sum(axis=1, keepdims=True)
        return P

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
