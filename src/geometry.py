"""Fitted preprocessing: geometric consistency repair, imputation and features.

Key idea: a diamond's weight and its dimensions are tied together by physics,
so a missing or corrupted measurement can usually be *recomputed* from the
others instead of being replaced by a column median:

  (R1)  x ~ y                               round stones are almost circular
  (R2)  z = depth/100 * (x + y)/2           definition of total depth %
  (R3)  log(carat) = a + b*log(x*y*z)       weight is proportional to volume
  (R4)  (R3) with z replaced by its (R2) value, i.e. carat ~ x, y, depth

On train.csv the residual of (R3) has a robust std of only 0.016 in log-carat
(about 1.6 %), (R1) holds within 5 % and (R2) within 0.2 %. All coefficients
and noise scales are fitted on training data only (inside each CV fold).

Consistency repair works like a parity check: every relation involves a known
subset of variables, so the pattern of *violated* relations points to the
corrupted variable (e.g. only R2+R3 violated -> z is wrong; R3+R4 -> carat).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from configs.config import NUMERIC_COLS

GEOM = ["carat", "x", "y", "z", "depth"]


def _ols(x: np.ndarray, y: np.ndarray, trim: float = 0.20):
    """Simple linear fit y = a + b*x, refitted once after dropping large residuals."""
    A = np.c_[np.ones_like(x), x]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    keep = np.abs(y - A @ coef) < trim
    return np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]


# variables taking part in each relation (used for the parity-check decoding)
RELATIONS = {"R1": ("x", "y"),
             "R2": ("z", "depth", "x", "y"),
             "R3": ("carat", "x", "y", "z"),
             "R4": ("carat", "x", "y", "depth")}


class GeometryImputer(TransformerMixin, BaseEstimator):
    """Detect inconsistent measurements, then fill numeric gaps from physics.

    Parameters
    ----------
    repair : bool
        Run the parity-check repair. Each relation's residual is divided by a
        noise scale fitted on training data (99.9th percentile / 3). A row is
        suspicious if some relation exceeds ``threshold`` (=6, i.e. twice the
        99.9th percentile of clean data). The blamed variable is the one that
        (i) leaves every relation it is NOT part of consistent and (ii) is
        most strongly contradicted by ALL relations it IS part of. It is set to
        NaN and re-imputed from the others. Up to ``max_repairs`` per row.
    strategy : 'geometric' | 'median'
        'median' is the naive baseline used in the ablation study: every
        missing numeric value gets its training-set median (no repair).
    """

    def __init__(self, repair: bool = True, max_repairs: int = 2, strategy: str = "geometric",
                 threshold: float = 6.0):
        self.repair = repair
        self.max_repairs = max_repairs
        self.strategy = strategy
        self.threshold = threshold

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y=None):
        d = X
        full = d[GEOM].notna().all(axis=1) & (d[GEOM] > 0).all(axis=1)   # usable rows only
        f = d[full]
        f = f[(f.x / f.y).between(0.9, 1.1)]
        lc = np.log(f.carat.to_numpy())
        self.a_, self.b_ = _ols(np.log((f.x * f.y * f.z).to_numpy()), lc)     # (R3)
        self.c_, self.d_ = _ols(np.log((f.x * f.y).to_numpy()), lc)           # carat ~ area
        diam = np.log(((f.x + f.y) / 2).to_numpy())
        self.e_, self.f_ = _ols(lc, diam, trim=0.08)                          # diameter ~ carat
        self.xy_ratio_ = float(np.median(f.x / f.y))
        self.depth_median_ = float(d.depth.median())
        self.table_median_ = float(d.table.median())
        self.carat_median_ = float(d.carat.median())
        self.depth_by_cut_ = d.groupby("cut").depth.median().to_dict()
        self.table_by_cut_ = d.groupby("cut").table.median().to_dict()
        self.medians_ = d[NUMERIC_COLS].median().to_dict()
        # noise scale of each relation on the training data
        res = self.residuals(d).abs().replace(np.inf, np.nan)   # inf: log of a 0 value
        self.scale_ = {e: max(float(res[e].quantile(0.999)) / 3, 1e-3) for e in RELATIONS}
        return self

    # ------------------------------------------------------- repair helpers
    def residuals(self, d: pd.DataFrame) -> pd.DataFrame:
        """Signed residual of every relation (NaN when a variable is missing)."""
        a, b, r = self.a_, self.b_, self.xy_ratio_
        x, y, z, dep, car = d.x, d.y, d.z, d.depth, d.carat
        xx, yy = x.fillna(y * r), y.fillna(x / r)      # one of x / y may be missing
        mxy = (xx + yy) / 2
        return pd.DataFrame({
            "R1": np.log(x / y) - np.log(r),
            "R2": np.log(z) - np.log(dep * mxy / 100),
            "R3": np.log(car) - (a + b * np.log(xx * yy * z)),
            "R4": np.log(car) - (a + b * np.log(xx * yy * dep * mxy / 100)),
        }, index=d.index)

    def relation_scores(self, d: pd.DataFrame) -> pd.DataFrame:
        """|residual| / noise scale; > threshold means the relation is violated."""
        res = self.residuals(d).abs()
        return pd.DataFrame({e: res[e] / self.scale_[e] for e in RELATIONS})

    def _blame(self, d: pd.DataFrame, U: pd.DataFrame) -> pd.Series:
        """Pick the variable that best explains the violated relations."""
        T = self.threshold
        unexplained, support = {}, {}
        for v in GEOM:
            outside = [e for e, vs in RELATIONS.items() if v not in vs]
            inside = [e for e, vs in RELATIONS.items() if v in vs]
            if outside:
                unexplained[v] = U[outside].max(axis=1).fillna(0.0)
            else:
                unexplained[v] = pd.Series(0.0, index=U.index)
            sup = U[inside].min(axis=1)                       # weakest contradiction
            sup[d[v].isna()] = -np.inf                        # cannot blame a missing value
            support[v] = sup.fillna(-np.inf)
        unexplained, support = pd.DataFrame(unexplained), pd.DataFrame(support)
        rank = support.where(unexplained <= T, -1e9 - unexplained)
        culprit = rank.idxmax(axis=1)
        # x and y take part in the same relations: decide with size references
        # that use neither x nor y (diameter implied by carat, by z and depth)
        xy = culprit.isin(["x", "y"]) & d.x.notna() & d.y.notna()
        if xy.any():
            s = d[xy]
            refs = pd.concat([np.exp(self.e_ + self.f_ * np.log(s.carat)), 100 * s.z / s.depth],
                             axis=1).median(axis=1)
            dev_x = np.abs(np.log(s.x / np.sqrt(self.xy_ratio_) / refs))
            dev_y = np.abs(np.log(s.y * np.sqrt(self.xy_ratio_) / refs))
            pick = pd.Series(np.where(dev_x >= dev_y, "x", "y"), index=s.index)
            culprit[xy] = pick.where(refs.notna(), culprit[xy])
        # z and depth tie when carat is unknown: blame the one implying an atypical depth
        tie = culprit.isin(["z", "depth"]) & (support["z"] == support["depth"])
        if tie.any():
            s = d[tie]
            implied = 200 * s.z / (s.x.fillna(s.y) + s.y.fillna(s.x))
            culprit[tie] = np.where((s.depth - self.depth_median_).abs() >=
                                    (implied - self.depth_median_).abs(), "depth", "z")
        return culprit

    def _repair(self, d: pd.DataFrame):
        d = d.copy()
        flags = pd.DataFrame(False, index=d.index, columns=GEOM)
        for _ in range(self.max_repairs):
            U = self.relation_scores(d)
            bad = U.max(axis=1) > self.threshold
            if not bad.any():
                break
            culprit = self._blame(d[bad], U[bad])
            for v in GEOM:
                rows = culprit.index[culprit == v]
                d.loc[rows, v] = np.nan
                flags.loc[rows, v] = True
        return d, flags

    # ------------------------------------------------------- imputation
    def _impute(self, d: pd.DataFrame) -> pd.DataFrame:
        a, b, c, dd, e, f = self.a_, self.b_, self.c_, self.d_, self.e_, self.f_
        for _ in range(2):                  # two passes let information propagate
            d["x"] = d.x.fillna(d.y * self.xy_ratio_)
            d["y"] = d.y.fillna(d.x / self.xy_ratio_)
            mean_d = 100 * d.z / d.depth                   # both x and y missing: use R2
            d["x"] = d.x.fillna(mean_d * np.sqrt(self.xy_ratio_))
            d["y"] = d.y.fillna(mean_d / np.sqrt(self.xy_ratio_))
            d["z"] = d.z.fillna(d.depth * (d.x + d.y) / 200)
            d["depth"] = d.depth.fillna(200 * d.z / (d.x + d.y))
            d["carat"] = d.carat.fillna(np.exp(a + b * np.log(d.x * d.y * d.z)))
            d["carat"] = d.carat.fillna(np.exp(c + dd * np.log(d.x * d.y)))
            diam = np.exp(e + f * np.log(d.carat))
            d["x"] = d.x.fillna(diam * np.sqrt(self.xy_ratio_))
            d["y"] = d.y.fillna(diam / np.sqrt(self.xy_ratio_))
            d["z"] = d.z.fillna(np.exp((np.log(d.carat) - a) / b) / (d.x * d.y))
            d["depth"] = d.depth.fillna(200 * d.z / (d.x + d.y))
        # Last resort for values with no geometric information at all
        d["depth"] = d.depth.fillna(d.cut.map(self.depth_by_cut_)).fillna(self.depth_median_)
        d["table"] = d.table.fillna(d.cut.map(self.table_by_cut_)).fillna(self.table_median_)
        if d.carat.isna().any():            # nothing about size is known
            d["carat"] = d.carat.fillna(self.carat_median_)
            diam = np.exp(e + f * np.log(d.carat))
            d["x"] = d.x.fillna(diam)
            d["y"] = d.y.fillna(diam)
            d["z"] = d.z.fillna(d.depth * diam / 100)
        return d

    def transform(self, X: pd.DataFrame, return_flags: bool = False):
        d = X.copy()
        missing_before = d[NUMERIC_COLS].isna()
        flags = pd.DataFrame(False, index=d.index, columns=GEOM)
        if self.strategy == "median":
            d[NUMERIC_COLS] = d[NUMERIC_COLS].fillna(self.medians_)
        elif self.strategy == "none":           # leave NaN for models that handle it
            pass
        else:
            if self.repair:
                d, flags = self._repair(d)
            d = self._impute(d)
        if return_flags:
            return d, flags, missing_before
        return d
