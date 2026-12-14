"""Pre-registered test of training-data augmentation for the default version (v1.2).

Every variant wraps the unchanged v1.2 pipeline in ``AugmentedClassifier``: augmented rows
are generated from the TRAINING part of each fold only (inside ``fit``), never from the
validation fold or the development set, so no information leaks into the scores.

Variants (fixed 2026-12-14, before running):
  A1_jitter   one extra copy of every training row with small measurement noise on the
              two columns far from the price borders: table + N(0, 0.5) and
              depth + N(0, 0.2); z is recomputed from depth so the copy stays physically
              consistent (R2), carat / x / y are untouched (no label noise near the
              carat thresholds).
  A2_smote    SMOTE-style oversampling of Mid-range and Premium up to the Budget count:
              new rows interpolate log-carat, depth, table, x, y, z between a complete row
              and one of its 5 nearest same-class neighbours; grades are copied from one of
              the two parents.
  A3_masking  one extra copy of every training row in which cut / colour / clarity are
              each blanked with probability 0.3 (at least one per row), so the model
              trains on rows whose grades had to be filled in.

Scores (same folds and seeds as the recorded v1.2 runs):
  * 5x3 CV on train.csv and on all 7,200 labelled rows, paired with the v1.2 scores
  * one fit on train.csv scored on development.csv
  * robustness: the same fit scored on damaged copies of development.csv (the
    src.stress_test scenarios, seeds 0 1 2) plus three files with a whole grade column
    removed (no cut / no colour / no clarity)

Adoption rules, fixed BEFORE running:
  ACCURACY  as in src/candidate_search.py: all-rows CV gain > 1 SE of v1.2 and paired
            p < 0.05 and development Macro-F1 not lower than v1.2.
  ROBUSTNESS  mean Macro-F1 over all damaged scenarios at least +0.005 above v1.2 (same
            damage), AND all-rows CV not significantly worse (not: gain < 0 with p < 0.05),
            AND development Macro-F1 at most 0.002 below v1.2.
A variant passing either rule is proposed as v1.3; otherwise it is recorded as an
unsuccessful trial and v1.2 stays the default.

    python -m src.augmentation_search
Writes experiments/augmentation_search/<run_id>/ (results.csv, folds.csv, robustness.csv,
manifest.json).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

os.environ.setdefault("DIAMOND_MODEL_VERSION", "1.2")

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors

from configs.config import (CV_FOLDS, CV_REPEATS, DEV_CSV, EXPERIMENTS_ROOT, MODEL_NAME, SEED,
                            TRAIN_CSV)
from src.candidate_search import reference_scores
from src.cleaning import standardize
from src.data import load_labeled_data
from src.evaluation import repeated_cv
from src.pipeline import make_model
from src.provenance import build_metadata
from src.stress_test import SCENARIOS, corrupt

assert MODEL_NAME == "model_v1.2", "variants are defined relative to v1.2"
GRADES = ["cut", "color", "clarity"]
STRESS_SEEDS = (0, 1, 2)


def _jitter(X, y, rng):
    A = X.copy()
    A["table"] = A["table"] + rng.normal(0, 0.5, len(A))
    A["depth"] = A["depth"] + rng.normal(0, 0.2, len(A))
    ok = A[["depth", "x", "y"]].notna().all(axis=1) & A["z"].notna()
    A.loc[ok, "z"] = A.loc[ok, "depth"] * (A.loc[ok, "x"] + A.loc[ok, "y"]) / 200
    return A, y


def _smote(X, y, rng, k=5):
    num = ["carat", "depth", "table", "x", "y", "z"]
    complete = X[num + GRADES].notna().all(axis=1).to_numpy()
    target = np.bincount(y).max()
    new_X, new_y = [], []
    for c in np.unique(y):
        need = target - (y == c).sum()
        idx = np.where((y == c) & complete)[0]
        if need <= 0 or len(idx) <= k:
            continue
        S = X.iloc[idx]
        Z = S[num].assign(carat=np.log(S.carat)).to_numpy(float)
        Z = (Z - Z.mean(0)) / Z.std(0)
        nb = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
        a = rng.integers(0, len(idx), need)
        b = nb[a, rng.integers(0, k, need)]
        lam = rng.random(need)[:, None]
        P, Q = S.iloc[a].reset_index(drop=True), S.iloc[b].reset_index(drop=True)
        N = P.copy()
        vals = (1 - lam) * P[num].assign(carat=np.log(P.carat)).to_numpy(float) \
            + lam * Q[num].assign(carat=np.log(Q.carat)).to_numpy(float)
        N[num] = vals
        N["carat"] = np.exp(N["carat"])
        pick_q = rng.random(need) < 0.5
        for g in GRADES:
            N.loc[pick_q, g] = Q.loc[pick_q, g].to_numpy()
        new_X.append(N)
        new_y.append(np.full(need, c))
    if not new_X:
        return X.iloc[:0], y[:0]
    return pd.concat(new_X, ignore_index=True), np.concatenate(new_y)


def _masking(X, y, rng, p=0.3):
    A = X.copy().reset_index(drop=True)
    M = rng.random((len(A), 3)) < p
    none = ~M.any(axis=1)
    M[none, rng.integers(0, 3, none.sum())] = True
    for j, g in enumerate(GRADES):
        A.loc[M[:, j], g] = np.nan
    return A, y


AUGMENTERS = {"none": None, "jitter": _jitter, "smote": _smote, "masking": _masking}


class AugmentedClassifier(ClassifierMixin, BaseEstimator):
    """Fit ``base`` on the training rows plus augmented rows made from them only."""

    def __init__(self, base=None, kind="none", seed=SEED):
        self.base = base
        self.kind = kind
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        X = X.reset_index(drop=True)
        if self.kind != "none":
            Xa, ya = AUGMENTERS[self.kind](X, y, np.random.default_rng(self.seed))
            X = pd.concat([X, Xa], ignore_index=True)
            y = np.concatenate([y, ya])
        self.model_ = clone(self.base).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


VARIANTS = {
    "A1_jitter": "extra noisy copy: table + N(0,0.5), depth + N(0,0.2), z recomputed",
    "A2_smote": "SMOTE-style oversampling of Mid-range and Premium to the Budget count",
    "A3_masking": "extra copy with cut/colour/clarity each blanked with p=0.3 (>=1 per row)",
}


def damaged_sets(raw_dev):
    """(scenario, rate, seed, standardised frame) for every damaged copy of development."""
    out = []
    for kind, rate in SCENARIOS:
        if kind == "clean":
            continue
        for s in STRESS_SEEDS:
            out.append((kind, rate, s, standardize(corrupt(raw_dev, kind, rate,
                                                           np.random.default_rng(SEED + s)))))
    for g in GRADES:
        out.append((f"no_{g}_column", 1.0, 0, standardize(raw_dev.drop(columns=[g]))))
    return out


def robustness(model, sets, ydv, label):
    return [{"variant": label, "scenario": k, "rate": r, "seed": s,
             "macro_f1": f1_score(ydv, model.predict(D), average="macro")}
            for k, r, s, D in sets]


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

    # reference: the wrapper with no augmentation must reproduce v1.2 on development
    ref_model = AugmentedClassifier(make_model(), "none").fit(tr, ytr)
    ref_dev_check = f1_score(ydv, ref_model.predict(dv), average="macro")
    assert abs(ref_dev_check - ref_dev) < 1e-12, (ref_dev_check, ref_dev)
    rob = robustness(ref_model, sets, ydv, "v1.2")
    ref_rob = pd.DataFrame(rob).macro_f1.mean()
    print(f"v1.2 reference: dev {ref_dev:.4f} | damaged mean {ref_rob:.4f}", flush=True)

    rows, folds = [], []
    for vid, desc in VARIANTS.items():
        kind = vid.split("_", 1)[1]
        clf = AugmentedClassifier(make_model(), kind)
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
                     "accuracy_rule": acc_rule, "robustness_rule": rob_rule})
        folds += [{"variant": vid, "setting": st, "fold": i + 1, "score": v}
                  for st, arr in (("train_cv", s_tr), ("all_labelled_cv", s_all))
                  for i, v in enumerate(arr)]
        r = rows[-1]
        print(f"{vid:11s} train {r['cv_train']:.4f} ({r['gain_train']:+.4f}, p={r['p_train']:.3f}) "
              f"| all {r['cv_all']:.4f} ({gain:+.4f}, p={p_all:.3f}, {r['folds_better_all']}/15) "
              f"| dev {dev_f1:.4f} | damaged {rob_mean:.4f} ({rob_mean - ref_rob:+.4f}) -> "
              f"{'ADOPT' if acc_rule or rob_rule else 'keep v1.2'}", flush=True)

    out = EXPERIMENTS_ROOT / "augmentation_search" / run_id
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    robdf = pd.DataFrame(rob)
    robdf.to_csv(out / "robustness.csv", index=False)
    robdf.groupby(["scenario", "rate", "variant"], sort=False).macro_f1.mean().unstack() \
        .to_csv(out / "robustness_summary.csv")
    manifest = {"run_id": run_id, "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "reference": {"version": MODEL_NAME, "cv_train": float(ref_train.mean()),
                              "cv_all": float(ref_all.mean()), "one_se_all": float(se_all),
                              "dev_macro_f1": float(ref_dev), "damaged_mean_f1": float(ref_rob),
                              "all_rows_comparison": comp_name},
                "rules": {"accuracy": "all-rows gain > 1 SE of v1.2 and paired p < 0.05 and "
                                      "development Macro-F1 not lower than v1.2",
                          "robustness": "damaged mean Macro-F1 >= v1.2 + 0.005 and all-rows "
                                        "CV not significantly worse and development "
                                        "Macro-F1 >= v1.2 - 0.002"},
                "variants": VARIANTS, "stress_seeds": list(STRESS_SEEDS),
                **build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV})}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(EXPERIMENTS_ROOT.parent)}")


if __name__ == "__main__":
    main()
