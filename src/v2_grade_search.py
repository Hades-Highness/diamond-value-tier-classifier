"""Pre-registered follow-up to src/v2_search.py: better grade guessing (fixed 2026-12-17).

v1.2 handles a missing cut / colour / clarity by averaging its prediction over every
possible grade, weighted by P(grade | measurements). Those weights come from a random
forest that sees only four inputs (log carat, depth, table, log x/y). If the weights are
sharper and better calibrated, the averaged prediction should be better on rows with a
missing grade, which are the weakest rows and more common in messy files.

The v1.2 code is not changed: the stronger guesser is a subclass of CategoricalImputer
and is plugged in through a subclass of DiamondTierClassifier defined here.

Variants (fixed before running):
  G1_hgb_grades   histogram gradient boosting guesser with inputs log carat, depth, table,
                  log x/y, log z/mean(x, y) and the OTHER two grades (ordinal codes; a
                  missing other grade is passed as missing, which the model handles
                  natively).
  G2_hgb_numeric  the same guesser with the numeric inputs only (no other grades), to
                  see whether the other grades are what helps.

Diagnostic (reported, not used for the decision): log-loss and accuracy of each guesser
on the observed cut and clarity of development.csv, fitted on train.csv.

Scores and adoption rules: exactly as in src/v2_search.py (ACCURACY or ROBUSTNESS rule
against the recorded v1.2 scores; tie-break by all-rows CV).

    python -m src.v2_grade_search            # full run
    python -m src.v2_grade_search --smoke    # diagnostic + quick check
Writes experiments/v2_grade_search/<run_id>/.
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
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

from configs.config import (CATEGORY_LEVELS, CV_FOLDS, CV_REPEATS, DEV_CSV, EXPERIMENTS_ROOT,
                            MODEL_NAME, SEED, TRAIN_CSV)
from src.augmentation_search import damaged_sets, robustness
from src.candidate_search import reference_scores
from src.data import load_labeled_data
from src.evaluation import repeated_cv
from src.features import CategoricalImputer, make_features
from src.geometry import GeometryImputer
from src.models import DiamondTierClassifier
from src.pipeline import make_model

assert MODEL_NAME == "model_v1.2", "variants are defined relative to v1.2"
CATS = list(CATEGORY_LEVELS)


def _inputs(X: pd.DataFrame, column: str, use_grades: bool) -> np.ndarray:
    cols = [np.log(X.carat), X.depth, X.table, np.log(X.x / X.y),
            np.log(X.z / ((X.x + X.y) / 2))]
    if use_grades:
        for other in CATS:
            if other != column:
                codes = {lvl: i for i, lvl in enumerate(CATEGORY_LEVELS[other])}
                cols.append(X[other].map(codes).astype(float))
    return np.column_stack([np.asarray(c, dtype=float) for c in cols])


class StrongGradeImputer(CategoricalImputer):
    """Grade guesser: histogram gradient boosting per grade (see module docstring)."""

    def __init__(self, strategy: str = "model", random_state: int = SEED,
                 use_grades: bool = True):
        super().__init__(strategy=strategy, random_state=random_state)
        self.use_grades = use_grades

    def fit(self, X: pd.DataFrame, y=None):
        self.modes_ = {c: X[c].mode().iloc[0] for c in CATEGORY_LEVELS}
        self.models_ = {}
        for c in CATEGORY_LEVELS:
            observed = X[c].notna().to_numpy()
            model = HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
                l2_regularization=1.0, early_stopping=False, random_state=self.random_state)
            model.fit(_inputs(X, c, self.use_grades)[observed], X.loc[observed, c].to_numpy())
            self.models_[c] = model
        return self

    def proba(self, X: pd.DataFrame, column: str) -> pd.DataFrame:
        model = self.models_[column]
        p = model.predict_proba(_inputs(X, column, self.use_grades))
        out = pd.DataFrame(0.0, index=X.index, columns=CATEGORY_LEVELS[column])
        for i, label in enumerate(model.classes_):
            out[label] = p[:, i]
        return out


class GradeGuessClassifier(DiamondTierClassifier):
    """v1.2's pipeline with the stronger grade guesser (same fit otherwise)."""

    def __init__(self, estimator=None, cat_strategy="marginalize", repair=True,
                 numeric_strategy="geometric", use_grades=True):
        super().__init__(estimator=estimator, cat_strategy=cat_strategy, repair=repair,
                         numeric_strategy=numeric_strategy)
        self.use_grades = use_grades

    def fit(self, X, y):
        y = np.asarray(y)
        self.geo_ = GeometryImputer(repair=self.repair, strategy=self.numeric_strategy).fit(X)
        Xg = self.geo_.transform(X)
        self.cat_ = StrongGradeImputer(strategy="model", random_state=SEED,
                                       use_grades=self.use_grades).fit(Xg)
        F = make_features(self.cat_.transform(Xg))
        self.est_ = clone(self.estimator).fit(F, y)
        self.classes_ = np.asarray(self.est_.classes_)
        return self


def make_variant(vid):
    base = make_model()
    return GradeGuessClassifier(base.estimator, base.cat_strategy, base.repair,
                                base.numeric_strategy, use_grades=(vid == "G1_hgb_grades"))


VARIANTS = {
    "G1_hgb_grades": "grade guesser: gradient boosting on 5 measurements + the other grades",
    "G2_hgb_numeric": "grade guesser: gradient boosting on 5 measurements only",
}


def diagnostic():
    """Log-loss / accuracy of each guesser on development's observed cut and clarity."""
    tr, _ = load_labeled_data(TRAIN_CSV)
    dv, _ = load_labeled_data(DEV_CSV)
    geo = GeometryImputer(repair=True, strategy="geometric").fit(tr)
    Tg, Dg = geo.transform(tr), geo.transform(dv)
    guessers = {"v1.2 (random forest, 4 inputs)": CategoricalImputer("model").fit(Tg),
                "G1 (boosting + other grades)": StrongGradeImputer(use_grades=True).fit(Tg),
                "G2 (boosting, measurements)": StrongGradeImputer(use_grades=False).fit(Tg)}
    rows = []
    for name, g in guessers.items():
        for c in ("cut", "color", "clarity"):
            obs = Dg[c].notna()
            P = g.proba(Dg[obs], c)
            P = P[sorted(P.columns)]            # log_loss expects alphabetical label order
            truth = Dg.loc[obs, c]
            rows.append({"guesser": name, "grade": c,
                         "log_loss": log_loss(truth, np.clip(P.to_numpy(), 1e-6, 1),
                                              labels=list(P.columns)),
                         "accuracy": float((P.idxmax(axis=1) == truth).mean())})
    df = pd.DataFrame(rows)
    print(df.pivot(index="guesser", columns="grade", values=["log_loss", "accuracy"])
          .round(3).to_string(), flush=True)
    return df


def main():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    diag = diagnostic()
    tr, ytr = load_labeled_data(TRAIN_CSV)
    dv, ydv = load_labeled_data(DEV_CSV)
    X_all, y_all = pd.concat([tr, dv], ignore_index=True), np.r_[ytr, ydv]
    ref_train, ref_all, ref_dev, comp_name = reference_scores()
    se_all = ref_all.std(ddof=1) / np.sqrt(len(ref_all))
    cv = dict(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, seed=SEED, n_jobs=15)
    raw_dev = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
    sets = damaged_sets(raw_dev)

    ref_model = make_model().fit(tr, ytr)
    assert abs(f1_score(ydv, ref_model.predict(dv), average="macro") - ref_dev) < 1e-12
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
        print(f"{vid:15s} train {r['cv_train']:.4f} ({r['gain_train']:+.4f}, p={r['p_train']:.3f})"
              f" | all {r['cv_all']:.4f} ({gain:+.4f}, p={p_all:.3f}, {r['folds_better_all']}/15)"
              f" | dev {dev_f1:.4f} | damaged {rob_mean:.4f} ({rob_mean - ref_rob:+.4f}) -> "
              f"{'PASS' if acc_rule or rob_rule else 'keep v1.2'} [{r['minutes']:.1f} min]",
              flush=True)

    res = pd.DataFrame(rows)
    passing = res[res.accuracy_rule | res.robustness_rule]
    winner = None if passing.empty else str(passing.sort_values("cv_all").variant.iloc[-1])
    print(f"winner: {winner or 'none (v1.2 stays final)'}", flush=True)

    out = EXPERIMENTS_ROOT / "v2_grade_search" / run_id
    out.mkdir(parents=True)
    res.to_csv(out / "results.csv", index=False)
    diag.to_csv(out / "grade_guess_diagnostic.csv", index=False)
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
                "rules": "as src/v2_search.py (accuracy or robustness rule; tie-break by "
                         "all-rows CV)",
                "variants": VARIANTS, "winner": winner,
                **build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV})}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(EXPERIMENTS_ROOT.parent)}")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        diagnostic()
        tr, ytr = load_labeled_data(TRAIN_CSV)
        dv, ydv = load_labeled_data(DEV_CSV)
        for vid in VARIANTS:
            m = make_variant(vid).fit(tr.iloc[:1500], ytr[:1500])
            P = m.predict_proba(dv)
            assert np.allclose(P.sum(1), 1)
            print(vid, "dev", round(f1_score(ydv, P.argmax(1), average="macro"), 4))
    else:
        main()
