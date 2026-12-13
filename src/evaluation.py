"""Evaluation helpers: repeated stratified CV, metrics and statistical tests."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold

from configs.config import CV_FOLDS, CV_REPEATS, FEATURE_COLS, LABELS, SEED


def metrics(y_true, proba) -> dict:
    """Macro-F1 (official), accuracy, per-class F1, log-loss and the share of
    'non-adjacent' errors (Budget <-> Premium), which an ordinal-aware model
    should almost never make."""
    y_pred = np.argmax(proba, axis=1)
    per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2])
    out = {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-12, 1), labels=[0, 1, 2]),
        "far_errors": int(np.sum(np.abs(y_true - y_pred) == 2)),
    }
    for lab, f in zip(LABELS, per_class):
        out[f"f1_{lab}"] = f
    return out


def _fit_predict(clf, X, y, tr_idx, te_idx):
    m = clone(clf).fit(X.iloc[tr_idx], y[tr_idx])
    return te_idx, m.predict_proba(X.iloc[te_idx])


def repeated_cv(clf, X: pd.DataFrame, y: np.ndarray, n_splits: int = CV_FOLDS,
                n_repeats: int = CV_REPEATS, seed: int = SEED, n_jobs: int = 15):
    """Repeated stratified k-fold CV with ALL preprocessing refitted per fold.

    Returns (fold_scores, oof) where fold_scores is the list of per-fold
    Macro-F1 values and oof[r] the out-of-fold probability matrix of repeat r.
    """
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(rskf.split(X, y))
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(clf, X, y, a, b) for a, b in splits)
    oof = np.zeros((n_repeats, len(y), 3))
    scores = []
    for i, (te, P) in enumerate(res):
        oof[i // n_splits, te] = P
        scores.append(f1_score(y[te], P.argmax(1), average="macro"))
    return np.array(scores), oof


def evaluate(clf, Xtr, ytr, Xdev, ydev, n_jobs: int = 15, **cv_kw) -> dict:
    """CV on the training set + a single fit on train scored on development."""
    t0 = time.time()
    scores, oof = repeated_cv(clf, Xtr, ytr, n_jobs=n_jobs, **cv_kw)
    t_cv = time.time() - t0
    t0 = time.time()
    model = clone(clf).fit(Xtr, ytr)
    fit_time = time.time() - t0
    P_dev = model.predict_proba(Xdev)
    dev = metrics(ydev, P_dev)
    miss = Xdev[FEATURE_COLS].isna().any(axis=1).to_numpy()   # rows where imputation matters
    dev["macro_f1_missing_rows"] = f1_score(ydev[miss], P_dev[miss].argmax(1), average="macro")
    return {
        "cv_macro_f1": scores.mean(), "cv_std": scores.std(ddof=1),
        "cv_accuracy": np.mean([accuracy_score(ytr, o.argmax(1)) for o in oof]),
        **{f"dev_{k}": v for k, v in dev.items()},
        "fit_seconds": fit_time, "cv_seconds": t_cv,
        "_fold_scores": scores, "_oof": oof, "_dev_proba": P_dev, "_model": model,
    }


def paired_test(scores_a, scores_b) -> float:
    """Two-sided paired t-test p-value on matched CV folds (same splits).

    Fold scores are not independent (overlapping training sets), so this
    p-value is optimistic; we use it only as a rough guide, together with
    the effect size and the development-set result."""
    if np.allclose(scores_a, scores_b):
        return 1.0
    return float(stats.ttest_rel(scores_a, scores_b).pvalue)


def mcnemar(y, pred_a, pred_b) -> float:
    """Exact McNemar test (binomial) on the development set."""
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def bootstrap_ci(y, pred, n_boot: int = 2000, seed: int = SEED, alpha: float = 0.05):
    """Percentile bootstrap confidence interval for Macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = f1_score(y[idx], pred[idx], average="macro")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def confusion(y, pred) -> pd.DataFrame:
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    return pd.DataFrame(cm, index=[f"true {l}" for l in LABELS],
                        columns=[f"pred {l}" for l in LABELS])
