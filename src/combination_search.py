"""Pre-registered test of smarter combination and decision rules for v1.2.

v1.2 averages the probabilities of its four members with equal weights and predicts
the most probable tier. This script tests whether learning HOW to combine the members,
or shifting the decision towards some tiers, raises Macro-F1.

No leakage (nested validation): for every outer fold (the same 5x3 folds as the
recorded v1.2 runs) the combination is learned only from out-of-fold member
probabilities produced by an INNER stratified 5-fold CV on that fold's training part.
The members are then refitted on the whole training part and the learned combination
is applied to the outer validation fold. Development is scored the same way (inner CV
on train.csv, members refitted on train.csv).

Variants (fixed 2026-12-14, before running):
  B0_equal    equal-weight average + argmax = v1.2 itself (reference; must reproduce the
              recorded v1.2 fold scores)
  B1_weights  non-negative member weights summing to 1, chosen to minimise the inner
              out-of-fold log-loss
  B2_stacking multinomial logistic regression (C = 1) on the log member probabilities
  B3_bias     equal average, then class multipliers for Mid-range and Premium
              (grid 0.70 ... 1.40, step 0.02; Budget fixed at 1) chosen to maximise
              inner out-of-fold Macro-F1
  B4_w_bias   B1 weights followed by B3-style class multipliers tuned on the weighted
              out-of-fold probabilities

Adoption rule (same as src/candidate_search.py): on all 7,200 labelled rows the mean
CV gain must exceed one standard error of v1.2 with paired p < 0.05, and development
Macro-F1 must not be lower than v1.2. Otherwise the variant is recorded as an
unsuccessful trial.

    python -m src.combination_search
Writes experiments/combination_search/<run_id>/.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

os.environ.setdefault("DIAMOND_MODEL_VERSION", "1.2")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from configs.config import (CV_FOLDS, CV_REPEATS, DEV_CSV, EXPERIMENTS_ROOT, MODEL_CONFIG,
                            MODEL_NAME, SEED, TRAIN_CSV)
from src.candidate_search import reference_scores
from src.data import load_labeled_data
from src.pipeline import make_model
from src.provenance import build_metadata

assert MODEL_NAME == "model_v1.2", "variants are defined relative to v1.2"
MEMBERS = MODEL_CONFIG["ensemble"]["members"]
GRID = np.round(np.arange(0.70, 1.4001, 0.02), 2)
EPS = 1e-12


def member_probs(model, X):
    """(n, n_members, 3) probabilities of each fitted member, through the full pipeline
    (repair, imputation, grade marginalisation). Their plain mean equals v1.2's output."""
    vote = model.est_
    out = []
    try:
        for est in vote.estimators_:
            model.est_ = est
            out.append(model.predict_proba(X))
    finally:
        model.est_ = vote
    return np.stack(out, axis=1)


def fit_member_probs(Xtr, ytr, Xte):
    return member_probs(make_model().fit(Xtr, ytr), Xte)


def inner_oof(X, y):
    oof = np.zeros((len(y), len(MEMBERS), 3))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        oof[b] = fit_member_probs(X.iloc[a], y[a], X.iloc[b])
    return oof


def learn_weights(M, y):
    def loss(t):
        w = np.exp(t) / np.exp(t).sum()
        P = np.einsum("nmk,m->nk", M, w)
        return -np.log(P[np.arange(len(y)), y] + EPS).mean()
    t = minimize(loss, np.zeros(M.shape[1]), method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 4000}).x
    return np.exp(t) / np.exp(t).sum()


def learn_bias(P, y):
    best, best_m = -1.0, np.ones(3)
    for a in GRID:
        for b in GRID:
            m = np.array([1.0, a, b])
            s = f1_score(y, (P * m).argmax(1), average="macro")
            if s > best + 1e-12 or (abs(s - best) <= 1e-12 and
                                    abs(a - 1) + abs(b - 1) < abs(best_m[1] - 1) + abs(best_m[2] - 1)):
                best, best_m = s, m
    return best_m


def stack_features(M):
    return np.log(M.reshape(len(M), -1) + 1e-6)


def predictions(M_in, y_in, M_out):
    """Learn every variant on inner OOF probabilities, return its labels on M_out."""
    eq_in, eq_out = M_in.mean(1), M_out.mean(1)
    w = learn_weights(M_in, y_in)
    w_in, w_out = np.einsum("nmk,m->nk", M_in, w), np.einsum("nmk,m->nk", M_out, w)
    stk = LogisticRegression(C=1.0, max_iter=5000).fit(stack_features(M_in), y_in)
    b3 = learn_bias(eq_in, y_in)
    b4 = learn_bias(w_in, y_in)
    preds = {"B0_equal": eq_out.argmax(1), "B1_weights": w_out.argmax(1),
             "B2_stacking": stk.predict(stack_features(M_out)),
             "B3_bias": (eq_out * b3).argmax(1), "B4_w_bias": (w_out * b4).argmax(1)}
    learned = {"weights": w.round(4).tolist(), "bias_B3": b3[1:].tolist(),
               "bias_B4": b4[1:].tolist()}
    return preds, learned


def outer_fold(X, y, tr, te):
    M_in = inner_oof(X.iloc[tr], y[tr])
    M_out = fit_member_probs(X.iloc[tr], y[tr], X.iloc[te])
    preds, learned = predictions(M_in, y[tr], M_out)
    return {k: f1_score(y[te], p, average="macro") for k, p in preds.items()}, learned


def nested_cv(X, y):
    splits = list(RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS,
                                          random_state=SEED).split(X, y))
    res = Parallel(n_jobs=15)(delayed(outer_fold)(X, y, a, b) for a, b in splits)
    scores = pd.DataFrame([r[0] for r in res])
    return scores, [r[1] for r in res]


def main():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    tr, ytr = load_labeled_data(TRAIN_CSV)
    dv, ydv = load_labeled_data(DEV_CSV)
    X_all, y_all = pd.concat([tr, dv], ignore_index=True), np.r_[ytr, ydv]
    ref_train, ref_all, ref_dev, comp_name = reference_scores()
    se_all = ref_all.std(ddof=1) / np.sqrt(len(ref_all))

    s_tr, learned_tr = nested_cv(tr, ytr)
    print("train CV done", flush=True)
    s_all, learned_all = nested_cv(X_all, y_all)
    print("all-rows CV done", flush=True)
    for name, s, ref in (("train", s_tr, ref_train), ("all", s_all, ref_all)):
        assert np.allclose(s["B0_equal"].to_numpy(), ref, atol=1e-12), \
            f"B0 does not reproduce v1.2 ({name})"
    dev_preds, learned_dev = predictions(inner_oof(tr, ytr), ytr, fit_member_probs(tr, ytr, dv))
    assert abs(f1_score(ydv, dev_preds["B0_equal"], average="macro") - ref_dev) < 1e-12

    rows = []
    for v in s_tr.columns:
        a_tr, a_all = s_tr[v].to_numpy(), s_all[v].to_numpy()
        dev_f1 = f1_score(ydv, dev_preds[v], average="macro")
        gain = a_all.mean() - ref_all.mean()
        p_all = ttest_rel(a_all, ref_all).pvalue if v != "B0_equal" else np.nan
        adopt = bool(v != "B0_equal" and gain > se_all and p_all < 0.05 and dev_f1 >= ref_dev)
        rows.append({"variant": v, "cv_train": a_tr.mean(), "gain_train": a_tr.mean() - ref_train.mean(),
                     "p_train": ttest_rel(a_tr, ref_train).pvalue if v != "B0_equal" else np.nan,
                     "cv_all": a_all.mean(), "gain_all": gain, "p_all": p_all,
                     "folds_better_all": int((a_all > ref_all).sum()),
                     "dev_macro_f1": dev_f1, "dev_accuracy": accuracy_score(ydv, dev_preds[v]),
                     "adopt": adopt})
        r = rows[-1]
        print(f"{v:12s} train {r['cv_train']:.4f} ({r['gain_train']:+.4f}) | all {r['cv_all']:.4f} "
              f"({gain:+.4f}, p={p_all:.3f}, {r['folds_better_all']}/15) | dev {dev_f1:.4f} -> "
              f"{'ADOPT' if adopt else 'keep v1.2'}", flush=True)
    print("learned on train (for development):", learned_dev)

    out = EXPERIMENTS_ROOT / "combination_search" / run_id
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    folds = pd.concat([s_tr.assign(setting="train_cv"), s_all.assign(setting="all_labelled_cv")])
    folds.insert(0, "fold", list(range(1, 16)) * 2)
    folds.to_csv(out / "folds.csv", index=False)
    manifest = {"run_id": run_id, "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "reference": {"version": MODEL_NAME, "cv_train": float(ref_train.mean()),
                              "cv_all": float(ref_all.mean()), "one_se_all": float(se_all),
                              "dev_macro_f1": float(ref_dev), "all_rows_comparison": comp_name},
                "rule": "all-rows gain > 1 SE of v1.2 and paired p < 0.05 and development "
                        "Macro-F1 not lower than v1.2",
                "members": MEMBERS, "bias_grid": [float(GRID[0]), float(GRID[-1]), 0.02],
                "learned_on_train_for_development": learned_dev,
                "learned_per_fold_all_rows": learned_all,
                **build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV})}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(EXPERIMENTS_ROOT.parent)}")


if __name__ == "__main__":
    main()
