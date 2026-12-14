"""Pre-registered search for a successor of the default version (v1.2).

Each candidate is a variation of the v1.2 soft-vote ensemble. Every candidate is scored
on the SAME folds as the recorded v1.2 runs:
  * 5x3 CV on train.csv            (compared with experiments/model_v1.2/cv_scores.csv)
  * 5x3 CV on train + development  (compared with the v1.2 column of the latest
                                    experiments/comparisons/*_v1.0_vs_v1.2/scores.csv)
  * one fit on train.csv scored on development.csv

Adoption rule, fixed BEFORE running (2026-12-14): a candidate replaces v1.2 only if, on
all 7,200 labelled rows, its mean CV Macro-F1 exceeds v1.2's by more than one standard
error of v1.2 AND the paired t-test gives p < 0.05, AND its development Macro-F1 is not
lower than v1.2's. Otherwise it is recorded as an unsuccessful trial.

    python -m src.candidate_search
Writes experiments/candidate_search/<run_id>/ (results.csv, folds.csv, manifest.json).
"""
from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("DIAMOND_MODEL_VERSION", "1.2")

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, f1_score

from configs.config import (CV_FOLDS, CV_REPEATS, DEV_CSV, EXPERIMENTS_ROOT, MODEL_CONFIG,
                            MODEL_NAME, SEED, TRAIN_CSV)
from src.data import load_labeled_data
from src.evaluation import repeated_cv
from src.models import DiamondTierClassifier, build_model
from src.provenance import build_metadata

assert MODEL_NAME == "model_v1.2", "candidates are defined relative to v1.2"
BASE = MODEL_CONFIG["ensemble"]
LVOL_VIEW = ["lcarat", "cut_o", "color_o", "clarity_o", "depth", "table", "x", "y", "z", "lvol"]
INTERACT_VIEW = ["lcarat", "cut_o", "color_o", "clarity_o", "depth", "table",
                 "lcarat_x_color", "lcarat_x_clarity"]


def variant(add=None, update=None, desc=""):
    members = list(BASE["members"])
    params = copy.deepcopy(BASE["member_params"])
    for name, p in (add or {}).items():
        members.append(name)
        params[name] = p
    for name, p in (update or {}).items():
        params[name] = {**params[name], **p}
    return {"members": members, "member_params": params, "description": desc}


CANDIDATES = {
    "C0_reference": variant(desc="v1.2 unchanged: checks that the folds reproduce the "
                                 "recorded v1.2 scores (not a candidate)"),
    "C1_svm": variant(add={"svc": {"model": "svc_rbf", "C": 30, "gamma": 0.1}},
                      desc="v1.2 + calibrated RBF SVM (C=30, gamma=0.1) as a fifth member"),
    "C2_rf": variant(add={"rf": {"model": "random_forest", "n": 500, "leaf": 2, "mf": 1.0}},
                     desc="v1.2 + random forest (min leaf 2, all features) as a fifth member"),
    "C3_et_lvol": variant(update={"extra_trees": {"cols": LVOL_VIEW}},
                          desc="v1.2 with log-volume added to the extra-trees view (as v0.6)"),
    "C4_gb_interactions": variant(update={"grad_boost": {"cols": INTERACT_VIEW}},
                                  desc="v1.2 with carat x colour and carat x clarity "
                                       "interactions in the gradient-boosting view"),
    "C5_mono_leaves31": variant(update={"mono": {"leaves": 31}},
                                desc="v1.2 with a higher-capacity monotone member (31 leaves)"),
}


def make(cand):
    pipe = MODEL_CONFIG["pipeline"]
    est = build_model("soft_vote", n_jobs=1, members=cand["members"],
                      member_params=cand["member_params"], weights=None)
    return DiamondTierClassifier(est, cat_strategy=pipe["categorical_strategy"],
                                 repair=pipe["repair_inconsistent_measurements"],
                                 numeric_strategy=pipe["numeric_strategy"])


def reference_scores():
    train = pd.read_csv(EXPERIMENTS_ROOT / MODEL_NAME / "cv_scores.csv")["macro_f1"].to_numpy()
    comp = sorted((EXPERIMENTS_ROOT / "comparisons").glob("*_v1.0_vs_v1.2"))[-1]
    s = pd.read_csv(comp / "scores.csv")
    allrows = s[s.setting == "all_labelled_cv"]["v1.2"].to_numpy()
    dev = json.loads((EXPERIMENTS_ROOT / MODEL_NAME / "development_metrics.json")
                     .read_text(encoding="utf-8"))["development"]["macro_f1"]
    return train, allrows, dev, comp.name


def main():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    tr, ytr = load_labeled_data(TRAIN_CSV)
    dv, ydv = load_labeled_data(DEV_CSV)
    X_all, y_all = pd.concat([tr, dv], ignore_index=True), np.r_[ytr, ydv]
    ref_train, ref_all, ref_dev, comp_name = reference_scores()
    se_all = ref_all.std(ddof=1) / np.sqrt(len(ref_all))
    cv = dict(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, seed=SEED, n_jobs=15)

    rows, folds = [], []
    for cid, cand in CANDIDATES.items():
        s_tr, _ = repeated_cv(make(cand), tr, ytr, **cv)
        s_all, _ = repeated_cv(make(cand), X_all, y_all, **cv)
        p = make(cand).fit(tr, ytr).predict_proba(dv).argmax(1)
        dev_f1 = f1_score(ydv, p, average="macro")
        gain = s_all.mean() - ref_all.mean()
        p_all = ttest_rel(s_all, ref_all).pvalue
        adopt = bool(cid != "C0_reference" and gain > se_all and p_all < 0.05
                     and dev_f1 >= ref_dev)
        rows.append({"candidate": cid, "description": cand["description"],
                     "cv_train": s_tr.mean(), "gain_train": s_tr.mean() - ref_train.mean(),
                     "p_train": ttest_rel(s_tr, ref_train).pvalue,
                     "cv_all": s_all.mean(), "gain_all": gain, "p_all": p_all,
                     "folds_better_all": int((s_all > ref_all).sum()),
                     "dev_macro_f1": dev_f1, "dev_accuracy": accuracy_score(ydv, p),
                     "adopt": adopt})
        folds += [{"candidate": cid, "setting": st, "fold": i + 1, "score": v}
                  for st, arr in (("train_cv", s_tr), ("all_labelled_cv", s_all))
                  for i, v in enumerate(arr)]
        r = rows[-1]
        print(f"{cid:20s} train {r['cv_train']:.4f} ({r['gain_train']:+.4f}, p={r['p_train']:.3f}) "
              f"| all {r['cv_all']:.4f} ({gain:+.4f}, p={p_all:.3f}, "
              f"{r['folds_better_all']}/15) | dev {dev_f1:.4f} -> "
              f"{'ADOPT' if adopt else 'keep v1.2'}", flush=True)

    out = EXPERIMENTS_ROOT / "candidate_search" / run_id
    out.mkdir(parents=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    manifest = {"run_id": run_id, "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "reference": {"version": MODEL_NAME, "cv_train": float(ref_train.mean()),
                              "cv_all": float(ref_all.mean()), "one_se_all": float(se_all),
                              "dev_macro_f1": float(ref_dev), "all_rows_comparison": comp_name},
                "rule": "gain on all 7,200 rows > 1 SE of v1.2 and paired p < 0.05 and "
                        "development Macro-F1 not lower than v1.2",
                "candidates": {k: {kk: vv for kk, vv in v.items()} for k, v in CANDIDATES.items()},
                **build_metadata({"train.csv": TRAIN_CSV, "development.csv": DEV_CSV})}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(EXPERIMENTS_ROOT.parent)}")


if __name__ == "__main__":
    main()
