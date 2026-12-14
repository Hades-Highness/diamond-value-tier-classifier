"""Paired comparison of two model versions on identical cross-validation folds.

Every version uses the same seed and RepeatedStratifiedKFold splits, so fold i of one
version is scored on exactly the same rows as fold i of another. This makes a paired
t-test on the 15 fold Macro-F1 values the appropriate check of a small difference.

    python -m src.compare_versions 1.0 1.2                  # train.csv: latest recorded CV
    python -m src.compare_versions 1.0 1.2 --all-labelled   # also 5x3 CV on train+development

The --all-labelled mode refits both versions inside 15 folds of the 7,200 labelled rows
(about 4 minutes per version). Results are written to
experiments/comparisons/<run_id>_v<A>_vs_v<B>/ (scores.csv and comparison.json).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def _train_cv_scores(version: str) -> np.ndarray:
    path = EXPERIMENTS / f"model_v{version}" / "cv_scores.csv"
    if not path.is_file():
        raise FileNotFoundError(f"No recorded CV for v{version}: run `python -m src.evaluate` "
                                f"with DIAMOND_MODEL_VERSION={version} first.")
    return pd.read_csv(path)["macro_f1"].to_numpy()


def _all_labelled_cv_scores(version: str) -> np.ndarray:
    """Run 5x3 CV on train + development for one version in a fresh process."""
    code = (
        "import json, numpy as np, pandas as pd\n"
        "from configs.config import TRAIN_CSV, DEV_CSV, CV_FOLDS, CV_REPEATS, SEED, CV_JOBS\n"
        "from src.data import load_labeled_data\n"
        "from src.evaluation import repeated_cv\n"
        "from src.pipeline import make_model\n"
        "tr, ytr = load_labeled_data(TRAIN_CSV); dv, ydv = load_labeled_data(DEV_CSV)\n"
        "X = pd.concat([tr, dv], ignore_index=True); y = np.r_[ytr, ydv]\n"
        "s, _ = repeated_cv(make_model(), X, y, n_splits=CV_FOLDS, n_repeats=CV_REPEATS,"
        " seed=SEED, n_jobs=CV_JOBS)\n"
        "print(json.dumps([float(v) for v in s]))\n"
    )
    env = {**os.environ, "DIAMOND_MODEL_VERSION": version, "PYTHONWARNINGS": "ignore"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True,
                         capture_output=True, text=True).stdout
    return np.array(json.loads(out.strip().splitlines()[-1]))


def _paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = b - a
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "mean_difference_b_minus_a": float(d.mean()),
            "one_se_of_a": float(a.std(ddof=1) / np.sqrt(len(a))),
            "folds_b_better": int((d > 0).sum()), "folds_equal": int((d == 0).sum()),
            "folds": int(len(d)), "paired_t_p": float(ttest_rel(b, a).pvalue)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version_a")
    parser.add_argument("version_b")
    parser.add_argument("--all-labelled", action="store_true",
                        help="also run 5x3 CV on train+development for both versions")
    args = parser.parse_args(argv)
    a, b = args.version_a, args.version_b

    result = {"version_a": f"model_v{a}", "version_b": f"model_v{b}",
              "evaluated_at_utc": datetime.now(timezone.utc).isoformat()}
    scores = {"train_cv": (_train_cv_scores(a), _train_cv_scores(b))}
    if args.all_labelled:
        print(f"5x3 CV on all labelled rows: v{a} ...", flush=True)
        sa = _all_labelled_cv_scores(a)
        print(f"5x3 CV on all labelled rows: v{b} ...", flush=True)
        scores["all_labelled_cv"] = (sa, _all_labelled_cv_scores(b))

    rows = []
    for name, (sa, sb) in scores.items():
        result[name] = _paired(sa, sb)
        r = result[name]
        print(f"{name:16s} v{a} {r['mean_a']:.6f}  v{b} {r['mean_b']:.6f}  "
              f"diff {r['mean_difference_b_minus_a']:+.6f} (1 SE {r['one_se_of_a']:.6f})  "
              f"v{b} better on {r['folds_b_better']}/{r['folds']} folds  "
              f"paired p = {r['paired_t_p']:.4f}")
        rows += [{"setting": name, "fold": i + 1, f"v{a}": x, f"v{b}": z}
                 for i, (x, z) in enumerate(zip(sa, sb))]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = EXPERIMENTS / "comparisons" / f"{run_id}_v{a}_vs_v{b}"
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
