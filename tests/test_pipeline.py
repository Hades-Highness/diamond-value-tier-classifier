"""Fast self-checks of the key components (about 20 s).

Run from the project root:   python -m tests.test_pipeline
(also works with pytest if it is installed:  python -m pytest tests)
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from src.cleaning import canonical_header, load_csv, standardize
from configs.config import DEV_CSV, FEATURE_COLS, LABEL_TO_INT, TRAIN_CSV
from src.data import load_labeled_data
from src.features import make_features
from src.geometry import GeometryImputer
from src.ordinal import OrdinalLogisticRegression


def test_active_model_version_is_explicit():
    from configs.config import MODEL_CONFIG, MODEL_CONFIG_PATH, MODEL_NAME, MODEL_VERSION

    assert MODEL_VERSION == "1.2"
    assert MODEL_NAME == "model_v1.2"
    assert MODEL_CONFIG_PATH.is_file()
    assert MODEL_CONFIG["version"] == MODEL_VERSION


def test_model_version_can_be_selected_without_source_edits():
    env = os.environ.copy()
    env["DIAMOND_MODEL_VERSION"] = "0.3"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from configs.config import MODEL_CONFIG, MODEL_CONFIG_PATH, MODEL_VERSION; "
            "print(MODEL_VERSION, MODEL_CONFIG['version'], MODEL_CONFIG_PATH.name)",
        ],
        cwd=TRAIN_CSV.parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "0.3 0.3 model_v0.3.json"


def test_course_data_loads_with_expected_labels():
    train, y_train = load_labeled_data(TRAIN_CSV)
    development, y_development = load_labeled_data(DEV_CSV)

    assert len(train) == len(y_train) == 5400
    assert len(development) == len(y_development) == 1800
    assert set(np.unique(y_train)) == {0, 1, 2}
    assert set(np.unique(y_development)) == {0, 1, 2}


def test_ordinal_gradient_and_fit():
    """Analytic gradient equals finite differences; the model recovers an ordered latent."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    latent = X @ np.array([2.0, -1.0, 0.5, 0.0]) + rng.logistic(size=400)
    y = np.digitize(latent, [-1.0, 1.5])
    m = OrdinalLogisticRegression(alpha=1e-3)
    m.classes_, m.n_classes_ = np.unique(y), 3
    f = lambda p: m._nll_and_grad(p, X, y, np.ones(len(y)))[0]  # noqa: E731
    g = lambda p: m._nll_and_grad(p, X, y, np.ones(len(y)))[1]  # noqa: E731
    p0 = rng.normal(size=6)
    assert check_grad(f, g, p0) < 1e-4
    m.fit(X, y)
    assert m.thresholds_[0] < m.thresholds_[1]
    assert np.allclose(m.predict_proba(X).sum(axis=1), 1.0)
    # the true weights (2, -1, 0.5, 0) and cut-points (-1, 1.5) are recovered
    assert np.max(np.abs(m.coef_ - np.array([2.0, -1.0, 0.5, 0.0]))) < 0.3
    assert np.max(np.abs(m.thresholds_ - np.array([-1.0, 1.5]))) < 0.4


def test_messy_values_are_parsed():
    raw = pd.DataFrame({
        "Record ID": ["a", "b", "c", "d"],
        "Carat (ct)": ["0,52", "0.9 ct", "?", "-1"],
        "cut": ["very good", "Idael", "VG", ""],
        "Colour": ["g", "Color: D", "K", "NA"],
        "clarity": ["vs 1", "FL", "sil", "SI2"],
        "depth": ["61.8%", "0.62", "61", "61"],
        "table": ["57", "57", "57", "57"],
        "x": ["5.1", "0", "5.1", "5.1"], "y": ["5.1", "6.2", "5.1", "5.1"],
        "z": ["3.15", "3.8", "31.5", "3.15"],
    })
    d = standardize(raw)
    assert list(d.record_id) == ["a", "b", "c", "d"]
    assert d.carat.iloc[0] == 0.52 and d.carat.iloc[1] == 0.9
    assert np.isnan(d.carat.iloc[2]) and np.isnan(d.carat.iloc[3])      # '?' and negative
    assert list(d.cut.iloc[:3]) == ["Very Good", "Ideal", "Very Good"] and pd.isna(d.cut.iloc[3])
    assert list(d.color.iloc[:3]) == ["G", "D", "J"] and pd.isna(d.color.iloc[3])
    assert list(d.clarity) == ["VS1", "IF", "SI1", "SI2"]
    assert d.depth.iloc[0] == 61.8 and d.depth.iloc[1] == 62.0         # % sign, fraction
    assert np.isnan(d.x.iloc[1]) and np.isnan(d.z.iloc[2])              # 0 mm, 31.5 mm
    assert canonical_header(" Depth % ") == "depth"


def test_parity_check_finds_planted_errors():
    tr = load_csv(TRAIN_CSV)
    geo = GeometryImputer().fit(tr)
    clean = tr.dropna(subset=["carat", "x", "y", "z", "depth"]).head(300).reset_index(drop=True)
    bad = clean.copy()
    bad.loc[0, "carat"] *= 1.6          # wrong weight
    bad.loc[1, "z"] *= 1.25             # wrong height
    bad.loc[2, "depth"] += 6            # wrong depth %
    bad.loc[3, "x"] *= 1.3              # wrong length
    fixed, flags, _ = geo.transform(bad, return_flags=True)
    assert flags.loc[0, "carat"] and flags.loc[1, "z"] and flags.loc[2, "depth"]
    assert flags.loc[3, "x"]
    assert flags.iloc[4:].values.sum() <= 3                              # few false alarms
    assert abs(fixed.loc[0, "carat"] / clean.loc[0, "carat"] - 1) < 0.10  # value recovered


def test_end_to_end_prediction_format(tmp_path=None):
    """A small model trains and predicts one label per row, even for an empty row."""
    from src.models import DiamondTierClassifier, build_model
    tr = load_csv(TRAIN_CSV).sample(1500, random_state=0).reset_index(drop=True)
    y = tr.value_band.map(LABEL_TO_INT).to_numpy()
    clf = DiamondTierClassifier(build_model("ordinal_logit", knots=0, inter=False)).fit(tr, y)
    new = tr.head(5)[FEATURE_COLS].copy()
    new.loc[0, FEATURE_COLS] = np.nan                                    # nothing known
    new.loc[1, ["clarity", "color"]] = np.nan                            # grades missing
    p = clf.predict_proba(new)
    assert p.shape == (5, 3) and np.allclose(p.sum(axis=1), 1.0)
    assert set(clf.predict(new)) <= {0, 1, 2}


def test_cut_proportion_features_measure_distance_from_reference():
    from configs.config import CATEGORY_LEVELS

    data = pd.DataFrame(
        {
            "carat": [1.0],
            "cut": [CATEGORY_LEVELS["cut"][0]],
            "color": [CATEGORY_LEVELS["color"][0]],
            "clarity": [CATEGORY_LEVELS["clarity"][0]],
            "depth": [60.0],
            "table": [58.0],
            "x": [6.0],
            "y": [6.0],
            "z": [3.6],
        }
    )
    features = make_features(data)

    assert features.loc[0, "depth_from_ideal"] == 1.5
    assert features.loc[0, "table_from_ideal"] == 1.5


def test_specialists_handle_missing_grades_and_pairwise_classes():
    from src.models import DiamondTierClassifier, build_model

    raw = load_csv(TRAIN_CSV).sample(900, random_state=17).reset_index(drop=True)
    y = raw.value_band.map(LABEL_TO_INT).to_numpy()
    base = build_model("ordinal_logit", knots=0, inter=False)
    model = DiamondTierClassifier(
        base,
        missing_grade_estimator=build_model("ordinal_logit", knots=0, inter=False),
        boundary_estimator=build_model("grad_boost", n=30, depth=2),
        missing_grade_specialists=True,
        boundary_specialists=True,
        confidence_threshold=1.0,
    ).fit(raw, y)

    assert set(model.missing_grade_estimators_) == {"cut", "color", "clarity"}
    assert set(model.boundary_estimators_) == {(0, 1), (1, 2)}

    features = raw.head(5)[FEATURE_COLS].copy().reset_index(drop=True)
    features.loc[0, "clarity"] = np.nan
    features.loc[1, ["cut", "color"]] = np.nan
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (5, 3)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    complete = model.geo_.transform(features.iloc[[2]]).reset_index(drop=True)
    fair = complete.copy()
    ideal = complete.copy()
    fair["cut"], ideal["cut"] = "Fair", "Ideal"
    fair_probability = model._predict_with_estimator(
        fair, model.missing_grade_estimators_["cut"], ignored_category="cut"
    )
    ideal_probability = model._predict_with_estimator(
        ideal, model.missing_grade_estimators_["cut"], ignored_category="cut"
    )
    assert np.allclose(fair_probability, ideal_probability)


def test_stress_corruption_is_repeatable_and_keeps_targets():
    from src.stress_test import corrupt

    raw = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False).head(20)
    first = corrupt(raw, "missing", 1.0, np.random.default_rng(42))
    second = corrupt(raw, "missing", 1.0, np.random.default_rng(42))

    pd.testing.assert_frame_equal(first, second)
    assert first.value_band.equals(raw.value_band)
    assert first.record_id.equals(raw.record_id)
    assert all(first[column].isin(["", "NA", "?", "null", "-"]).all()
               for column in FEATURE_COLS)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("all tests passed")
