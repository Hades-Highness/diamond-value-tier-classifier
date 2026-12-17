"""Categorical imputation and deterministic feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier

from configs.config import CATEGORY_LEVELS, SEED


def _cat_inputs(data: pd.DataFrame) -> np.ndarray:
    """Predict grades from log carat, depth, table, and the x/y ratio."""
    return np.c_[
        np.log(data.carat),
        data.depth,
        data.table,
        np.log(data.x / data.y),
    ]


class CategoricalImputer(TransformerMixin, BaseEstimator):
    """Fit grade predictors used for imputation and probability marginalisation."""

    def __init__(self, strategy: str = "model", random_state: int = SEED):
        self.strategy = strategy
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        self.modes_ = {column: X[column].mode().iloc[0] for column in CATEGORY_LEVELS}
        self.models_ = {}
        if self.strategy == "none":
            return self

        inputs = _cat_inputs(X)
        for column in CATEGORY_LEVELS:
            observed = X[column].notna().to_numpy()
            model = RandomForestClassifier(
                n_estimators=150,
                min_samples_leaf=10,
                random_state=self.random_state,
                n_jobs=1,
            )
            model.fit(inputs[observed], X.loc[observed, column].to_numpy())
            self.models_[column] = model
        return self

    def proba(self, X: pd.DataFrame, column: str) -> pd.DataFrame:
        """Return probabilities in the configured category order."""
        model = self.models_[column]
        probabilities = model.predict_proba(_cat_inputs(X))
        result = pd.DataFrame(0.0, index=X.index, columns=CATEGORY_LEVELS[column])
        for index, label in enumerate(model.classes_):
            result[label] = probabilities[:, index]
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        if self.strategy == "none":
            return result
        for column in CATEGORY_LEVELS:
            missing = result[column].isna()
            if not missing.any():
                continue
            if self.strategy == "mode":
                result.loc[missing, column] = self.modes_[column]
            else:
                result.loc[missing, column] = self.proba(
                    result.loc[missing], column
                ).idxmax(axis=1)
        return result


def make_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create the model-ready feature frame from an imputed data frame."""
    features = pd.DataFrame(index=data.index)
    features["lcarat"] = np.log(data.carat)
    features["carat"] = data.carat
    for column, levels in CATEGORY_LEVELS.items():
        features[f"{column}_o"] = data[column].map(
            {level: index for index, level in enumerate(levels)}
        ).astype(float)
        features[column] = data[column].astype(object)
    features["depth"] = data.depth
    features["table"] = data.table
    features["depth_from_ideal"] = (data.depth - 61.5).abs()
    features["table_from_ideal"] = (data.table - 56.5).abs()
    features["x"], features["y"], features["z"] = data.x, data.y, data.z
    features["lvol"] = np.log(data.x * data.y * data.z)
    features["lxy"] = np.log(data.x / data.y)
    features["lcarat_x_color"] = features.lcarat * features.color_o
    features["lcarat_x_clarity"] = features.lcarat * features.clarity_o
    return features
