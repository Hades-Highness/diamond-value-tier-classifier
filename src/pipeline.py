"""Build the model selected by the active version in configs/config.py."""
from __future__ import annotations

from configs.config import MODEL_CONFIG
from .models import DiamondTierClassifier, build_model


def make_model(
    *,
    cat_strategy: str | None = None,
    repair: bool | None = None,
    numeric_strategy: str | None = None,
) -> DiamondTierClassifier:
    """Create an unfitted end-to-end classifier from the active model config."""
    pipeline_config = MODEL_CONFIG["pipeline"]
    ensemble_config = MODEL_CONFIG["ensemble"]
    estimator = build_model(
        ensemble_config["type"],
        n_jobs=1,
        members=ensemble_config["members"],
        member_params=ensemble_config["member_params"],
        weights=ensemble_config["weights"],
    )
    return DiamondTierClassifier(
        estimator,
        cat_strategy=cat_strategy or pipeline_config["categorical_strategy"],
        repair=(
            pipeline_config["repair_inconsistent_measurements"]
            if repair is None
            else repair
        ),
        numeric_strategy=numeric_strategy or pipeline_config["numeric_strategy"],
    )
