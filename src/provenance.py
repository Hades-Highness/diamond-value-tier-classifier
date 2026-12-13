"""Helpers for recording the inputs and software behind each model run."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

import joblib
import numpy
import pandas
import scipy
import sklearn

from configs.config import MODEL_CONFIG, MODEL_CONFIG_PATH, MODEL_NAME, ROOT, SEED


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        return None
    return result.stdout.strip()


def build_metadata(data_files: dict[str, Path]) -> dict:
    return {
        "model_version": MODEL_NAME,
        "git_revision": git_revision(),
        "seed": SEED,
        "model_config": MODEL_CONFIG,
        "model_config_sha256": sha256_file(MODEL_CONFIG_PATH),
        "data_sha256": {
            name: sha256_file(path) for name, path in data_files.items()
        },
        "software": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
