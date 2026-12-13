"""Evaluate one or more configured model versions and preserve dated run records.

Run all versions:
    python -m src.run_experiments

Run selected versions:
    python -m src.run_experiments --versions 0.4 0.5 1.0
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
VERSIONS = tuple(
    sorted(
        (path.stem[len("model_v") :] for path in CONFIG_DIR.glob("model_v*.json")),
        key=lambda version: tuple(int(part) for part in version.split(".")),
    )
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--versions",
        nargs="+",
        choices=VERSIONS,
        default=VERSIONS,
        help="Versions to evaluate; defaults to every configured version.",
    )
    args = parser.parse_args(argv)

    for version in args.versions:
        environment = os.environ.copy()
        environment["DIAMOND_MODEL_VERSION"] = version
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        print(f"Evaluating model_v{version} ({run_id})", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.evaluate",
                "--run-id",
                run_id,
            ],
            cwd=ROOT,
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    main()
