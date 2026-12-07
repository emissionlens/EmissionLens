"""Official initial baseline training entry point."""

import argparse
import json
import os
from pathlib import Path

import mlflow
import yaml
from git import Repo
from mlflow import MlflowClient

from ml.data import file_hash
from ml.provenance import REVISION_DIR
from ml.tracking import track_training
from ml.train import load_release


def get_git_sha():
    """Return the exact committed source-code revision."""

    root = Path(__file__).resolve().parents[1]
    repo = Repo(root)

    if repo.is_dirty(untracked_files=True):
        raise RuntimeError(
            "Commit your changes before official training."
        )

    return repo.head.commit.hexsha


def get_dvc_hash(path):
    """Verify the dataset hash against its DVC pointer."""

    pointer = path.with_suffix(".csv.dvc")

    with pointer.open(encoding="utf-8") as file:
        metadata = yaml.safe_load(file)

    expected = metadata["outs"][0]["md5"]
    actual = file_hash(path)

    if actual != expected:
        raise ValueError(f"DVC hash mismatch: {path}")

    return expected


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-version",
        required=True,
        choices=["v1"],
    )

    args = parser.parse_args()
    dataset_version = args.dataset_version

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", ""
    )

    if not tracking_uri.startswith("https://"):
        raise RuntimeError(
            "Configure the shared HTTPS MLflow tracking URI first."
        )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    # Verify access to the shared server.
    MlflowClient().search_experiments()

    git_sha = get_git_sha()

    train_path = REVISION_DIR / f"{dataset_version}.csv"
    eval_path = REVISION_DIR / "eval_2015.csv"

    dvc_hash = get_dvc_hash(train_path)
    eval_dvc_hash = get_dvc_hash(eval_path)

    train, evaluation = load_release(dataset_version)

    result = track_training(
        train,
        evaluation,
        dataset_version=dataset_version,
        git_sha=git_sha,
        dvc_hash=dvc_hash,
        eval_dvc_hash=eval_dvc_hash,
    )

    print("\nOFFICIAL BASELINE RESULTS")
    print(json.dumps(result, indent=4))

    if not result["approved"]:
        raise SystemExit(
            "Baseline rejected by the frozen quality gate."
        )


if __name__ == "__main__":
    main()