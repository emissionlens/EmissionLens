"""Publish training reference profiles with verified model lineage."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow import MlflowClient

from ml.drift import build_model_reference_profile
from ml.provenance import REVISION_DIR
from ml.registry import resolve_champion
from ml.train import load_release
from ml.train_baseline import get_dvc_hash, get_git_sha

PROFILE_ARTIFACT = "reference_profile.json"


def build_profile_for_run(
    client,
    run_id,
    *,
    dataset_version,
    git_sha,
):
    """Build a reference profile from the model's training release."""

    if dataset_version not in {"v1", "v2"}:
        raise ValueError("Unsupported dataset version")

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":
        raise RuntimeError("Source run is not finished")

    params = run.data.params

    if params.get("dataset_version") != dataset_version:
        raise RuntimeError("Training dataset version mismatch")

    training_git_sha = params.get("git_sha")

    if not training_git_sha:
        raise RuntimeError("Missing training Git SHA")

    train_path = REVISION_DIR / f"{dataset_version}.csv"
    dataset_hash = get_dvc_hash(train_path)

    if params.get("dvc_hash") != dataset_hash:
        raise RuntimeError("Training dataset hash mismatch")

    # Validate the release, but use only the training observations.
    training, _ = load_release(dataset_version)

    return build_model_reference_profile(
        training,
        dataset_version=dataset_version,
        dvc_hash=dataset_hash,
        source_run_id=run_id,
        training_git_sha=training_git_sha,
        profile_git_sha=git_sha,
    )


def publish_reference_profile(client, run_id, profile):
    """Upload a new profile and verify remote artifact retrieval."""

    if profile.get("source_run_id") != run_id:
        raise RuntimeError("Reference profile source run mismatch")

    existing = client.list_artifacts(run_id)

    if any(
        artifact.path == PROFILE_ARTIFACT
        for artifact in existing
    ):
        raise RuntimeError("Reference profile already exists")

    client.log_dict(
        run_id,
        profile,
        PROFILE_ARTIFACT,
    )

    with TemporaryDirectory() as directory:
        downloaded = client.download_artifacts(
            run_id,
            PROFILE_ARTIFACT,
            directory,
        )

        restored = json.loads(
            Path(downloaded).read_text(encoding="utf-8")
        )

    if restored != profile:
        raise RuntimeError("Downloaded reference profile mismatch")

    return restored


def main():
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", ""
    )

    if not tracking_uri.startswith("https://"):
        raise RuntimeError(
            "Configure the shared HTTPS MLflow URI"
        )

    git_sha = get_git_sha()

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    client = MlflowClient()
    champion = resolve_champion(client)

    dataset_version = champion.tags.get(
        "dataset_version"
    )

    profile = build_profile_for_run(
        client,
        champion.run_id,
        dataset_version=dataset_version,
        git_sha=git_sha,
    )

    verified = publish_reference_profile(
        client,
        champion.run_id,
        profile,
    )

    result = {
        "champion_version": str(champion.version),
        "source_run_id": champion.run_id,
        "dataset_version": verified["dataset_version"],
        "dvc_hash": verified["dvc_hash"],
        "training_rows": verified["training_rows"],
        "features": verified["feature_order"],
        "threshold": verified["threshold"],
        "artifact": PROFILE_ARTIFACT,
        "verified": True,
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()