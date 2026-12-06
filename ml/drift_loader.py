"""Load monitoring profiles for approved concrete model versions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ml.drift import validate_reference_profile

PROFILE_ARTIFACT = "reference_profile.json"


def load_reference_profile(client, model_version):
    """Retrieve and validate the profile belonging to a model version.

    The caller supplies the concrete approved registry version,
    not a floating champion alias.
    """

    tags = model_version.tags

    if model_version.status != "READY":
        raise RuntimeError("Model version is not ready")

    if tags.get("approval_status") != "approved":
        raise RuntimeError("Model version is not approved")

    run_id = model_version.run_id

    if not run_id or tags.get("source_run_id") != run_id:
        raise RuntimeError("Registry source run mismatch")

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":
        raise RuntimeError("Training run is not finished")

    params = run.data.params

    dataset_version = params.get("dataset_version")

    if dataset_version not in {"v1", "v2"}:
        raise RuntimeError("Unsupported training dataset")

    if tags.get("dataset_version") != dataset_version:
        raise RuntimeError("Registry dataset version mismatch")

    dvc_hash = params.get("dvc_hash")
    training_git_sha = params.get("git_sha")

    if not dvc_hash or not training_git_sha:
        raise RuntimeError("Missing training identity")

    training_rows = int(
        params.get("training_rows", "0")
    )

    if training_rows < 1:
        raise RuntimeError("Invalid training row count")

    # Retrieve the exact profile associated with this model.
    with TemporaryDirectory() as directory:
        downloaded = client.download_artifacts(
            run_id,
            PROFILE_ARTIFACT,
            directory,
        )

        profile = json.loads(
            Path(downloaded).read_text(
                encoding="utf-8"
            )
        )

    if not isinstance(profile, dict):
        raise ValueError("Invalid reference profile")

    # Verify artifact identity against the original training run.
    expected = {
        "source_run_id": run_id,
        "dataset_version": dataset_version,
        "dvc_hash": dvc_hash,
        "training_git_sha": training_git_sha,
        "training_rows": training_rows,
    }

    for key, value in expected.items():
        if profile.get(key) != value:
            raise RuntimeError(
                f"Reference lineage mismatch: {key}"
            )

    profile_git_sha = profile.get(
        "profile_git_sha"
    )

    if (
        not isinstance(profile_git_sha, str)
        or not profile_git_sha.strip()
    ):
        raise RuntimeError("Missing profile Git SHA")

    # Validate feature order, threshold and distributions.
    validate_reference_profile(profile)

    return profile