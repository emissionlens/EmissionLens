"""Tests for reference profile lineage and publication."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from common.config import FEATURES
from ml import drift_reference as reference


@pytest.fixture
def setup_reference(monkeypatch):
    client = MagicMock()

    run = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(
            params={
                "dataset_version": "v1",
                "git_sha": "training-commit",
                "dvc_hash": "hash-v1",
            }
        ),
    )

    client.get_run.return_value = run
    client.list_artifacts.return_value = []

    training = pd.DataFrame({
        feature: np.linspace(0, 100, 100)
        for feature in FEATURES
    })

    hashes = MagicMock(return_value="hash-v1")

    release = MagicMock(
        return_value=(training, None)
    )

    monkeypatch.setattr(
        reference,
        "get_dvc_hash",
        hashes,
    )

    monkeypatch.setattr(
        reference,
        "load_release",
        release,
    )

    return SimpleNamespace(
        client=client,
        run=run,
        training=training,
        hashes=hashes,
        release=release,
    )


def build_profile(setup):
    return reference.build_profile_for_run(
        setup.client,
        "source-run",
        dataset_version="v1",
        git_sha="profile-commit",
    )


def test_profile_preserves_model_lineage(
    setup_reference,
):
    profile = build_profile(setup_reference)

    assert profile["source_run_id"] == "source-run"
    assert profile["dataset_version"] == "v1"
    assert profile["dvc_hash"] == "hash-v1"
    assert profile["training_git_sha"] == "training-commit"
    assert profile["profile_git_sha"] == "profile-commit"
    assert profile["training_rows"] == 100
    assert profile["feature_order"] == list(FEATURES)


def test_unfinished_run_is_rejected(setup_reference):
    setup_reference.run.info.status = "FAILED"

    with pytest.raises(
        RuntimeError,
        match="not finished",
    ):
        build_profile(setup_reference)

    setup_reference.release.assert_not_called()


def test_dataset_version_mismatch(setup_reference):
    setup_reference.run.data.params[
        "dataset_version"
    ] = "v2"

    with pytest.raises(
        RuntimeError,
        match="version mismatch",
    ):
        build_profile(setup_reference)

    setup_reference.release.assert_not_called()


def test_dataset_hash_mismatch(setup_reference):
    setup_reference.hashes.return_value = "wrong-hash"

    with pytest.raises(
        RuntimeError,
        match="hash mismatch",
    ):
        build_profile(setup_reference)

    setup_reference.release.assert_not_called()


def test_missing_training_git_sha(setup_reference):
    del setup_reference.run.data.params["git_sha"]

    with pytest.raises(
        RuntimeError,
        match="Missing training Git SHA",
    ):
        build_profile(setup_reference)


def test_unsupported_dataset_version(setup_reference):
    with pytest.raises(
        ValueError,
        match="Unsupported dataset",
    ):
        reference.build_profile_for_run(
            setup_reference.client,
            "source-run",
            dataset_version="v3",
            git_sha="profile-commit",
        )

    setup_reference.client.get_run.assert_not_called()


def test_existing_profile_is_not_overwritten(
    setup_reference,
):
    profile = build_profile(setup_reference)

    setup_reference.client.list_artifacts.return_value = [
        SimpleNamespace(
            path=reference.PROFILE_ARTIFACT
        )
    ]

    with pytest.raises(
        RuntimeError,
        match="already exists",
    ):
        reference.publish_reference_profile(
            setup_reference.client,
            "source-run",
            profile,
        )

    setup_reference.client.log_dict.assert_not_called()


def test_wrong_source_run_is_rejected(setup_reference):
    profile = build_profile(setup_reference)

    with pytest.raises(
        RuntimeError,
        match="source run mismatch",
    ):
        reference.publish_reference_profile(
            setup_reference.client,
            "different-run",
            profile,
        )

    setup_reference.client.log_dict.assert_not_called()


def test_profile_upload_and_retrieval(
    setup_reference,
    tmp_path,
):
    profile = build_profile(setup_reference)

    artifact = tmp_path / reference.PROFILE_ARTIFACT

    artifact.write_text(
        json.dumps(profile),
        encoding="utf-8",
    )

    setup_reference.client.download_artifacts.return_value = (
        str(artifact)
    )

    restored = reference.publish_reference_profile(
        setup_reference.client,
        "source-run",
        profile,
    )

    assert restored == profile

    setup_reference.client.log_dict.assert_called_once_with(
        "source-run",
        profile,
        reference.PROFILE_ARTIFACT,
    )


def test_corrupted_download_is_rejected(
    setup_reference,
    tmp_path,
):
    profile = build_profile(setup_reference)

    artifact = tmp_path / reference.PROFILE_ARTIFACT

    artifact.write_text(
        '{"invalid": true}',
        encoding="utf-8",
    )

    setup_reference.client.download_artifacts.return_value = (
        str(artifact)
    )

    with pytest.raises(
        RuntimeError,
        match="Downloaded reference profile mismatch",
    ):
        reference.publish_reference_profile(
            setup_reference.client,
            "source-run",
            profile,
        )