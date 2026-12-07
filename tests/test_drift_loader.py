"""Tests for model-specific drift reference loading."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from common.config import FEATURES
from ml.drift import build_model_reference_profile
from ml.drift_loader import load_reference_profile


@pytest.fixture
def setup_loader(tmp_path):
    client = MagicMock()

    model_version = SimpleNamespace(
        version="1",
        status="READY",
        run_id="training-run",
        tags={
            "approval_status": "approved",
            "source_run_id": "training-run",
            "dataset_version": "v1",
        },
    )

    run = SimpleNamespace(
        info=SimpleNamespace(
            status="FINISHED"
        ),
        data=SimpleNamespace(
            params={
                "dataset_version": "v1",
                "dvc_hash": "training-hash",
                "git_sha": "training-commit",
                "training_rows": "100",
            }
        ),
    )

    client.get_run.return_value = run

    training = pd.DataFrame({
        feature: np.linspace(0, 100, 100)
        for feature in FEATURES
    })

    profile = build_model_reference_profile(
        training,
        dataset_version="v1",
        dvc_hash="training-hash",
        source_run_id="training-run",
        training_git_sha="training-commit",
        profile_git_sha="profile-commit",
    )

    path = tmp_path / "reference_profile.json"

    client.download_artifacts.return_value = (
        str(path)
    )

    return SimpleNamespace(
        client=client,
        model_version=model_version,
        run=run,
        profile=profile,
        path=path,
    )


def load_profile(setup):
    setup.path.write_text(
        json.dumps(setup.profile),
        encoding="utf-8",
    )

    return load_reference_profile(
        setup.client,
        setup.model_version,
    )


def test_valid_reference_is_loaded(setup_loader):
    profile = load_profile(setup_loader)

    assert profile == setup_loader.profile

    args = (
        setup_loader.client
        .download_artifacts.call_args.args
    )

    assert args[0] == "training-run"
    assert args[1] == "reference_profile.json"


def test_unapproved_model_is_rejected(setup_loader):
    setup_loader.model_version.tags[
        "approval_status"
    ] = "rejected"

    with pytest.raises(
        RuntimeError,
        match="not approved",
    ):
        load_profile(setup_loader)

    setup_loader.client.download_artifacts.assert_not_called()


def test_registry_source_mismatch(setup_loader):
    setup_loader.model_version.tags[
        "source_run_id"
    ] = "different-run"

    with pytest.raises(
        RuntimeError,
        match="Registry source run mismatch",
    ):
        load_profile(setup_loader)


def test_unfinished_training_run(setup_loader):
    setup_loader.run.info.status = "FAILED"

    with pytest.raises(
        RuntimeError,
        match="not finished",
    ):
        load_profile(setup_loader)


@pytest.mark.parametrize(
    ("field", "incorrect_value"),
    [
        ("source_run_id", "wrong-run"),
        ("dataset_version", "v2"),
        ("dvc_hash", "wrong-hash"),
        ("training_git_sha", "wrong-commit"),
        ("training_rows", 99),
    ],
)
def test_reference_lineage_mismatch(
    setup_loader,
    field,
    incorrect_value,
):
    setup_loader.profile[field] = (
        incorrect_value
    )

    with pytest.raises(
        RuntimeError,
        match="Reference lineage mismatch",
    ):
        load_profile(setup_loader)


def test_corrupted_distribution_is_rejected(
    setup_loader,
):
    setup_loader.profile["features"]["AT"][
        "probabilities"
    ][0] = -1

    with pytest.raises(
        ValueError,
        match="Invalid reference probabilities",
    ):
        load_profile(setup_loader)


def test_invalid_schema_is_rejected(setup_loader):
    setup_loader.profile["schema_version"] = 999

    with pytest.raises(
        ValueError,
        match="Unsupported profile schema",
    ):
        load_profile(setup_loader)


def test_missing_artifact_is_reported(setup_loader):
    setup_loader.client.download_artifacts.side_effect = (
        FileNotFoundError("Reference unavailable")
    )

    with pytest.raises(FileNotFoundError):
        load_profile(setup_loader)