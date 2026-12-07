"""Tests for reference profiles and drift detection."""

import json

import numpy as np
import pandas as pd
import pytest

from common.config import FEATURES
from ml.drift import (
    build_model_reference_profile,
    build_reference_profile,
    calculate_drift,
)


@pytest.fixture
def training():
    return pd.DataFrame({
        feature: np.linspace(0, 100, 100)
        for feature in FEATURES
    })


@pytest.fixture
def profile(training):
    return build_reference_profile(
        training,
        dataset_version="v1",
        dvc_hash="test-training-hash",
    )


def test_reference_contains_all_features(profile):
    assert profile["feature_order"] == list(FEATURES)
    assert set(profile["features"]) == set(FEATURES)
    assert profile["training_rows"] == 100


def test_reference_preserves_dataset_identity(profile):
    assert profile["dataset_version"] == "v1"
    assert profile["dvc_hash"] == "test-training-hash"


def test_probabilities_sum_to_one(profile):
    for reference in profile["features"].values():
        assert sum(
            reference["probabilities"]
        ) == pytest.approx(1.0)


def test_identical_distribution_has_zero_drift(
    training,
    profile,
):
    results = calculate_drift(profile, training)

    for result in results.values():
        assert result["total_variation"] == pytest.approx(0)
        assert not result["flagged"]


def test_shifted_feature_is_flagged(training, profile):
    shifted = training.copy()
    shifted["AT"] = 200.0

    results = calculate_drift(profile, shifted)

    assert results["AT"]["total_variation"] == pytest.approx(1)
    assert results["AT"]["flagged"]


def test_unaffected_features_remain_normal(training, profile):
    shifted = training.copy()
    shifted["AT"] = 200.0

    results = calculate_drift(profile, shifted)

    for feature in FEATURES:
        if feature != "AT":
            assert not results[feature]["flagged"]


def test_values_below_training_range(training, profile):
    shifted = training.copy()
    shifted["AP"] = -100.0

    results = calculate_drift(profile, shifted)

    assert results["AP"]["total_variation"] == pytest.approx(1)
    assert results["AP"]["flagged"]


def test_threshold_boundary(training, profile):
    shifted = training.copy()
    shifted.loc[:19, "AT"] = 200.0

    results = calculate_drift(profile, shifted)

    assert results["AT"]["total_variation"] == pytest.approx(0.2)
    assert results["AT"]["flagged"]


def test_below_threshold(training, profile):
    shifted = training.copy()
    shifted.loc[:9, "AT"] = 200.0

    results = calculate_drift(profile, shifted)

    assert results["AT"]["total_variation"] == pytest.approx(0.1)
    assert not results["AT"]["flagged"]


def test_constant_reference_feature(training):
    training["AT"] = 10.0

    profile = build_reference_profile(
        training,
        dataset_version="v1",
        dvc_hash="constant-feature-hash",
    )

    results = calculate_drift(profile, training)

    assert results["AT"]["total_variation"] == pytest.approx(0)

    shifted = training.copy()
    shifted["AT"] = 11.0

    results = calculate_drift(profile, shifted)

    assert results["AT"]["total_variation"] == pytest.approx(1)


def test_missing_feature_is_rejected(training, profile):
    invalid = training.drop(columns=["AT"])

    with pytest.raises(ValueError, match="Missing feature"):
        calculate_drift(profile, invalid)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_input_is_rejected(
    training,
    profile,
    value,
):
    training.loc[0, "AT"] = value

    with pytest.raises(ValueError, match="Nonfinite"):
        calculate_drift(profile, training)


def test_empty_observations_are_rejected(training, profile):
    with pytest.raises(ValueError, match="Empty"):
        calculate_drift(
            profile,
            training.iloc[:0],
        )


def test_profile_is_json_compatible(training, profile):
    serialized = json.dumps(
        profile,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert calculate_drift(
        restored,
        training,
    ) == calculate_drift(
        profile,
        training,
    )


def test_corrupted_reference_is_rejected(training, profile):
    profile["features"]["AT"]["probabilities"][0] = -1

    with pytest.raises(
        ValueError,
        match="Invalid reference probabilities",
    ):
        calculate_drift(profile, training)


def test_reference_uses_only_input_features(training):
    training["CO"] = 1.0
    training["NOX"] = 2.0
    training["year"] = 2011

    profile = build_reference_profile(
        training,
        dataset_version="v1",
        dvc_hash="test-hash",
    )

    assert set(profile["features"]) == set(FEATURES)

def test_model_reference_preserves_lineage(training):
    profile = build_model_reference_profile(
        training,
        dataset_version="v1",
        dvc_hash="training-hash",
        source_run_id="model-run",
        training_git_sha="training-commit",
        profile_git_sha="profile-commit",
    )

    assert profile["source_run_id"] == "model-run"
    assert profile["training_git_sha"] == "training-commit"
    assert profile["profile_git_sha"] == "profile-commit"
    assert profile["dvc_hash"] == "training-hash"
    assert profile["training_rows"] == 100

    results = calculate_drift(profile, training)

    for result in results.values():
        assert result["total_variation"] == pytest.approx(0)


@pytest.mark.parametrize(
    "missing",
    [
        "source_run_id",
        "training_git_sha",
        "profile_git_sha",
    ],
)
def test_missing_model_lineage_is_rejected(
    training,
    missing,
):
    identities = {
        "source_run_id": "model-run",
        "training_git_sha": "training-commit",
        "profile_git_sha": "profile-commit",
    }

    identities[missing] = ""

    with pytest.raises(
        ValueError,
        match="Missing profile identity",
    ):
        build_model_reference_profile(
            training,
            dataset_version="v1",
            dvc_hash="training-hash",
            **identities,
        )
