"""Tests for the continuous training trigger policy."""

import pytest

from ml.retraining import decide_retraining


def test_new_dataset_triggers_retraining():
    decision = decide_retraining(
        dataset_hash="hash-v2",
        champion_dataset_hash="hash-v1",
        champion_rmse=1.55,
    )

    assert decision.required
    assert decision.reason == "new_dataset_version"


def test_degraded_champion_triggers_retraining():
    decision = decide_retraining(
        dataset_hash="hash-v1",
        champion_dataset_hash="hash-v1",
        champion_rmse=2.1,
    )

    assert decision.required
    assert decision.reason == "champion_performance_degraded"


@pytest.mark.parametrize("rmse", [0.0, 1.55, 2.0])
def test_acceptable_champion_is_retained(rmse):
    decision = decide_retraining(
        dataset_hash="hash-v1",
        champion_dataset_hash="hash-v1",
        champion_rmse=rmse,
    )

    assert not decision.required
    assert decision.reason == "champion_performance_acceptable"


@pytest.mark.parametrize(
    "rmse",
    [-1.0, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_champion_metrics_are_rejected(rmse):
    with pytest.raises(ValueError, match="Invalid champion RMSE"):
        decide_retraining(
            dataset_hash="hash-v2",
            champion_dataset_hash="hash-v1",
            champion_rmse=rmse,
        )


@pytest.mark.parametrize("dataset_hash", ["", " ", None])
def test_missing_dataset_identity_is_rejected(dataset_hash):
    with pytest.raises(ValueError, match="Dataset hash is missing"):
        decide_retraining(
            dataset_hash=dataset_hash,
            champion_dataset_hash="hash-v1",
            champion_rmse=1.55,
        )


@pytest.mark.parametrize("champion_hash", ["", " ", None])
def test_missing_champion_identity_is_rejected(champion_hash):
    with pytest.raises(
        ValueError,
        match="Champion dataset hash is missing",
    ):
        decide_retraining(
            dataset_hash="hash-v2",
            champion_dataset_hash=champion_hash,
            champion_rmse=1.55,
        )