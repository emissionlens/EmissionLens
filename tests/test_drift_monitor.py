"""Tests for bounded model-specific drift monitoring."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from common.config import FEATURES
from ml.drift import build_reference_profile
from ml.drift_monitor import DriftMonitor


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
        dvc_hash="training-hash",
    )


@pytest.fixture
def monitor(profile):
    return DriftMonitor("1", profile)


def feed_normal(monitor, training, count):
    records = training.to_dict("records")

    result = None

    for index in range(count):
        result = monitor.observe(
            records[index % len(records)],
            model_version="1",
        )

    return result


def feed_shifted(monitor, training, count):
    records = training.to_dict("records")

    result = None

    for index in range(count):
        observation = dict(
            records[index % len(records)]
        )

        observation["AT"] = 200.0

        result = monitor.observe(
            observation,
            model_version="1",
        )

    return result


def test_waits_for_full_window(monitor, training):
    result = feed_normal(
        monitor,
        training,
        499,
    )

    assert result is None

    state = monitor.snapshot()

    assert state["observations_seen"] == 499
    assert state["window_count"] == 499
    assert not state["ready"]
    assert state["features"] is None
    assert state["last_calculated_at"] is None


def test_first_calculation_at_500(monitor, training):
    result = feed_normal(
        monitor,
        training,
        500,
    )

    assert result["ready"]
    assert result["window_count"] == 500
    assert result["last_calculated_at"] == 500

    for feature in FEATURES:
        assert result["features"][feature][
            "total_variation"
        ] == pytest.approx(0)

        assert not result["features"][feature][
            "flagged"
        ]


def test_recalculates_every_100(monitor, training):
    feed_normal(
        monitor,
        training,
        500,
    )

    result = feed_shifted(
        monitor,
        training,
        99,
    )

    assert result is None

    state = monitor.snapshot()

    assert state["observations_seen"] == 599
    assert state["last_calculated_at"] == 500

    observation = training.iloc[99].to_dict()
    observation["AT"] = 200.0

    updated = monitor.observe(
        observation,
        model_version="1",
    )

    assert updated["observations_seen"] == 600
    assert updated["last_calculated_at"] == 600

    assert updated["features"]["AT"][
        "total_variation"
    ] == pytest.approx(0.20)

    assert updated["features"]["AT"]["flagged"]


def test_window_remains_bounded(monitor, training):
    feed_normal(
        monitor,
        training,
        500,
    )

    result = feed_shifted(
        monitor,
        training,
        500,
    )

    assert result["observations_seen"] == 1000
    assert result["window_count"] == 500

    assert result["features"]["AT"][
        "total_variation"
    ] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "next_version",
    ["1", "2"],
)
def test_new_activation_starts_empty(
    monitor,
    training,
    profile,
    next_version,
):
    feed_normal(
        monitor,
        training,
        500,
    )

    replacement = DriftMonitor(
        next_version,
        profile,
    )

    state = replacement.snapshot()

    assert state["model_version"] == next_version
    assert state["observations_seen"] == 0
    assert state["window_count"] == 0
    assert not state["ready"]

    assert monitor.snapshot()["ready"]


def test_wrong_model_version_is_rejected(
    monitor,
    training,
):
    with pytest.raises(
        ValueError,
        match="model version mismatch",
    ):
        monitor.observe(
            training.iloc[0].to_dict(),
            model_version="2",
        )

    assert monitor.snapshot()[
        "observations_seen"
    ] == 0


@pytest.mark.parametrize(
    "value",
    [None, np.nan, np.inf, True, "invalid"],
)
def test_invalid_observation_is_rejected(
    monitor,
    training,
    value,
):
    observation = training.iloc[0].to_dict()

    if value is None:
        del observation["AT"]
    else:
        observation["AT"] = value

    with pytest.raises(ValueError):
        monitor.observe(
            observation,
            model_version="1",
        )

    assert monitor.snapshot()[
        "observations_seen"
    ] == 0


def test_snapshot_cannot_modify_monitor(
    monitor,
    training,
):
    result = feed_normal(
        monitor,
        training,
        500,
    )

    result["features"]["AT"][
        "total_variation"
    ] = 1.0

    state = monitor.snapshot()

    assert state["features"]["AT"][
        "total_variation"
    ] == pytest.approx(0)


def test_reference_profile_is_copied(
    training,
    profile,
):
    monitor = DriftMonitor(
        "1",
        profile,
    )

    profile["features"]["AT"][
        "probabilities"
    ][0] = -1

    result = feed_normal(
        monitor,
        training,
        500,
    )

    assert result["ready"]

    assert result["features"]["AT"][
        "total_variation"
    ] == pytest.approx(0)


def test_invalid_reference_is_rejected(profile):
    profile["schema_version"] = 999

    with pytest.raises(
        ValueError,
        match="Unsupported profile schema",
    ):
        DriftMonitor("1", profile)


def test_concurrent_observations_are_counted(
    monitor,
    training,
):
    observation = training.iloc[0].to_dict()

    def record(index):
        return monitor.observe(
            observation,
            model_version="1",
        )

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:
        list(
            executor.map(
                record,
                range(600),
            )
        )

    state = monitor.snapshot()

    assert state["observations_seen"] == 600
    assert state["window_count"] == 500
    assert state["last_calculated_at"] == 600
    assert state["ready"]