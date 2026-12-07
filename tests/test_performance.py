"""Tests for version-aware performance monitoring."""

import json

import pytest

from ml.performance import summarize_performance


@pytest.fixture
def predictions():
    return [
        {
            "prediction_id": "p1",
            "model_version": "1",
            "predicted_co": 3.0,
        },
        {
            "prediction_id": "p2",
            "model_version": "1",
            "predicted_co": 5.0,
        },
        {
            "prediction_id": "p3",
            "model_version": "2",
            "predicted_co": 4.0,
        },
    ]


@pytest.fixture
def labels():
    return [
        {
            "prediction_id": "p1",
            "actual_co": 2.0,
        },
        {
            "prediction_id": "p2",
            "actual_co": 3.0,
        },
        {
            "prediction_id": "p3",
            "actual_co": 4.5,
        },
    ]


def test_predictions_match_labels(
    predictions,
    labels,
):
    result = summarize_performance(
        predictions,
        labels,
    )

    assert result["prediction_count"] == 3
    assert result["label_count"] == 3
    assert result["matched_count"] == 3
    assert result["unmatched_predictions"] == 0
    assert result["unmatched_labels"] == 0


def test_metrics_are_separated_by_model_version(
    predictions,
    labels,
):
    result = summarize_performance(
        predictions,
        labels,
    )

    v1 = result["versions"]["1"]
    v2 = result["versions"]["2"]

    assert v1["matched_count"] == 2
    assert v1["rmse"] == pytest.approx(2.5 ** 0.5)
    assert v1["mae"] == pytest.approx(1.5)

    assert v2["matched_count"] == 1
    assert v2["rmse"] == pytest.approx(0.5)
    assert v2["mae"] == pytest.approx(0.5)


def test_delayed_labels_are_supported(
    predictions,
    labels,
):
    result = summarize_performance(
        predictions,
        labels[:2],
    )

    assert result["matched_count"] == 2
    assert result["unmatched_predictions"] == 1

    v2 = result["versions"]["2"]

    assert v2["pending_labels"] == 1
    assert v2["matched_count"] == 0
    assert v2["rmse"] is None
    assert v2["mae"] is None


def test_label_order_does_not_matter(
    predictions,
    labels,
):
    normal = summarize_performance(
        predictions,
        labels,
    )

    reversed_labels = summarize_performance(
        predictions,
        list(reversed(labels)),
    )

    assert normal == reversed_labels


def test_unknown_label_is_reported(
    predictions,
    labels,
):
    labels.append({
        "prediction_id": "unknown",
        "actual_co": 1.0,
    })

    result = summarize_performance(
        predictions,
        labels,
    )

    assert result["matched_count"] == 3
    assert result["unmatched_labels"] == 1


def test_duplicate_prediction_is_rejected(
    predictions,
    labels,
):
    predictions.append(
        dict(predictions[0])
    )

    with pytest.raises(
        ValueError,
        match="Duplicate prediction ID",
    ):
        summarize_performance(
            predictions,
            labels,
        )


def test_duplicate_label_is_rejected(
    predictions,
    labels,
):
    labels.append(
        dict(labels[0])
    )

    with pytest.raises(
        ValueError,
        match="Duplicate label ID",
    ):
        summarize_performance(
            predictions,
            labels,
        )


def test_missing_prediction_id_is_rejected(
    predictions,
    labels,
):
    del predictions[0]["prediction_id"]

    with pytest.raises(
        ValueError,
        match="Missing prediction ID",
    ):
        summarize_performance(
            predictions,
            labels,
        )


@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        float("nan"),
        float("inf"),
        True,
        "invalid",
    ],
)
def test_invalid_prediction_values(
    predictions,
    labels,
    value,
):
    predictions[0]["predicted_co"] = value

    with pytest.raises(
        ValueError,
        match="Invalid CO value",
    ):
        summarize_performance(
            predictions,
            labels,
        )


@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        float("nan"),
        float("inf"),
        True,
        "invalid",
    ],
)
def test_invalid_ground_truth_values(
    predictions,
    labels,
    value,
):
    labels[0]["actual_co"] = value

    with pytest.raises(
        ValueError,
        match="Invalid CO value",
    ):
        summarize_performance(
            predictions,
            labels,
        )


@pytest.mark.parametrize(
    "model_version",
    ["champion", "0", "-1", ""],
)
def test_invalid_model_version(
    predictions,
    labels,
    model_version,
):
    predictions[0]["model_version"] = (
        model_version
    )

    with pytest.raises(
        ValueError,
        match="Invalid model version",
    ):
        summarize_performance(
            predictions,
            labels,
        )


def test_perfect_predictions_have_zero_error(
    predictions,
):
    labels = [
        {
            "prediction_id": record["prediction_id"],
            "actual_co": record["predicted_co"],
        }
        for record in predictions
    ]

    result = summarize_performance(
        predictions,
        labels,
    )

    for version in result["versions"].values():
        assert version["rmse"] == 0.0
        assert version["mae"] == 0.0


def test_empty_records_are_supported():
    result = summarize_performance([], [])

    assert result["prediction_count"] == 0
    assert result["matched_count"] == 0
    assert result["versions"] == {}


def test_no_labels_does_not_report_zero_error(
    predictions,
):
    result = summarize_performance(
        predictions,
        [],
    )

    assert result["matched_count"] == 0
    assert result["unmatched_predictions"] == 3

    for version in result["versions"].values():
        assert version["rmse"] is None
        assert version["mae"] is None


def test_performance_result_is_json_compatible(
    predictions,
    labels,
):
    result = summarize_performance(
        predictions,
        labels,
    )

    restored = json.loads(
        json.dumps(
            result,
            allow_nan=False,
        )
    )

    assert restored == result