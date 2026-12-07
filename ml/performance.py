"""Version-aware model performance monitoring."""

from collections.abc import Mapping
from math import fsum, isfinite, sqrt
from numbers import Real


def _validate_record(record):
    """Require a mapping containing a prediction or label."""

    if not isinstance(record, Mapping):
        raise ValueError("Invalid monitoring record")


def _prediction_id(record):
    """Extract a valid prediction identity."""

    value = record.get("prediction_id")

    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing prediction ID")

    return value


def _model_version(record):
    """Require a concrete numeric registry version."""

    value = str(record.get("model_version", ""))

    if (
        not value.isascii()
        or not value.isdigit()
        or int(value) < 1
    ):
        raise ValueError("Invalid model version")

    return str(int(value))


def _co_value(record, field):
    """Validate a finite, nonnegative CO measurement."""

    value = record.get(field)

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Invalid CO value: {field}")

    return float(value)


def _index_predictions(predictions):
    """Index predictions and reject duplicate identities."""

    indexed = {}

    for record in predictions:
        _validate_record(record)

        prediction_id = _prediction_id(record)

        if prediction_id in indexed:
            raise ValueError("Duplicate prediction ID")

        indexed[prediction_id] = {
            "model_version": _model_version(record),
            "predicted_co": _co_value(
                record,
                "predicted_co",
            ),
        }

    return indexed


def _index_labels(labels):
    """Index actual CO measurements by prediction identity."""

    indexed = {}

    for record in labels:
        _validate_record(record)

        prediction_id = _prediction_id(record)

        if prediction_id in indexed:
            raise ValueError("Duplicate label ID")

        indexed[prediction_id] = _co_value(
            record,
            "actual_co",
        )

    return indexed


def _calculate_errors(errors):
    """Calculate RMSE and MAE for matched predictions."""

    if not errors:
        return {
            "rmse": None,
            "mae": None,
        }

    count = len(errors)
    scale = max(errors)

    if scale == 0:
        return {
            "rmse": 0.0,
            "mae": 0.0,
        }

    # Scale before squaring to reduce numerical overflow.
    rmse = scale * sqrt(
        fsum(
            (error / scale) ** 2
            for error in errors
        ) / count
    )

    mae = fsum(
        error / count
        for error in errors
    )

    return {
        "rmse": float(rmse),
        "mae": float(mae),
    }


def summarize_performance(predictions, labels):
    """Match predictions with labels and report metrics by version.

    Predictions:
        prediction_id, model_version, predicted_co

    Labels:
        prediction_id, actual_co

    Unmatched observations are reported separately.
    """

    indexed_predictions = _index_predictions(
        predictions
    )

    indexed_labels = _index_labels(labels)

    grouped = {}
    matched_count = 0

    for prediction_id, prediction in (
        indexed_predictions.items()
    ):
        version = prediction["model_version"]

        if version not in grouped:
            grouped[version] = {
                "prediction_count": 0,
                "errors": [],
            }

        group = grouped[version]
        group["prediction_count"] += 1

        if prediction_id not in indexed_labels:
            continue

        actual = indexed_labels[prediction_id]

        error = abs(
            prediction["predicted_co"] - actual
        )

        group["errors"].append(error)

        matched_count += 1

    versions = {}

    for version, group in grouped.items():
        errors = group["errors"]

        prediction_count = group[
            "prediction_count"
        ]

        label_count = len(errors)

        versions[version] = {
            "prediction_count": prediction_count,
            "matched_count": label_count,
            "pending_labels": (
                prediction_count - label_count
            ),
            **_calculate_errors(errors),
        }

    return {
        "prediction_count": len(indexed_predictions),
        "label_count": len(indexed_labels),
        "matched_count": matched_count,
        "unmatched_predictions": (
            len(indexed_predictions) - matched_count
        ),
        "unmatched_labels": (
            len(indexed_labels) - matched_count
        ),
        "versions": versions,
    }