"""Shared prediction and evaluation functions."""

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from common.config import FEATURES


def predict_co(model, frame):
    """Generate finite, nonnegative CO predictions."""

    predictions = np.asarray(
        model.predict(frame[FEATURES]),
        dtype=float,
    )

    if predictions.shape != (len(frame),):
        raise ValueError("Invalid prediction shape.")

    if not np.isfinite(predictions).all():
        raise ValueError("Model returned nonfinite predictions.")

    return np.maximum(predictions, 0.0)


def calculate_metrics(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError("Incompatible evaluation arrays.")

    if len(y_true) < 2:
        raise ValueError("Insufficient evaluation samples.")

    if not np.isfinite(y_true).all():
        raise ValueError("Invalid target values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Invalid predictions.")

    if (y_true < 0).any() or (y_pred < 0).any():
        raise ValueError("CO values cannot be negative.")

    metrics = {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred, force_finite=False)),
    }

    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Evaluation produced invalid metrics.")

    return metrics