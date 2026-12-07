
"""Test successful predictions, boundary inputs and prediction errors."""

# test_valid_prediction(): Verifies the prediction and response format.
# test_boundary_prediction(): Verifies minimum and maximum inputs.
# test_negative_prediction(): Verifies that negative CO is clipped to zero.
# test_nonfinite_prediction(): Verifies rejection of invalid model outputs.

import math
from uuid import UUID

import pytest

from common.config import FEATURES, RANGES


def test_valid_prediction(app_client, valid_input, controlled_model):
    response = app_client.post("/predict", json=valid_input)

    assert response.status_code == 200

    result = response.json()

    assert set(result) == {
        "prediction_id",
        "co_mg_m3",
        "unit",
        "model_version",
    }

    assert result["co_mg_m3"] == pytest.approx(2.5)
    assert math.isfinite(result["co_mg_m3"])
    assert result["co_mg_m3"] >= 0
    assert result["unit"] == "mg/m\u00b3"
    assert result["model_version"] == "test-1"
    assert UUID(result["prediction_id"]).hex == result["prediction_id"]

    # Verify that the model received the correct measurements.
    assert len(controlled_model.calls) == 1

    frame = controlled_model.calls[0]

    assert list(frame.columns) == list(FEATURES)
    assert frame.iloc[0].to_dict() == valid_input


@pytest.mark.parametrize("boundary", [0, 1])
def test_boundary_prediction(app_client, boundary):
    sample = {
        feature: RANGES[feature][boundary]
        for feature in FEATURES
    }

    response = app_client.post("/predict", json=sample)

    assert response.status_code == 200
    assert response.json()["co_mg_m3"] == pytest.approx(2.5)


def test_negative_prediction(app_client, valid_input, controlled_model):
    controlled_model.prediction = -3.0

    response = app_client.post("/predict", json=valid_input)

    assert response.status_code == 200
    assert response.json()["co_mg_m3"] == 0.0


@pytest.mark.parametrize("prediction", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_nonfinite_prediction(
    app_client, valid_input, controlled_model, prediction
):
    controlled_model.prediction = prediction

    response = app_client.post("/predict", json=valid_input)

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed"
