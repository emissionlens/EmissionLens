
"""Verify that invalid inputs are rejected before model inference."""

# assert_rejected(): Checks rejection without calling the model.
# test_missing_field(): Checks required measurements.
# test_wrong_type(): Checks invalid measurement types.
# test_invalid_input(): Checks the invalid input fixture.
# test_out_of_range(): Checks measurement limits.
# test_nonfinite_input(): Checks nonfinite measurements.
# test_unexpected_field(): Checks rejection of extra fields.

import json

import pytest

from common.config import FEATURES, RANGES


def assert_rejected(response, controlled_model):
    assert response.status_code == 422
    assert "prediction_id" not in response.json()
    assert "co_mg_m3" not in response.json()
    assert len(controlled_model.calls) == 0


@pytest.mark.parametrize("feature", FEATURES)
def test_missing_field(
    app_client, valid_input, controlled_model, feature
):
    del valid_input[feature]

    response = app_client.post("/predict", json=valid_input)

    assert_rejected(response, controlled_model)


@pytest.mark.parametrize("value", ["hello", "20", None, True, []])
def test_wrong_type(
    app_client, valid_input, controlled_model, value
):
    valid_input["AT"] = value

    response = app_client.post("/predict", json=valid_input)

    assert_rejected(response, controlled_model)


def test_invalid_input(app_client, invalid_input, controlled_model):
    response = app_client.post("/predict", json=invalid_input)

    assert_rejected(response, controlled_model)


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("boundary", ["below", "above"])
def test_out_of_range(
    app_client, valid_input, controlled_model, feature, boundary
):
    minimum, maximum = RANGES[feature]

    valid_input[feature] = (
        minimum - 1 if boundary == "below" else maximum + 1
    )

    response = app_client.post("/predict", json=valid_input)

    assert_rejected(response, controlled_model)


@pytest.mark.parametrize("value", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_nonfinite_input(
    app_client, valid_input, controlled_model, value
):
    valid_input["AT"] = value

    response = app_client.post(
        "/predict",
        content=json.dumps(valid_input),
        headers={"Content-Type": "application/json"},
    )

    assert_rejected(response, controlled_model)


def test_unexpected_field(
    app_client, valid_input, controlled_model
):
    valid_input["unknown_feature"] = 10

    response = app_client.post("/predict", json=valid_input)

    assert_rejected(response, controlled_model)
