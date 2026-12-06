
"""Test champion loading and application readiness using an offline registry."""
# Purpose of this file:
# - Verify that the application loads the approved champion
#   instead of the newest registered model.
# - Verify that the application becomes ready when model loading succeeds.
# - Verify that the application remains unavailable when:
#     1. The champion alias is missing.
#     2. The model artifact fails to download.
#     3. The startup prediction check fails.

# assert_unavailable(): Checks that an unavailable model cannot serve predictions.
# test_load_champion(): Verifies champion selection and successful readiness.
# test_missing_champion(): Checks failure when the champion alias is missing.
# test_failed_artifact_loading(): Checks failure when an artifact cannot load.
# test_failed_prediction_check(): Checks failure during startup inference.

import pytest
from fastapi.testclient import TestClient

from app import main


def assert_unavailable(client, valid_input, model):
    # The application is running, but it cannot serve predictions.
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    assert client.get("/model-info").status_code == 503

    calls_before = len(model.calls)

    response = client.post("/predict", json=valid_input)

    assert response.status_code == 503
    assert response.json()["detail"] == "Model unavailable"

    # No additional inference should occur.
    assert len(model.calls) == calls_before


def test_load_champion(simulated_registry, valid_input):
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200

        response = client.get("/ready")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ready",
            "model_version": "1",
        }

        response = client.get("/model-info")

        assert response.status_code == 200
        assert response.json() == {
            "source": "mlflow",
            "model_version": "1",
        }

        response = client.post("/predict", json=valid_input)

        assert response.status_code == 200
        assert response.json()["model_version"] == "1"
        assert response.json()["co_mg_m3"] == pytest.approx(2.5)

    # Verify that the champion alias was resolved.
    simulated_registry.client.get_model_version_by_alias.assert_called_once_with(
        "EmissionLens-CO",
        "champion",
    )

    # Verify that only version 1 was downloaded.
    simulated_registry.artifact_loader.assert_called_once_with(
        "models:/EmissionLens-CO/1"
    )

    # The newer candidate must not be used.
    assert len(simulated_registry.candidate_model.calls) == 0


def test_missing_champion(simulated_registry, valid_input):
    simulated_registry.client.get_model_version_by_alias.side_effect = (
        RuntimeError("Champion alias missing")
    )

    with TestClient(main.app) as client:
        assert_unavailable(
            client, valid_input, simulated_registry.model
        )

    simulated_registry.artifact_loader.assert_not_called()


def test_failed_artifact_loading(simulated_registry, valid_input):
    simulated_registry.artifact_loader.side_effect = RuntimeError(
        "Artifact unavailable"
    )

    with TestClient(main.app) as client:
        assert_unavailable(
            client, valid_input, simulated_registry.model
        )


@pytest.mark.parametrize("prediction", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_failed_prediction_check(
    simulated_registry, valid_input, prediction
):
    simulated_registry.model.prediction = prediction

    with TestClient(main.app) as client:
        assert_unavailable(
            client, valid_input, simulated_registry.model
        )

    assert len(simulated_registry.model.calls) > 0
