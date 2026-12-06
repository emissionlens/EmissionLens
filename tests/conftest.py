
"""Shared fixtures for deterministic and offline application testing."""

# valid_input(): Provides valid measurement inputs.
# invalid_input(): Provides an out-of-range measurement.
# controlled_model(): Provides a model with predictable output.
# app_client(): Provides a FastAPI client without remote model loading.
# simulated_registry(): Simulates MLflow versions and artifact loading
# while preserving the application's actual model-loading logic.

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from common.config import FEATURES, RANGES, SMOKE_INPUT


class ControlledModel:
    """Simulate a trained model with a deterministic prediction."""

    def __init__(self, prediction=2.5):
        self.prediction = prediction
        self.calls = []
        self.feature_names_in_ = list(FEATURES)

    def predict(self, frame):
        self.calls.append(frame.copy())

        return np.full(
            len(frame),
            self.prediction,
            dtype=float,
        )


@pytest.fixture
def valid_input():
    return SMOKE_INPUT.copy()


@pytest.fixture
def invalid_input(valid_input):
    sample = valid_input.copy()
    sample["AT"] = RANGES["AT"][1] + 1

    return sample


@pytest.fixture
def controlled_model():
    return ControlledModel()


@pytest.fixture
def app_client(monkeypatch, controlled_model):
    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "test-1", "synthetic"),
    )

    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def simulated_registry(monkeypatch, controlled_model):
    import mlflow

    from ml import registry

    # Prepare two registered model versions.
    versions = {
        version: SimpleNamespace(
            version=version,
            status="READY",
            run_id=f"run-{version}",
            tags={
                "approval_status": "approved",
                "source_run_id": f"run-{version}",
                "dataset_version": f"v{version}",
            },
        )
        for version in ("1", "2")
    }

    candidate_model = ControlledModel(prediction=7.0)

    # Simulate registry operations.
    client = MagicMock()

    client.get_model_version_by_alias.return_value = versions["1"]

    client.get_model_version.side_effect = (
        lambda name, version: versions[str(version)]
    )

    client.search_model_versions.return_value = [
        versions["2"],
        versions["1"],
    ]

    # Simulate downloading exact model artifacts.
    artifacts = {
        "models:/EmissionLens-CO/1": controlled_model,
        "models:/EmissionLens-CO/2": candidate_model,
    }

    artifact_loader = MagicMock(side_effect=artifacts.__getitem__)

    # Configure production-mode testing without real credentials.
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("MODEL_NAME", "EmissionLens-CO")
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI", "http://registry.invalid"
    )
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)

    # Replace external MLflow operations.
    monkeypatch.setattr(mlflow, "set_tracking_uri", MagicMock())
    monkeypatch.setattr(mlflow, "set_registry_uri", MagicMock())
    monkeypatch.setattr(mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(registry, "load_model", artifact_loader)

    return SimpleNamespace(
        client=client,
        versions=versions,
        artifact_loader=artifact_loader,
        model=controlled_model,
        candidate_model=candidate_model,
    )
