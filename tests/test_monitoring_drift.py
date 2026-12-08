"""Verify application drift integration and failure isolation."""

from unittest.mock import MagicMock

import pandas as pd
from fastapi.testclient import TestClient

from app import main, monitoring_drift
from ml.drift import build_reference_profile


def make_profile(valid_input):
    """Create a controlled reference distribution."""

    return build_reference_profile(
        pd.DataFrame([valid_input] * 100),
        dataset_version="v1",
        dvc_hash="test-hash",
    )


def test_drift_uses_concrete_version(
    monkeypatch, valid_input
):
    import mlflow

    from ml import drift_loader

    client = MagicMock()

    registered = MagicMock()
    registered.version = "1"

    client.get_model_version.return_value = registered

    loader = MagicMock(
        return_value=make_profile(valid_input)
    )

    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://registry.invalid",
    )

    monkeypatch.setenv("MODEL_NAME", "EmissionLens-CO")

    monkeypatch.setattr(
        mlflow, "MlflowClient", lambda **kwargs: client
    )

    monkeypatch.setattr(
        drift_loader, "load_reference_profile", loader
    )

    monitoring_drift.load_model_profile("1")

    client.get_model_version.assert_called_once_with(
        "EmissionLens-CO", "1"
    )

    client.get_model_version_by_alias.assert_not_called()

    loader.assert_called_once_with(client, registered)


def test_drift_window_integration(
    monkeypatch, valid_input
):
    monkeypatch.setattr(
        monitoring_drift,
        "load_model_profile",
        lambda version: make_profile(valid_input),
    )

    state = monitoring_drift.ApplicationDrift("1")
    state.initialize()

    for _ in range(499):
        state.observe(valid_input, model_version="1")

    assert state.snapshot()["ready"] is False

    state.observe(valid_input, model_version="1")

    snapshot = state.snapshot()

    assert snapshot["ready"] is True
    assert snapshot["window_count"] == 500
    assert snapshot["observations_seen"] == 500

    assert snapshot["features"]["AT"]["total_variation"] == 0

    shifted = valid_input.copy()
    shifted["AT"] = 45.0

    for _ in range(100):
        state.observe(shifted, model_version="1")

    snapshot = state.snapshot()

    assert snapshot["observations_seen"] == 600
    assert snapshot["features"]["AT"]["flagged"] is True


def test_missing_profile_is_nonblocking(monkeypatch):
    def unavailable(version):
        raise RuntimeError("Profile unavailable")

    monkeypatch.setattr(
        monitoring_drift,
        "load_model_profile",
        unavailable,
    )

    state = monitoring_drift.ApplicationDrift("1")
    state.initialize()

    assert state.snapshot() is None


def test_synthetic_model_does_not_load_profile():
    assert monitoring_drift.start_drift_monitor(
        "test-1", "synthetic"
    ) is None


def test_model_activation_starts_new_monitor(
    monkeypatch, valid_input
):
    monkeypatch.setattr(
        monitoring_drift,
        "load_model_profile",
        lambda version: make_profile(valid_input),
    )

    original = monitoring_drift.ApplicationDrift("1")
    original.initialize()

    original.observe(
        valid_input, model_version="1"
    )

    replacement = monitoring_drift.ApplicationDrift("2")
    replacement.initialize()

    assert original.snapshot()["observations_seen"] == 1
    assert replacement.snapshot()["observations_seen"] == 0
    assert replacement.snapshot()["model_version"] == "2"


def test_only_successful_predictions_are_observed(
    monkeypatch, controlled_model, valid_input, invalid_input
):
    monitor = MagicMock()

    monkeypatch.setenv("MONITORING_ENABLED", "true")

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "1", "mlflow"),
    )

    monkeypatch.setattr(
        main,
        "start_drift_monitor",
        lambda *args: monitor,
    )

    with TestClient(main.app) as client:
        assert client.post(
            "/predict", json=valid_input
        ).status_code == 200

        assert client.post(
            "/predict", json=invalid_input
        ).status_code == 422

        controlled_model.prediction = float("nan")

        assert client.post(
            "/predict", json=valid_input
        ).status_code == 500

    monitor.observe.assert_called_once_with(
        valid_input, model_version="1"
    )


def test_drift_failure_does_not_block_prediction(
    monkeypatch, controlled_model, valid_input
):
    monitor = MagicMock()
    monitor.observe.side_effect = RuntimeError(
        "Monitoring failed"
    )

    monkeypatch.setenv("MONITORING_ENABLED", "true")

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "1", "mlflow"),
    )

    monkeypatch.setattr(
        main,
        "start_drift_monitor",
        lambda *args: monitor,
    )

    with TestClient(main.app) as client:
        assert client.get("/ready").status_code == 200

        response = client.post(
            "/predict", json=valid_input
        )

        assert response.status_code == 200
        assert response.json()["co_mg_m3"] == 2.5


def test_monitoring_disabled(
    monkeypatch, controlled_model
):
    starter = MagicMock()

    monkeypatch.delenv(
        "MONITORING_ENABLED", raising=False
    )

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "1", "mlflow"),
    )

    monkeypatch.setattr(
        main, "start_drift_monitor", starter
    )

    with TestClient(main.app) as client:
        assert client.get("/ready").status_code == 200
        assert main.app.state.drift_monitor is None

    starter.assert_not_called()
