"""Verify Prometheus metrics and optional monitoring behavior."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.monitoring_metrics import ApplicationMetrics
from common.config import FEATURES


@pytest.fixture
def monitored_client(monkeypatch, controlled_model):
    pytest.importorskip("prometheus_client")

    monkeypatch.setenv("MONITORING_ENABLED", "true")

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "test-1", "synthetic"),
    )

    with TestClient(main.app) as client:
        yield client


def test_prediction_metrics(monitored_client, valid_input):
    response = monitored_client.post(
        "/predict", json=valid_input
    )

    assert response.status_code == 200

    metrics = monitored_client.get("/metrics")

    assert metrics.status_code == 200
    assert "text/plain" in metrics.headers["Content-Type"]

    body = metrics.text

    assert 'predictions_total{model_version="test-1"} 1.0' in body
    assert 'model_info{model_version="test-1"} 1.0' in body
    assert "co_prediction_mg_m3_bucket" in body
    assert "http_request_duration_seconds_bucket" in body

    assert (
        'http_requests_total{method="POST",path="/predict",'
        'status="200"} 1.0'
    ) in body


def test_invalid_request_not_counted_as_prediction(
    monitored_client, invalid_input
):
    response = monitored_client.post(
        "/predict", json=invalid_input
    )

    assert response.status_code == 422

    body = monitored_client.get("/metrics").text

    assert (
        'http_requests_total{method="POST",path="/predict",'
        'status="422"} 1.0'
    ) in body

    assert 'predictions_total{model_version="test-1"}' not in body


def test_drift_metrics_unavailable():
    pytest.importorskip("prometheus_client")

    metrics = ApplicationMetrics("1", None)
    body = metrics.render()[0].decode()

    assert "drift_ready 0.0" in body
    assert "feature_drift{" not in body


def test_drift_metrics_available():
    pytest.importorskip("prometheus_client")

    monitor = MagicMock()

    monitor.snapshot.return_value = {
        "ready": True,
        "window_count": 500,
        "model_version": "1",
        "features": {
            feature: {
                "total_variation": 0.3,
                "flagged": True,
            }
            for feature in FEATURES
        },
    }

    metrics = ApplicationMetrics("1", monitor)

    body = metrics.render()[0].decode()

    assert "drift_ready 1.0" in body
    assert "drift_window_count 500.0" in body

    for feature in FEATURES:
        assert (
            f'feature_drift{{feature="{feature}",'
            'model_version="1"} 0.3'
        ) in body

    # Unavailable monitoring must not expose previous scores.
    monitor.snapshot.return_value = None

    body = metrics.render()[0].decode()

    assert "drift_ready 0.0" in body
    assert "feature_drift{" not in body


def test_metrics_failure_does_not_block_prediction(
    monkeypatch, controlled_model, valid_input
):
    metrics = MagicMock()

    metrics.record_prediction.side_effect = RuntimeError(
        "Metrics unavailable"
    )

    metrics.record_request.side_effect = RuntimeError(
        "Metrics unavailable"
    )

    monkeypatch.setenv("MONITORING_ENABLED", "true")

    monkeypatch.setattr(
        main, "create_metrics", lambda *args: metrics
    )

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "test-1", "synthetic"),
    )

    with TestClient(main.app) as client:
        assert client.get("/ready").status_code == 200

        response = client.post(
            "/predict", json=valid_input
        )

        assert response.status_code == 200
        assert response.json()["co_mg_m3"] == 2.5


def test_metrics_disabled(
    monkeypatch, controlled_model
):
    monkeypatch.delenv(
        "MONITORING_ENABLED", raising=False
    )

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "test-1", "synthetic"),
    )

    with TestClient(main.app) as client:
        assert client.get("/metrics").status_code == 404
        assert client.get("/ready").status_code == 200


def test_independent_metrics_registries():
    pytest.importorskip("prometheus_client")

    original = ApplicationMetrics("1", None)
    replacement = ApplicationMetrics("2", None)

    original.record_prediction("1", 2.5)

    body = replacement.render()[0].decode()

    assert 'model_info{model_version="2"} 1.0' in body
    assert 'model_info{model_version="1"}' not in body
    assert 'predictions_total{model_version="1"}' not in body
