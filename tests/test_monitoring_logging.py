"""Verify optional structured logging and request tracing."""

import json

import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture
def logged_client(monkeypatch, controlled_model):
    pytest.importorskip("structlog")

    monkeypatch.setenv("MONITORING_ENABLED", "true")
    monkeypatch.setenv("LOG_LEVEL", "INFO")

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "test-1", "synthetic"),
    )

    with TestClient(main.app) as client:
        yield client


def json_events(output):
    """Extract structured events from captured application logs."""

    return [
        json.loads(line)
        for line in output.splitlines()
        if line.startswith("{")
    ]


def test_prediction_logging(
    logged_client, valid_input, capsys
):
    response = logged_client.post(
        "/predict",
        json=valid_input,
        headers={"X-Request-ID": "request-123"},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "request-123"

    events = json_events(capsys.readouterr().out)

    prediction = next(
        event for event in events
        if event["event"] == "prediction_made"
    )

    request = next(
        event for event in events
        if event["event"] == "request_completed"
    )

    assert prediction["request_id"] == "request-123"
    assert request["request_id"] == "request-123"
    assert prediction["model_version"] == "test-1"
    assert prediction["co_mg_m3"] == 2.5
    assert prediction["number_of_features"] == 9
    assert prediction["number_of_missing_values"] == 0

    assert prediction["prediction_id"] == (
        response.json()["prediction_id"]
    )

    assert request["status"] == 200
    assert request["path"] == "/predict"
    assert request["duration_ms"] >= 0

    assert not set(valid_input).intersection(prediction)


def test_generated_request_id(logged_client):
    response = logged_client.get("/health")

    assert response.status_code == 200
    assert len(response.headers["X-Request-ID"]) == 32


def test_invalid_input_logging(
    logged_client, invalid_input, capsys
):
    response = logged_client.post(
        "/predict", json=invalid_input
    )

    assert response.status_code == 422

    events = json_events(capsys.readouterr().out)

    request = next(
        event for event in events
        if event["event"] == "request_completed"
    )

    assert request["level"] == "error"
    assert request["status"] == 422

    assert not any(
        event["event"] == "prediction_made"
        for event in events
    )


def test_prediction_failure_logging(
    logged_client, controlled_model, valid_input, capsys
):
    controlled_model.prediction = float("nan")

    response = logged_client.post(
        "/predict", json=valid_input
    )

    assert response.status_code == 500

    events = json_events(capsys.readouterr().out)

    failure = next(
        event for event in events
        if event["event"] == "prediction_failed"
    )

    assert failure["level"] == "error"
    assert failure["request_id"] == (
        response.headers["X-Request-ID"]
    )


def test_logging_failure_does_not_block_prediction(
    monkeypatch, controlled_model, valid_input
):
    class BrokenLogger:
        def info(self, *args, **kwargs):
            raise RuntimeError("Logging unavailable")

        def error(self, *args, **kwargs):
            raise RuntimeError("Logging unavailable")

    monkeypatch.setenv("MONITORING_ENABLED", "true")

    monkeypatch.setattr(
        main,
        "create_structured_logger",
        lambda level: BrokenLogger(),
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


def test_monitoring_disabled(
    monkeypatch, controlled_model, valid_input
):
    monkeypatch.delenv("MONITORING_ENABLED", raising=False)

    monkeypatch.setattr(
        main,
        "load_model",
        lambda: (controlled_model, "test-1", "synthetic"),
    )

    with TestClient(main.app) as client:
        assert main.app.state.structured_logger is None

        response = client.post(
            "/predict", json=valid_input
        )

        assert response.status_code == 200
        assert "X-Request-ID" not in response.headers
        assert response.json()["co_mg_m3"] == 2.5
