import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from common.config import FEATURES, SMOKE_INPUT
from ml.evaluate import calculate_metrics, predict_co
from ml.train import evaluate_model, fit_model, load_policy, load_release


@pytest.fixture
def training_data():
    """Small controlled dataset for testing."""

    return pd.DataFrame([
        {
            **SMOKE_INPUT,
            "AT": 10.0 + i,
            "CO": 1.0 + i * 0.2,
            "NOX": 50.0,
            "year": 2011,
            "source_row": i,
        }
        for i in range(10)
    ])


def test_model_training(training_data):
    model = fit_model(training_data, load_policy())

    assert model.n_features_in_ == 9
    assert list(model.feature_names_in_) == FEATURES


def test_reproducibility(training_data):
    policy = load_policy()

    model_a = fit_model(training_data, policy)
    model_b = fit_model(training_data, policy)

    predictions_a = predict_co(model_a, training_data)
    predictions_b = predict_co(model_b, training_data)

    np.testing.assert_allclose(predictions_a, predictions_b)


def test_prediction_validity(training_data):
    model = fit_model(training_data, load_policy())
    predictions = predict_co(model, training_data)

    assert len(predictions) == len(training_data)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_negative_prediction_clipping(training_data):
    model = DummyRegressor(strategy="constant", constant=-1.0)

    model.fit(training_data[FEATURES], training_data["CO"])

    predictions = predict_co(model, training_data)

    assert (predictions == 0).all()


def test_perfect_metrics():
    metrics = calculate_metrics([1, 2, 3], [1, 2, 3])

    assert metrics["rmse"] == 0
    assert metrics["mae"] == 0
    assert metrics["r2"] == 1


def test_imperfect_metrics():
    metrics = calculate_metrics([1, 2, 3], [2, 3, 4])

    assert metrics["rmse"] == 1
    assert metrics["mae"] == 1
    assert metrics["r2"] == pytest.approx(-0.5)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -1.0])
def test_invalid_predictions(invalid_value):
    with pytest.raises(ValueError):
        calculate_metrics([1, 2, 3], [1, invalid_value, 3])


def test_model_evaluation(training_data):
    model = fit_model(training_data, load_policy())
    metrics = evaluate_model(model, training_data)

    assert set(metrics) == {"rmse", "mae", "r2"}
    assert all(np.isfinite(value) for value in metrics.values())


@pytest.fixture
def release_files(training_data, tmp_path, monkeypatch):
    train = pd.concat([
        training_data,
        training_data.assign(year=2012),
    ], ignore_index=True)

    evaluation = training_data.assign(year=2015)

    train.to_csv(tmp_path / "v1.csv", index=False)
    evaluation.to_csv(tmp_path / "eval_2015.csv", index=False)

    checked_paths = []

    monkeypatch.setattr("ml.train.REVISION_DIR", tmp_path)
    monkeypatch.setattr(
        "ml.train.verify_revision_file",
        checked_paths.append,
    )

    return tmp_path, train, evaluation, checked_paths


def test_load_valid_release(release_files):
    path, _, _, checked_paths = release_files

    train, evaluation = load_release("v1")

    assert len(train) == 20
    assert len(evaluation) == 10
    assert set(train["year"]) == {2011, 2012}
    assert set(evaluation["year"]) == {2015}

    assert checked_paths == [
        path / "v1.csv",
        path / "eval_2015.csv",
    ]


@pytest.mark.parametrize("scenario", [
    "wrong_training_year",
    "wrong_evaluation_year",
    "duplicate_rows",
    "missing_feature",
])
def test_invalid_release(release_files, scenario):
    path, train, evaluation, _ = release_files

    if scenario == "wrong_training_year":
        train["year"] = 2015

    elif scenario == "wrong_evaluation_year":
        evaluation["year"] = 2012

    elif scenario == "duplicate_rows":
        train = pd.concat([train, train.iloc[[0]]])

    elif scenario == "missing_feature":
        train = train.drop(columns=["AT"])

    train.to_csv(path / "v1.csv", index=False)
    evaluation.to_csv(path / "eval_2015.csv", index=False)

    with pytest.raises(ValueError):
        load_release("v1")


def test_release_integrity_failure(release_files, monkeypatch):
    def reject_file(path):
        raise ValueError("Dataset integrity verification failed.")

    monkeypatch.setattr(
        "ml.train.verify_revision_file",
        reject_file,
    )

    with pytest.raises(ValueError, match="integrity"):
        load_release("v1")