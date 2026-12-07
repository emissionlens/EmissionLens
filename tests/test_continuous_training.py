"""Tests for continuous training orchestration."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from common.config import TARGET
from ml import continuous_training as ct


@pytest.fixture
def setup_ct(monkeypatch):
    client = MagicMock()

    champion = SimpleNamespace(
        version="1",
        run_id="baseline-run",
        tags={"dataset_version": "v1"},
    )

    source_run = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(
            params={
                "dataset_version": "v1",
                "dvc_hash": "hash-v1",
                "eval_dvc_hash": "hash-evaluation",
            }
        ),
    )

    client.get_run.return_value = source_run

    train = pd.DataFrame({TARGET: [1.0, 2.0]})
    evaluation = pd.DataFrame({TARGET: [2.0, 3.0]})

    hashes = MagicMock(
        side_effect=lambda path: {
            "v1.csv": "hash-v1",
            "v2.csv": "hash-v2",
            "eval_2015.csv": "hash-evaluation",
        }[path.name]
    )

    release = MagicMock(return_value=(train, evaluation))
    loader = MagicMock(return_value=(champion, MagicMock()))
    resolver = MagicMock(return_value=champion)
    predictor = MagicMock(return_value=[2.0, 3.0])

    metrics = MagicMock(
        return_value={
            "rmse": 1.55,
            "mae": 0.95,
            "r2": 0.51,
        }
    )

    trainer = MagicMock(
        return_value={
            "run_id": "candidate-run",
            "model_uri": "models:/m-candidate",
            "metrics": {
                "rmse": 1.40,
                "mae": 0.85,
                "r2": 0.60,
            },
            "approved": True,
            "reason": "candidate_approved",
        }
    )

    monkeypatch.setattr(ct, "get_dvc_hash", hashes)
    monkeypatch.setattr(ct, "load_release", release)
    monkeypatch.setattr(ct, "load_champion", loader)
    monkeypatch.setattr(ct, "resolve_champion", resolver)
    monkeypatch.setattr(ct, "predict_co", predictor)
    monkeypatch.setattr(ct, "calculate_metrics", metrics)
    monkeypatch.setattr(ct, "track_training", trainer)

    return SimpleNamespace(
        client=client,
        champion=champion,
        source_run=source_run,
        train=train,
        evaluation=evaluation,
        hashes=hashes,
        release=release,
        loader=loader,
        resolver=resolver,
        predictor=predictor,
        metrics=metrics,
        trainer=trainer,
    )


def run_ct(setup, version="v2"):
    return ct.prepare_candidate(
        setup.client,
        version,
        git_sha="test-commit",
    )


def test_new_dataset_trains_candidate(setup_ct):
    result = run_ct(setup_ct)

    assert result["retrained"]
    assert result["decision"] == "candidate_eligible"
    assert result["champion_before"] == "1"
    assert result["champion_after"] == "1"

    setup_ct.trainer.assert_called_once()

    setup_ct.client.set_registered_model_alias.assert_not_called()


def test_same_dataset_retains_champion(setup_ct):
    result = run_ct(setup_ct, "v1")

    assert not result["retrained"]
    assert result["decision"] == "champion_retained"
    assert result["candidate"] is None

    setup_ct.trainer.assert_not_called()


def test_degraded_champion_triggers_training(setup_ct):
    setup_ct.metrics.return_value["rmse"] = 2.1

    result = run_ct(setup_ct, "v1")

    assert result["retrained"]

    assert result["retraining_reason"] == (
        "champion_performance_degraded"
    )

    setup_ct.trainer.assert_called_once()


def test_rejected_candidate_preserves_champion(setup_ct):
    setup_ct.trainer.return_value["approved"] = False
    setup_ct.trainer.return_value["reason"] = (
        "insufficient_improvement"
    )

    result = run_ct(setup_ct)

    assert result["decision"] == "candidate_rejected"
    assert result["champion_after"] == "1"

    setup_ct.client.set_registered_model_alias.assert_not_called()


def test_invalid_dataset_stops_before_registry_access(setup_ct):
    setup_ct.release.side_effect = ValueError("Invalid release")

    with pytest.raises(ValueError, match="Invalid release"):
        run_ct(setup_ct)

    setup_ct.loader.assert_not_called()
    setup_ct.trainer.assert_not_called()


def test_invalid_hash_stops_pipeline(setup_ct):
    setup_ct.hashes.side_effect = ValueError("DVC hash mismatch")

    with pytest.raises(ValueError, match="DVC hash mismatch"):
        run_ct(setup_ct)

    setup_ct.loader.assert_not_called()
    setup_ct.trainer.assert_not_called()


def test_evaluation_hash_mismatch_stops_training(setup_ct):
    setup_ct.source_run.data.params["eval_dvc_hash"] = "wrong-hash"

    with pytest.raises(RuntimeError, match="evaluation dataset hash"):
        run_ct(setup_ct)

    setup_ct.trainer.assert_not_called()


def test_unfinished_champion_run_is_rejected(setup_ct):
    setup_ct.source_run.info.status = "FAILED"

    with pytest.raises(RuntimeError, match="not finished"):
        run_ct(setup_ct)

    setup_ct.trainer.assert_not_called()


def test_missing_champion_hash_is_rejected(setup_ct):
    del setup_ct.source_run.data.params["dvc_hash"]

    with pytest.raises(ValueError, match="Champion dataset hash"):
        run_ct(setup_ct)

    setup_ct.trainer.assert_not_called()


def test_dataset_lineage_mismatch_is_rejected(setup_ct):
    setup_ct.source_run.data.params["dataset_version"] = "v2"

    with pytest.raises(RuntimeError, match="lineage mismatch"):
        run_ct(setup_ct)

    setup_ct.trainer.assert_not_called()


def test_registry_failure_stops_training(setup_ct):
    setup_ct.loader.side_effect = RuntimeError("Registry unavailable")

    with pytest.raises(RuntimeError, match="Registry unavailable"):
        run_ct(setup_ct)

    setup_ct.trainer.assert_not_called()


def test_same_evaluation_used_for_both_models(setup_ct):
    run_ct(setup_ct)

    champion_evaluation = setup_ct.predictor.call_args.args[1]
    candidate_evaluation = setup_ct.trainer.call_args.args[1]

    assert champion_evaluation is setup_ct.evaluation
    assert candidate_evaluation is setup_ct.evaluation

    assert setup_ct.trainer.call_args.kwargs["champion_rmse"] == 1.55


def test_candidate_decision_is_logged(setup_ct):
    run_ct(setup_ct)

    setup_ct.client.set_tag.assert_any_call(
        "candidate-run",
        "ct_decision",
        "candidate_eligible",
    )

    setup_ct.client.set_tag.assert_any_call(
        "candidate-run",
        "champion_before",
        "1",
    )


def test_unexpected_champion_change_is_detected(setup_ct):
    setup_ct.resolver.return_value = SimpleNamespace(version="2")

    with pytest.raises(RuntimeError, match="Champion changed"):
        run_ct(setup_ct)

    setup_ct.client.set_registered_model_alias.assert_not_called()


@pytest.mark.parametrize("version", ["v3", "", "../v1"])
def test_unsupported_dataset_version(setup_ct, version):
    with pytest.raises(ValueError, match="Unsupported dataset"):
        run_ct(setup_ct, version)

    setup_ct.release.assert_not_called()
    setup_ct.loader.assert_not_called()