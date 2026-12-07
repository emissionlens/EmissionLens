"""Tests for CT promotion and deployment recovery."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ml import ct_release


@pytest.fixture
def setup_release(monkeypatch):
    client = MagicMock()

    state = {"version": "1"}

    prepared = {
        "dataset_version": "v2",
        "git_sha": "test-commit",
        "dvc_hash": "hash-v2",
        "eval_dvc_hash": "hash-eval",
        "validation": "passed",
        "champion_before": "1",
        "champion_after": "1",
        "champion_metrics": {"rmse": 1.55},
        "retrained": True,
        "decision": "candidate_eligible",
        "candidate": {
            "run_id": "candidate-run",
            "model_uri": "models:/m-candidate",
            "metrics": {"rmse": 1.40},
            "approved": True,
        },
    }

    run = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(
            params={
                "dataset_version": "v2",
                "git_sha": "test-commit",
                "dvc_hash": "hash-v2",
                "eval_dvc_hash": "hash-eval",
            },
            tags={
                "quality_gate_passed": "true",
                "decision_reason": "candidate_approved",
                "champion_before": "1",
                "model_uri": "models:/m-candidate",
            },
            metrics={
                "rmse": 1.40,
                "champion_rmse": 1.55,
            },
        ),
    )

    client.get_run.return_value = run

    def resolve(*args, **kwargs):
        return SimpleNamespace(version=state["version"])

    def switch(
        client,
        target_version,
        *,
        expected_current_version,
        model_name,
    ):
        if state["version"] != expected_current_version:
            raise RuntimeError("Unexpected champion")

        state["version"] = target_version

        return SimpleNamespace(version=target_version)

    resolver = MagicMock(side_effect=resolve)
    switcher = MagicMock(side_effect=switch)
    register = MagicMock(return_value="2")

    redeploy = MagicMock()
    verify = MagicMock(return_value=True)

    monkeypatch.setattr(
        ct_release,
        "resolve_champion",
        resolver,
    )

    monkeypatch.setattr(
        ct_release,
        "switch_champion",
        switcher,
    )

    monkeypatch.setattr(
        ct_release,
        "register_candidate",
        register,
    )

    return SimpleNamespace(
        client=client,
        state=state,
        prepared=prepared,
        run=run,
        resolver=resolver,
        switcher=switcher,
        register=register,
        redeploy=redeploy,
        verify=verify,
    )


def run_release(setup):
    return ct_release.execute_release(
        setup.client,
        setup.prepared,
        redeploy=setup.redeploy,
        verify_live=setup.verify,
    )


def test_successful_promotion(setup_release):
    result = run_release(setup_release)

    assert result["success"]
    assert result["decision"] == "candidate_promoted"
    assert result["champion_after"] == "2"
    assert result["registered_version"] == "2"
    assert result["live_verified"]

    setup_release.redeploy.assert_called_once_with("2")

    assert setup_release.state["version"] == "2"


@pytest.mark.parametrize(
    "decision",
    ["candidate_rejected", "champion_retained"],
)
def test_retention_never_changes_registry(
    setup_release,
    decision,
):
    setup_release.prepared["decision"] = decision

    result = run_release(setup_release)

    assert result["success"]
    assert result["champion_after"] == "1"
    assert result["decision"] == decision

    setup_release.register.assert_not_called()
    setup_release.switcher.assert_not_called()
    setup_release.redeploy.assert_not_called()


def test_invalid_dataset_blocks_release(setup_release):
    setup_release.prepared["validation"] = "failed"

    with pytest.raises(RuntimeError, match="validation is required"):
        run_release(setup_release)

    setup_release.register.assert_not_called()
    setup_release.switcher.assert_not_called()


def test_unhealthy_live_champion_blocks_promotion(setup_release):
    setup_release.verify.return_value = False

    result = run_release(setup_release)

    assert not result["success"]
    assert result["decision"] == "preflight_failed"

    setup_release.register.assert_not_called()
    setup_release.switcher.assert_not_called()


def test_unapproved_candidate_blocks_registration(setup_release):
    setup_release.prepared["candidate"]["approved"] = False

    with pytest.raises(RuntimeError, match="not approved"):
        run_release(setup_release)

    setup_release.register.assert_not_called()


def test_evaluation_identity_mismatch_blocks_release(setup_release):
    setup_release.run.data.params["eval_dvc_hash"] = "wrong-hash"

    with pytest.raises(RuntimeError, match="metadata mismatch"):
        run_release(setup_release)

    setup_release.register.assert_not_called()


def test_metric_mismatch_blocks_release(setup_release):
    setup_release.run.data.metrics["rmse"] = 1.99

    with pytest.raises(RuntimeError, match="RMSE mismatch"):
        run_release(setup_release)

    setup_release.register.assert_not_called()


def test_registration_failure_preserves_champion(setup_release):
    setup_release.register.side_effect = RuntimeError(
        "Registration failed"
    )

    result = run_release(setup_release)

    assert not result["success"]
    assert result["decision"] == "registration_failed"
    assert result["champion_after"] == "1"

    setup_release.switcher.assert_not_called()
    setup_release.redeploy.assert_not_called()


def test_failed_deployment_restores_previous_champion(setup_release):
    setup_release.redeploy.side_effect = [
        RuntimeError("Deployment failed"),
        None,
    ]

    result = run_release(setup_release)

    assert not result["success"]
    assert result["decision"] == "promotion_failed_recovered"
    assert result["recovery_attempted"]
    assert result["recovery_succeeded"]
    assert result["champion_after"] == "1"
    assert setup_release.state["version"] == "1"


def test_failed_live_verification_triggers_recovery(setup_release):
    setup_release.verify.side_effect = [
        True,
        False,
        True,
    ]

    result = run_release(setup_release)

    assert not result["success"]
    assert result["recovery_succeeded"]
    assert result["champion_after"] == "1"


def test_failed_recovery_is_reported(setup_release):
    setup_release.redeploy.side_effect = RuntimeError(
        "Deployment unavailable"
    )

    result = run_release(setup_release)

    assert not result["success"]
    assert result["decision"] == "recovery_failed"
    assert result["recovery_attempted"]
    assert not result["recovery_succeeded"]
    assert not result["live_verified"]


def test_unexpected_champion_is_not_overwritten(setup_release):
    setup_release.state["version"] = "3"

    with pytest.raises(RuntimeError, match="Champion changed"):
        run_release(setup_release)

    setup_release.register.assert_not_called()
    setup_release.switcher.assert_not_called()


def test_recovery_does_not_overwrite_unexpected_version(
    setup_release,
):
    def failed_deployment(version):
        setup_release.state["version"] = "3"
        raise RuntimeError("Concurrent change")

    setup_release.redeploy.side_effect = failed_deployment

    result = run_release(setup_release)

    assert result["decision"] == "recovery_failed"
    assert result["champion_after"] == "3"
    assert setup_release.state["version"] == "3"

    assert setup_release.switcher.call_count == 1