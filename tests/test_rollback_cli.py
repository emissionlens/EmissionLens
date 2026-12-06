"""Tests for rollback CLI and audit evidence."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts import rollback


@pytest.fixture
def setup_cli(monkeypatch, tmp_path):
    client = MagicMock()

    client.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id="rollback-audit")
    )

    resolver = MagicMock(
        return_value=SimpleNamespace(version="2")
    )

    loader = MagicMock()

    executor = MagicMock(
        return_value={
            "operation": "rollback",
            "reason": "Restore approved model",
            "model_name": "EmissionLens-CO",
            "target_version": "1",
            "champion_before": "2",
            "champion_after": "1",
            "alias_changed": True,
            "live_verified": True,
            "success": True,
            "decision": "rollback_verified",
            "failure_type": None,
        }
    )

    monkeypatch.setattr(
        rollback,
        "resolve_champion",
        resolver,
    )

    monkeypatch.setattr(
        rollback,
        "load_approved_version",
        loader,
    )

    monkeypatch.setattr(
        rollback,
        "rollback_model",
        executor,
    )

    return SimpleNamespace(
        client=client,
        resolver=resolver,
        loader=loader,
        executor=executor,
        output_dir=tmp_path,
    )


def run_cli(setup, **kwargs):
    return rollback.run_rollback(
        setup.client,
        "1",
        reason="Restore approved model",
        git_sha="test-commit",
        output_dir=setup.output_dir,
        experiment_id="1",
        **kwargs,
    )


def test_prepare_only_validates_target(setup_cli):
    result = run_cli(setup_cli)

    assert result["success"]
    assert result["mode"] == "prepare_only"
    assert result["decision"] == "rollback_target_verified"
    assert result["champion_before"] == "2"
    assert result["champion_after"] == "2"
    assert not result["alias_changed"]
    assert not result["live_verified"]

    setup_cli.loader.assert_called_once()

    setup_cli.executor.assert_not_called()

    setup_cli.client.set_registered_model_alias.assert_not_called()


def test_decision_artifact_is_saved(setup_cli):
    result = run_cli(setup_cli)

    saved = json.loads(
        (setup_cli.output_dir / "decision.json").read_text(
            encoding="utf-8"
        )
    )

    assert saved == result


def test_audit_run_is_finished(setup_cli):
    run_cli(setup_cli)

    setup_cli.client.log_dict.assert_called_once()

    setup_cli.client.set_terminated.assert_called_once_with(
        "rollback-audit",
        status="FINISHED",
    )


def test_unapproved_target_stops_execution(setup_cli):
    setup_cli.loader.side_effect = RuntimeError(
        "Target not approved"
    )

    result = run_cli(setup_cli)

    assert not result["success"]
    assert result["decision"] == "target_validation_failed"

    setup_cli.executor.assert_not_called()

    setup_cli.client.set_terminated.assert_called_once_with(
        "rollback-audit",
        status="FAILED",
    )


def test_audit_failure_stops_execution(setup_cli):
    setup_cli.client.create_run.side_effect = RuntimeError(
        "Tracking unavailable"
    )

    result = run_cli(setup_cli)

    assert not result["success"]
    assert result["decision"] == "audit_start_failed"

    setup_cli.loader.assert_not_called()
    setup_cli.executor.assert_not_called()


def test_logging_failure_preserves_local_evidence(setup_cli):
    setup_cli.client.log_dict.side_effect = RuntimeError(
        "Artifact upload unavailable"
    )

    result = run_cli(setup_cli)

    assert not result["success"]
    assert result["audit_logging_failed"]

    saved = json.loads(
        (setup_cli.output_dir / "decision.json").read_text(
            encoding="utf-8"
        )
    )

    assert saved == result


def test_release_mode_preserves_rollback_result(setup_cli):
    result = run_cli(
        setup_cli,
        redeploy=MagicMock(),
        verify_live=MagicMock(),
    )

    assert result["success"]
    assert result["mode"] == "release"
    assert result["decision"] == "rollback_verified"
    assert result["champion_after"] == "1"
    assert result["live_verified"]

    setup_cli.executor.assert_called_once()


def test_release_failure_is_logged(setup_cli):
    setup_cli.executor.return_value.update({
        "success": False,
        "decision": "rollback_failed",
        "live_verified": False,
    })

    result = run_cli(
        setup_cli,
        redeploy=MagicMock(),
        verify_live=MagicMock(),
    )

    assert not result["success"]
    assert result["decision"] == "rollback_failed"

    setup_cli.client.set_terminated.assert_called_once_with(
        "rollback-audit",
        status="FAILED",
    )


def test_both_callbacks_are_required(setup_cli):
    with pytest.raises(
        ValueError,
        match="Both deployment callbacks",
    ):
        run_cli(
            setup_cli,
            redeploy=MagicMock(),
        )

    setup_cli.client.create_run.assert_not_called()


def test_existing_evidence_is_not_overwritten(setup_cli):
    run_cli(setup_cli)

    with pytest.raises(
        RuntimeError,
        match="fresh output directory",
    ):
        run_cli(setup_cli)


def test_changed_champion_during_preparation(setup_cli):
    setup_cli.resolver.side_effect = [
        SimpleNamespace(version="2"),
        SimpleNamespace(version="3"),
    ]

    result = run_cli(setup_cli)

    assert not result["success"]
    assert result["decision"] == "target_validation_failed"
    assert result["champion_after"] == "3"

    setup_cli.executor.assert_not_called()