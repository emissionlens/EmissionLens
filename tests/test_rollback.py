"""Tests for guarded standalone model rollback."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ml import rollback


@pytest.fixture
def setup_rollback(monkeypatch):
    client = MagicMock()
    state = {"version": "2"}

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
    loader = MagicMock()
    switcher = MagicMock(side_effect=switch)
    redeploy = MagicMock()
    verify = MagicMock(return_value=True)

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
        "switch_champion",
        switcher,
    )

    return SimpleNamespace(
        client=client,
        state=state,
        resolver=resolver,
        loader=loader,
        switcher=switcher,
        redeploy=redeploy,
        verify=verify,
    )


def run_rollback(
    setup,
    version="1",
    reason="Restore previous approved model",
):
    return rollback.rollback_model(
        setup.client,
        version,
        reason=reason,
        redeploy=setup.redeploy,
        verify_live=setup.verify,
    )


def test_successful_rollback(setup_rollback):
    result = run_rollback(setup_rollback)

    assert result["success"]
    assert result["decision"] == "rollback_verified"
    assert result["champion_before"] == "2"
    assert result["champion_after"] == "1"
    assert result["alias_changed"]
    assert result["live_verified"]

    setup_rollback.redeploy.assert_called_once_with("1")
    setup_rollback.verify.assert_called_once_with("1")


def test_unapproved_target_is_rejected(setup_rollback):
    setup_rollback.loader.side_effect = RuntimeError(
        "Target is not approved"
    )

    with pytest.raises(RuntimeError, match="not approved"):
        run_rollback(setup_rollback)

    setup_rollback.switcher.assert_not_called()
    setup_rollback.redeploy.assert_not_called()


def test_invalid_target_artifact_blocks_rollback(setup_rollback):
    setup_rollback.loader.side_effect = RuntimeError(
        "Invalid model artifact"
    )

    with pytest.raises(RuntimeError, match="Invalid model"):
        run_rollback(setup_rollback)

    setup_rollback.switcher.assert_not_called()
    setup_rollback.redeploy.assert_not_called()


@pytest.mark.parametrize(
    "version",
    ["", "0", "-1", "champion", "invalid"],
)
def test_invalid_target_version(setup_rollback, version):
    with pytest.raises(ValueError, match="Invalid target"):
        run_rollback(setup_rollback, version=version)

    setup_rollback.resolver.assert_not_called()
    setup_rollback.switcher.assert_not_called()


def test_missing_reason_is_rejected(setup_rollback):
    with pytest.raises(ValueError, match="reason is required"):
        run_rollback(setup_rollback, reason=" ")

    setup_rollback.switcher.assert_not_called()


def test_failed_deployment_is_reported(setup_rollback):
    setup_rollback.redeploy.side_effect = RuntimeError(
        "Deployment unavailable"
    )

    result = run_rollback(setup_rollback)

    assert not result["success"]
    assert result["decision"] == "rollback_failed"
    assert result["champion_after"] == "1"
    assert not result["live_verified"]


def test_failed_live_verification(setup_rollback):
    setup_rollback.verify.return_value = False

    result = run_rollback(setup_rollback)

    assert not result["success"]
    assert result["decision"] == "rollback_failed"
    assert not result["live_verified"]


def test_repeat_rollback_to_current_version(setup_rollback):
    setup_rollback.state["version"] = "1"

    result = run_rollback(setup_rollback)

    assert result["success"]
    assert not result["alias_changed"]
    assert result["champion_before"] == "1"
    assert result["champion_after"] == "1"

    setup_rollback.redeploy.assert_called_once_with("1")


def test_failed_alias_switch_blocks_deployment(setup_rollback):
    setup_rollback.switcher.side_effect = RuntimeError(
        "Registry unavailable"
    )

    result = run_rollback(setup_rollback)

    assert not result["success"]
    assert result["champion_after"] == "2"
    assert not result["alias_changed"]

    setup_rollback.redeploy.assert_not_called()


def test_unexpected_champion_change_detected(setup_rollback):
    def verify(version):
        setup_rollback.state["version"] = "3"
        return True

    setup_rollback.verify.side_effect = verify

    result = run_rollback(setup_rollback)

    assert not result["success"]
    assert result["decision"] == "rollback_failed"
    assert result["champion_after"] == "3"
    assert not result["live_verified"]

    assert setup_rollback.switcher.call_count == 1