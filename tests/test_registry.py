"""Tests for guarded model registry operations."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from common.config import FEATURES
from ml import registry


def make_version(version="1", approved=True, status="READY"):
    return SimpleNamespace(
        version=version,
        status=status,
        run_id=f"run-{version}",
        tags={
            "approval_status": (
                "approved" if approved else "rejected"
            ),
            "source_run_id": f"run-{version}",
            "dataset_version": "v1",
        },
    )


@pytest.fixture
def client():
    return MagicMock()


@pytest.fixture
def model_loader(monkeypatch):
    model = MagicMock()
    model.feature_names_in_ = list(FEATURES)
    model.predict.return_value = [3.2]

    loader = MagicMock(return_value=model)

    monkeypatch.setattr(
        registry,
        "load_model",
        loader,
    )

    return loader


def test_resolve_approved_champion(client):
    client.get_model_version_by_alias.return_value = make_version()

    champion = registry.resolve_champion(client)

    assert champion.version == "1"

    client.get_model_version_by_alias.assert_called_once_with(
        "EmissionLens-CO",
        "champion",
    )


@pytest.mark.parametrize(
    ("approved", "status"),
    [
        (False, "READY"),
        (True, "PENDING_REGISTRATION"),
        (True, "FAILED_REGISTRATION"),
    ],
)
def test_resolve_invalid_champion(client, approved, status):
    client.get_model_version_by_alias.return_value = make_version(
        approved=approved,
        status=status,
    )

    with pytest.raises(RuntimeError):
        registry.resolve_champion(client)


def test_registry_error_is_not_treated_as_missing_champion(client):
    client.get_model_version_by_alias.side_effect = RuntimeError(
        "Registry unavailable"
    )

    with pytest.raises(RuntimeError, match="Registry unavailable"):
        registry.resolve_champion(client)


def test_load_exact_champion_version(client, model_loader):
    champion = make_version("1")

    client.get_model_version_by_alias.return_value = champion
    client.get_model_version.return_value = champion

    resolved, model = registry.load_champion(client)

    assert resolved.version == "1"
    assert model is model_loader.return_value

    model_loader.assert_called_once_with(
        "models:/EmissionLens-CO/1"
    )


def test_unapproved_version_is_not_loaded(client, model_loader):
    client.get_model_version.return_value = make_version(
        "2",
        approved=False,
    )

    with pytest.raises(RuntimeError, match="not approved"):
        registry.load_approved_version(client, "2")

    model_loader.assert_not_called()


def test_wrong_feature_order_is_rejected(client, model_loader):
    client.get_model_version.return_value = make_version()

    model_loader.return_value.feature_names_in_ = list(
        reversed(FEATURES)
    )

    with pytest.raises(RuntimeError, match="Unexpected model features"):
        registry.load_approved_version(client, "1")


def test_lineage_mismatch_is_rejected(client):
    version = make_version()
    version.tags["source_run_id"] = "incorrect-run"

    client.get_model_version_by_alias.return_value = version

    with pytest.raises(RuntimeError, match="lineage mismatch"):
        registry.resolve_champion(client)


def test_switch_to_approved_version(client, model_loader):
    version1 = make_version("1")
    version2 = make_version("2")

    client.get_model_version_by_alias.side_effect = [
        version1,
        version1,
        version2,
    ]

    client.get_model_version.return_value = version2

    updated = registry.switch_champion(
        client,
        "2",
        expected_current_version="1",
    )

    assert updated.version == "2"

    client.set_registered_model_alias.assert_called_once_with(
        "EmissionLens-CO",
        "champion",
        "2",
    )


def test_switch_to_unapproved_version_fails(client, model_loader):
    client.get_model_version_by_alias.return_value = make_version("1")

    client.get_model_version.return_value = make_version(
        "2",
        approved=False,
    )

    with pytest.raises(RuntimeError, match="not approved"):
        registry.switch_champion(
            client,
            "2",
            expected_current_version="1",
        )

    client.set_registered_model_alias.assert_not_called()


def test_switch_with_wrong_current_champion_fails(client):
    client.get_model_version_by_alias.return_value = make_version("2")

    with pytest.raises(RuntimeError, match="Unexpected current champion"):
        registry.switch_champion(
            client,
            "1",
            expected_current_version="3",
        )

    client.set_registered_model_alias.assert_not_called()


def test_concurrent_champion_change_blocks_switch(client, model_loader):
    client.get_model_version_by_alias.side_effect = [
        make_version("1"),
        make_version("3"),
    ]

    client.get_model_version.return_value = make_version("2")

    with pytest.raises(RuntimeError, match="Champion changed"):
        registry.switch_champion(
            client,
            "2",
            expected_current_version="1",
        )

    client.set_registered_model_alias.assert_not_called()


def test_failed_model_loading_preserves_champion(client, model_loader):
    client.get_model_version_by_alias.return_value = make_version("1")
    client.get_model_version.return_value = make_version("2")

    model_loader.side_effect = RuntimeError("Artifact unavailable")

    with pytest.raises(RuntimeError, match="Artifact unavailable"):
        registry.switch_champion(
            client,
            "2",
            expected_current_version="1",
        )

    client.set_registered_model_alias.assert_not_called()


def make_run(rmse=1.4, approved=True):
    return SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(
            params={"dataset_version": "v2"},
            metrics={"rmse": rmse},
            tags={
                "quality_gate_passed": (
                    "true" if approved else "false"
                ),
                "decision_reason": (
                    "candidate_approved"
                    if approved
                    else "insufficient_improvement"
                ),
                "model_uri": "models:/m-test",
            },
        ),
    )


def test_register_passing_candidate(client, model_loader, monkeypatch):
    client.get_model_version_by_alias.return_value = make_version("1")
    client.get_run.return_value = make_run()

    client.get_model_version.return_value = make_version(
        "2",
        approved=False,
    )

    register = MagicMock(
        return_value=SimpleNamespace(version="2")
    )

    monkeypatch.setattr(
        registry.mlflow,
        "register_model",
        register,
    )

    version = registry.register_candidate(
        client,
        "run-2",
        champion_rmse=1.55,
        expected_champion_version="1",
    )

    assert version == "2"

    register.assert_called_once()

    client.set_model_version_tag.assert_any_call(
        "EmissionLens-CO",
        "2",
        "approval_status",
        "approved",
    )

    client.set_registered_model_alias.assert_not_called()


@pytest.mark.parametrize(
    ("rmse", "approved"),
    [
        (1.54, True),
        (2.10, True),
        (1.40, False),
        (float("nan"), True),
    ],
)
def test_rejected_candidate_never_registered(
    client,
    monkeypatch,
    rmse,
    approved,
):
    client.get_model_version_by_alias.return_value = make_version("1")
    client.get_run.return_value = make_run(rmse, approved)

    register = MagicMock()

    monkeypatch.setattr(
        registry.mlflow,
        "register_model",
        register,
    )

    with pytest.raises(RuntimeError):
        registry.register_candidate(
            client,
            "run-2",
            champion_rmse=1.55,
            expected_champion_version="1",
        )

    register.assert_not_called()
    client.set_registered_model_alias.assert_not_called()


def test_candidate_cannot_bypass_champion_evaluation(
    client,
    monkeypatch,
):
    client.get_model_version_by_alias.return_value = make_version("1")

    register = MagicMock()

    monkeypatch.setattr(
        registry.mlflow,
        "register_model",
        register,
    )

    with pytest.raises(RuntimeError, match="evaluation is required"):
        registry.register_candidate(
            client,
            "run-2",
            champion_rmse=None,
            expected_champion_version="1",
        )

    register.assert_not_called()