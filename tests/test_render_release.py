"""Tests for the shared model release deployment adapter."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ml import ct_release
from ml import rollback as rollback_logic
from scripts import render_release

IMAGE = (
    "docker.io/zahraatar/emissionlens@sha256:"
    + "a" * 64
)

OTHER_IMAGE = (
    "docker.io/zahraatar/emissionlens@sha256:"
    + "b" * 64
)

APP_URL = "https://example.onrender.com"


@pytest.fixture
def deployment(monkeypatch):
    monkeypatch.setenv(
        "RENDER_API_KEY",
        "test-key",
    )

    monkeypatch.setenv(
        "RENDER_DEPLOY_HOOK",
        "https://api.render.com/deploy/test-service?key=test-key",
    )

    monkeypatch.setenv(
        "RENDER_SERVICE_ID",
        "test-service",
    )

    monkeypatch.setenv(
        "APP_URL",
        APP_URL,
    )

    get_image = MagicMock(
        return_value=IMAGE,
    )

    deploy = MagicMock(
        return_value={"status": "verified"},
    )

    verify = MagicMock()

    monkeypatch.setattr(
        render_release,
        "get_live_image",
        get_image,
    )

    monkeypatch.setattr(
        render_release,
        "deploy_and_verify",
        deploy,
    )

    monkeypatch.setattr(
        render_release.subprocess,
        "run",
        verify,
    )

    return {
        "get_image": get_image,
        "deploy": deploy,
        "verify": verify,
    }


def test_original_image_is_captured(deployment):
    adapter = render_release.RenderRelease()

    assert adapter.image == IMAGE

    deployment["get_image"].assert_called_once()
    deployment["deploy"].assert_not_called()


@pytest.mark.parametrize(
    "variable",
    [
        "RENDER_API_KEY",
        "RENDER_DEPLOY_HOOK",
        "RENDER_SERVICE_ID",
        "APP_URL",
    ],
)
def test_missing_configuration_stops_execution(
    deployment,
    monkeypatch,
    variable,
):
    monkeypatch.delenv(
        variable,
        raising=False,
    )

    with pytest.raises(
        RuntimeError,
        match=variable,
    ):
        render_release.RenderRelease()

    deployment["get_image"].assert_not_called()
    deployment["deploy"].assert_not_called()


def test_promotion_and_recovery_reuse_same_image(
    deployment,
):
    adapter = render_release.RenderRelease()

    adapter.redeploy("2")
    adapter.redeploy("1")

    calls = deployment["deploy"].call_args_list

    assert len(calls) == 2
    assert calls[0].args == (IMAGE, "2")
    assert calls[1].args == (IMAGE, "1")

    deployment["get_image"].assert_called_once()


def test_failed_deployment_can_be_retried(
    deployment,
):
    adapter = render_release.RenderRelease()

    deployment["deploy"].side_effect = [
        RuntimeError("Deployment failed"),
        {"status": "verified"},
    ]

    with pytest.raises(
        RuntimeError,
        match="Deployment failed",
    ):
        adapter.redeploy("2")

    result = adapter.redeploy("1")

    assert result["status"] == "verified"

    deployment["deploy"].assert_called_with(
        IMAGE,
        "1",
    )


def test_live_verification_checks_expected_version(
    deployment,
):
    adapter = render_release.RenderRelease()

    assert adapter.verify_live("1") is True

    deployment["verify"].assert_called_once_with(
        [
            sys.executable,
            "-m",
            "scripts.verify_deploy",
            "--url",
            APP_URL,
            "--expect-version",
            "1",
            "--timeout",
            "180",
        ],
        check=True,
        timeout=240,
    )

    assert deployment["get_image"].call_count == 3

    deployment["deploy"].assert_not_called()


def test_failed_smoke_check_is_propagated(
    deployment,
):
    adapter = render_release.RenderRelease()

    deployment["verify"].side_effect = (
        subprocess.CalledProcessError(
            1,
            "verify_deploy",
        )
    )

    with pytest.raises(
        subprocess.CalledProcessError,
    ):
        adapter.verify_live("2")


def test_image_mismatch_before_verification(
    deployment,
):
    adapter = render_release.RenderRelease()

    deployment["get_image"].return_value = OTHER_IMAGE

    with pytest.raises(
        RuntimeError,
        match="Unexpected live image",
    ):
        adapter.verify_live("1")

    deployment["verify"].assert_not_called()


def test_image_change_during_verification(
    deployment,
):
    deployment["get_image"].side_effect = [
        IMAGE,
        IMAGE,
        OTHER_IMAGE,
    ]

    adapter = render_release.RenderRelease()

    with pytest.raises(
        RuntimeError,
        match="Live image changed",
    ):
        adapter.verify_live("1")

    deployment["verify"].assert_called_once()


@pytest.mark.parametrize(
    ("variable", "value", "message"),
    [
        (
            "RENDER_DEPLOY_HOOK",
            "https://example.com/deploy/test-service?key=test",
            "Invalid Render deployment hook",
        ),
        (
            "RENDER_DEPLOY_HOOK",
            "https://api.render.com/deploy/other-service?key=test",
            "Invalid Render deployment hook",
        ),
        (
            "APP_URL",
            "http://example.onrender.com",
            "Invalid application URL",
        ),
        (
            "APP_URL",
            "https://user:password@example.onrender.com",
            "Invalid application URL",
        ),
    ],
)
def test_invalid_configuration_stops_execution(
    deployment,
    monkeypatch,
    variable,
    value,
    message,
):
    monkeypatch.setenv(variable, value)

    with pytest.raises(
        RuntimeError,
        match=message,
    ):
        render_release.RenderRelease()

    deployment["get_image"].assert_not_called()
    deployment["deploy"].assert_not_called()


@pytest.fixture
def integrated_release(deployment, monkeypatch):
    state = {
        "champion": "1",
        "live": "1",
    }

    client = MagicMock()

    def resolve(client, model_name):
        return SimpleNamespace(
            version=state["champion"],
        )

    def switch(
        client,
        target,
        *,
        expected_current_version,
        model_name,
    ):
        assert (
            state["champion"]
            == expected_current_version
        )

        state["champion"] = str(target)

    def deploy(image, expected_version):
        assert image == IMAGE

        assert (
            state["champion"]
            == str(expected_version)
        )

        state["live"] = str(expected_version)

        return {"status": "verified"}

    def verify(command, **kwargs):
        position = command.index(
            "--expect-version",
        )

        expected = command[position + 1]

        if state["live"] != expected:
            raise subprocess.CalledProcessError(
                1,
                command,
            )

    resolver = MagicMock(side_effect=resolve)
    switcher = MagicMock(side_effect=switch)
    register = MagicMock(return_value="2")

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

    monkeypatch.setattr(
        rollback_logic,
        "resolve_champion",
        resolver,
    )

    monkeypatch.setattr(
        rollback_logic,
        "switch_champion",
        switcher,
    )

    monkeypatch.setattr(
        rollback_logic,
        "load_approved_version",
        MagicMock(),
    )

    deployment["deploy"].side_effect = deploy
    deployment["verify"].side_effect = verify

    prepared = {
        "dataset_version": "v2",
        "git_sha": "test-commit",
        "dvc_hash": "hash-v2",
        "eval_dvc_hash": "hash-eval",
        "validation": "passed",
        "retrained": True,
        "champion_before": "1",
        "champion_after": "1",
        "champion_metrics": {
            "rmse": 1.55,
        },
        "candidate": {
            "run_id": "candidate-run",
            "model_uri": "models:/test-model",
            "approved": True,
            "metrics": {
                "rmse": 1.40,
            },
        },
        "decision": "candidate_eligible",
    }

    client.get_run.return_value = SimpleNamespace(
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
                "model_uri": "models:/test-model",
            },
            metrics={
                "rmse": 1.40,
                "champion_rmse": 1.55,
            },
        ),
    )

    return SimpleNamespace(
        state=state,
        client=client,
        prepared=prepared,
        register=register,
        switcher=switcher,
        deployment=deployment,
        adapter=render_release.RenderRelease(),
        deploy=deploy,
        verify=verify,
    )


def execute_integrated_ct(setup):
    return ct_release.execute_release(
        setup.client,
        setup.prepared,
        redeploy=setup.adapter.redeploy,
        verify_live=setup.adapter.verify_live,
    )


def test_integrated_successful_promotion(
    integrated_release,
):
    setup = integrated_release

    result = execute_integrated_ct(setup)

    assert result["success"]
    assert result["live_verified"]
    assert result["decision"] == "candidate_promoted"

    assert setup.state == {
        "champion": "2",
        "live": "2",
    }

    setup.deployment["deploy"].assert_called_once_with(
        IMAGE,
        "2",
    )


@pytest.mark.parametrize(
    "decision",
    [
        "champion_retained",
        "candidate_rejected",
    ],
)
def test_integrated_retention_never_redeploys(
    integrated_release,
    decision,
):
    setup = integrated_release

    setup.prepared["decision"] = decision

    result = execute_integrated_ct(setup)

    assert result["success"]
    assert result["live_verified"]
    assert result["decision"] == decision

    assert setup.state == {
        "champion": "1",
        "live": "1",
    }

    setup.register.assert_not_called()
    setup.switcher.assert_not_called()
    setup.deployment["deploy"].assert_not_called()


@pytest.mark.parametrize(
    "failure_stage",
    [
        "deployment",
        "verification",
    ],
)
def test_integrated_promotion_failure_recovers(
    integrated_release,
    failure_stage,
):
    setup = integrated_release

    def failing_deploy(image, version):
        if version == "2":
            raise RuntimeError(
                "Simulated deployment failure",
            )

        return setup.deploy(image, version)

    def failing_verify(command, **kwargs):
        position = command.index(
            "--expect-version",
        )

        if command[position + 1] == "2":
            raise subprocess.CalledProcessError(
                1,
                command,
            )

        setup.verify(command, **kwargs)

    if failure_stage == "deployment":
        setup.deployment["deploy"].side_effect = (
            failing_deploy
        )

    else:
        setup.deployment["verify"].side_effect = (
            failing_verify
        )

    result = execute_integrated_ct(setup)

    assert not result["success"]
    assert result["recovery_attempted"]
    assert result["recovery_succeeded"]
    assert result["live_verified"]

    assert result["decision"] == (
        "promotion_failed_recovered"
    )

    assert setup.state == {
        "champion": "1",
        "live": "1",
    }

    calls = setup.deployment["deploy"].call_args_list

    assert len(calls) == 2
    assert calls[0].args == (IMAGE, "2")
    assert calls[1].args == (IMAGE, "1")


def test_integrated_unhealthy_preflight_blocks_promotion(
    integrated_release,
):
    setup = integrated_release

    setup.state["live"] = "unexpected-version"

    result = execute_integrated_ct(setup)

    assert not result["success"]
    assert result["decision"] == "preflight_failed"

    setup.register.assert_not_called()
    setup.switcher.assert_not_called()
    setup.deployment["deploy"].assert_not_called()


def test_integrated_standalone_rollback(
    integrated_release,
):
    setup = integrated_release

    setup.state.update({
        "champion": "2",
        "live": "2",
    })

    result = rollback_logic.rollback_model(
        setup.client,
        "1",
        reason="Restore previously approved model",
        redeploy=setup.adapter.redeploy,
        verify_live=setup.adapter.verify_live,
    )

    assert result["success"]
    assert result["live_verified"]
    assert result["alias_changed"]
    assert result["decision"] == "rollback_verified"

    assert setup.state == {
        "champion": "1",
        "live": "1",
    }

    setup.deployment["deploy"].assert_called_once_with(
        IMAGE,
        "1",
    )

    setup.register.assert_not_called()