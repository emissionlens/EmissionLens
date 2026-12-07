"""Tests for the shared model release deployment adapter."""

import subprocess
import sys
from unittest.mock import MagicMock

import pytest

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
        "test-hook",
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
        return_value={
            "status": "verified",
        },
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

    deployment[
        "get_image"
    ].assert_called_once()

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

    deployment[
        "get_image"
    ].assert_not_called()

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

    deployment[
        "get_image"
    ].assert_called_once()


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

    assert (
        deployment["get_image"].call_count == 3
    )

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

    deployment[
        "get_image"
    ].return_value = OTHER_IMAGE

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