"""Tests for CT execution and decision evidence."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ml import ct_cli


@pytest.fixture
def setup_cli(monkeypatch, tmp_path):
    client = MagicMock()

    client.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id="audit-run")
    )

    prepared = {
        "dataset_version": "v1",
        "git_sha": "test-commit",
        "dvc_hash": "hash-v1",
        "eval_dvc_hash": "hash-eval",
        "validation": "passed",
        "retrained": False,
        "retraining_reason": (
            "champion_performance_acceptable"
        ),
        "champion_before": "1",
        "champion_after": "1",
        "champion_metrics": {
            "rmse": 1.55,
            "mae": 0.95,
            "r2": 0.51,
        },
        "candidate": None,
        "decision": "champion_retained",
    }

    fetch = MagicMock()
    prepare = MagicMock(return_value=prepared)
    release = MagicMock()

    monkeypatch.setattr(
        ct_cli,
        "fetch_release",
        fetch,
    )

    monkeypatch.setattr(
        ct_cli,
        "prepare_candidate",
        prepare,
    )

    monkeypatch.setattr(
        ct_cli,
        "execute_release",
        release,
    )

    return SimpleNamespace(
        client=client,
        prepared=prepared,
        fetch=fetch,
        prepare=prepare,
        release=release,
        output_dir=tmp_path,
    )


def run_cli(setup, **kwargs):
    return ct_cli.run_ct(
        setup.client,
        "v1",
        git_sha="test-commit",
        output_dir=setup.output_dir,
        experiment_id="1",
        **kwargs,
    )


def test_retention_is_logged(setup_cli):
    result = run_cli(setup_cli)

    assert result["success"]
    assert result["decision"] == "champion_retained"
    assert result["champion_after"] == "1"
    assert result["mode"] == "prepare_only"

    setup_cli.client.log_dict.assert_called_once()

    setup_cli.client.set_terminated.assert_called_once_with(
        "audit-run",
        status="FINISHED",
    )


def test_decision_json_is_saved(setup_cli):
    result = run_cli(setup_cli)

    path = setup_cli.output_dir / "decision.json"

    assert path.exists()

    saved = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert saved == result


def test_prepare_only_never_releases(setup_cli):
    result = run_cli(setup_cli)

    assert result["mode"] == "prepare_only"
    assert not result["live_verified"]

    setup_cli.release.assert_not_called()

    setup_cli.client.set_registered_model_alias.assert_not_called()


def test_failed_fetch_stops_training(setup_cli):
    setup_cli.fetch.side_effect = RuntimeError(
        "Download unavailable"
    )

    result = run_cli(setup_cli)

    assert not result["success"]
    assert result["decision"] == "dataset_fetch_failed"

    setup_cli.prepare.assert_not_called()
    setup_cli.release.assert_not_called()

    assert (
        setup_cli.output_dir / "decision.json"
    ).exists()


def test_failed_preparation_stops_release(setup_cli):
    setup_cli.prepare.side_effect = ValueError(
        "Invalid dataset"
    )

    result = run_cli(setup_cli)

    assert not result["success"]

    assert result["decision"] == (
        "candidate_preparation_failed"
    )

    setup_cli.release.assert_not_called()

    setup_cli.client.set_terminated.assert_called_once_with(
        "audit-run",
        status="FAILED",
    )


def test_failed_audit_start_stops_pipeline(setup_cli):
    setup_cli.client.create_run.side_effect = RuntimeError(
        "Tracking unavailable"
    )

    result = run_cli(setup_cli)

    assert not result["success"]
    assert result["decision"] == "audit_start_failed"

    setup_cli.fetch.assert_not_called()
    setup_cli.prepare.assert_not_called()


def test_logging_failure_preserves_local_evidence(setup_cli):
    setup_cli.client.log_dict.side_effect = RuntimeError(
        "Artifact logging unavailable"
    )

    result = run_cli(setup_cli)

    assert not result["success"]
    assert result["audit_logging_failed"]

    saved = json.loads(
        (
            setup_cli.output_dir / "decision.json"
        ).read_text(encoding="utf-8")
    )

    assert saved["audit_logging_failed"]

    assert saved["champion_after"] == "1"


def test_release_requires_both_callbacks(setup_cli):
    with pytest.raises(
        ValueError,
        match="Both deployment callbacks",
    ):
        run_cli(
            setup_cli,
            redeploy=MagicMock(),
        )

    setup_cli.fetch.assert_not_called()


def test_release_result_is_preserved(setup_cli):
    setup_cli.release.return_value = {
        **setup_cli.prepared,
        "success": False,
        "decision": "promotion_failed_recovered",
        "recovery_attempted": True,
        "recovery_succeeded": True,
        "live_verified": True,
    }

    result = run_cli(
        setup_cli,
        redeploy=MagicMock(),
        verify_live=MagicMock(),
    )

    assert not result["success"]
    assert result["mode"] == "release"
    assert result["recovery_succeeded"]

    assert result["decision"] == (
        "promotion_failed_recovered"
    )


def test_existing_decision_is_not_overwritten(setup_cli):
    run_cli(setup_cli)

    with pytest.raises(
        RuntimeError,
        match="fresh output directory",
    ):
        run_cli(setup_cli)

    assert setup_cli.fetch.call_count == 1


def test_candidate_run_is_linked_to_audit(setup_cli):
    setup_cli.prepared.update({
        "retrained": True,
        "decision": "candidate_eligible",
        "candidate": {
            "run_id": "candidate-run",
            "metrics": {"rmse": 1.40},
            "approved": True,
        },
    })

    result = run_cli(setup_cli)

    assert result["success"]

    setup_cli.client.set_tag.assert_any_call(
        "candidate-run",
        "ct_audit_run_id",
        "audit-run",
    )

    setup_cli.client.set_tag.assert_any_call(
        "audit-run",
        "candidate_run_id",
        "candidate-run",
    )
    
@pytest.fixture
def main_setup(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "https://example.mlflow.test",
    )

    adapter = MagicMock()
    factory = MagicMock(return_value=adapter)
    client = MagicMock()

    runner = MagicMock(
        return_value={"success": True}
    )

    monkeypatch.setattr(
        ct_cli,
        "RenderRelease",
        factory,
    )

    monkeypatch.setattr(
        ct_cli,
        "MlflowClient",
        MagicMock(return_value=client),
    )

    monkeypatch.setattr(
        ct_cli,
        "get_git_sha",
        lambda: "test-commit",
    )

    monkeypatch.setattr(
        ct_cli.mlflow,
        "set_tracking_uri",
        MagicMock(),
    )

    monkeypatch.setattr(
        ct_cli.mlflow,
        "set_registry_uri",
        MagicMock(),
    )

    monkeypatch.setattr(
        ct_cli.mlflow,
        "set_experiment",
        MagicMock(
            return_value=SimpleNamespace(
                experiment_id="1"
            )
        ),
    )

    monkeypatch.setattr(
        ct_cli,
        "run_ct",
        runner,
    )

    return SimpleNamespace(
        adapter=adapter,
        factory=factory,
        client=client,
        runner=runner,
        arguments=[
            "ct_cli",
            "--dataset-version",
            "v2",
            "--output-dir",
            str(tmp_path),
        ],
    )


def test_main_prepare_only_avoids_render(
    main_setup,
    monkeypatch,
):
    monkeypatch.setattr(
        ct_cli.sys,
        "argv",
        main_setup.arguments + ["--prepare-only"],
    )

    ct_cli.main()

    main_setup.factory.assert_not_called()

    kwargs = main_setup.runner.call_args.kwargs

    assert kwargs["redeploy"] is None
    assert kwargs["verify_live"] is None


def test_main_release_connects_callbacks(
    main_setup,
    monkeypatch,
):
    monkeypatch.setattr(
        ct_cli.sys,
        "argv",
        main_setup.arguments + ["--release"],
    )

    ct_cli.main()

    main_setup.factory.assert_called_once()

    kwargs = main_setup.runner.call_args.kwargs

    assert (
        kwargs["redeploy"]
        is main_setup.adapter.redeploy
    )

    assert (
        kwargs["verify_live"]
        is main_setup.adapter.verify_live
    )

    assert main_setup.runner.call_args.args == (
        main_setup.client,
        "v2",
    )


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--prepare-only", "--release"],
    ],
)
def test_main_requires_exactly_one_mode(
    main_setup,
    monkeypatch,
    flags,
):
    monkeypatch.setattr(
        ct_cli.sys,
        "argv",
        main_setup.arguments + flags,
    )

    with pytest.raises(SystemExit) as error:
        ct_cli.main()

    assert error.value.code == 2

    main_setup.factory.assert_not_called()
    main_setup.runner.assert_not_called()


def test_main_failed_deployment_setup_stops_ct(
    main_setup,
    monkeypatch,
):
    monkeypatch.setattr(
        ct_cli.sys,
        "argv",
        main_setup.arguments + ["--release"],
    )

    main_setup.factory.side_effect = RuntimeError(
        "Cannot identify live image"
    )

    with pytest.raises(
        RuntimeError,
        match="Cannot identify live image",
    ):
        ct_cli.main()

    main_setup.runner.assert_not_called()


def test_main_failed_release_exits_nonzero(
    main_setup,
    monkeypatch,
):
    monkeypatch.setattr(
        ct_cli.sys,
        "argv",
        main_setup.arguments + ["--release"],
    )

    main_setup.runner.return_value = {
        "success": False,
        "decision": "promotion_failed_recovered",
    }

    with pytest.raises(SystemExit) as error:
        ct_cli.main()

    assert error.value.code == 1