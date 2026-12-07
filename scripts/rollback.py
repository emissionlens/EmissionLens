"""Standalone rollback execution and audit evidence."""

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from ml.ct_cli import write_decision
from ml.registry import (
    MODEL_NAME,
    load_approved_version,
    resolve_champion,
)
from ml.rollback import rollback_model
from ml.train_baseline import get_git_sha
from scripts.render_release import RenderRelease

EXPERIMENT_NAME = "EmissionLens-CO"


def log_rollback(client, run_id, result):
    """Persist rollback parameters, outcome and evidence."""

    for key in (
        "git_sha",
        "model_name",
        "target_version",
        "reason",
        "mode",
    ):
        client.log_param(run_id, key, result[key])

    for key in (
        "operation",
        "decision",
        "champion_before",
        "champion_after",
        "alias_changed",
        "live_verified",
        "success",
        "failure_type",
    ):
        value = result.get(key)

        if value is not None:
            client.set_tag(run_id, key, str(value))

    client.log_dict(
        run_id,
        result,
        "decision.json",
    )


def run_rollback(
    client,
    target_version,
    *,
    reason,
    git_sha,
    output_dir,
    experiment_id,
    model_name=MODEL_NAME,
    redeploy=None,
    verify_live=None,
):
    """Execute or prepare rollback with persistent audit evidence."""

    target = str(target_version)

    if not target.isascii() or not target.isdigit() or int(target) < 1:
        raise ValueError("Invalid target model version")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Rollback reason is required")

    if (redeploy is None) != (verify_live is None):
        raise ValueError("Both deployment callbacks are required")

    output_dir = Path(output_dir)

    if (output_dir / "decision.json").exists():
        raise RuntimeError("Use a fresh output directory")

    mode = (
        "prepare_only"
        if redeploy is None
        else "release"
    )

    result = {
        "operation": "rollback",
        "mode": mode,
        "reason": reason.strip(),
        "git_sha": git_sha,
        "model_name": model_name,
        "target_version": target,
        "audit_run_id": None,
        "champion_before": None,
        "champion_after": None,
        "alias_changed": False,
        "live_verified": False,
        "success": False,
        "decision": "rollback_started",
        "failure_type": None,
    }

    run_id = None
    stage = "audit_start"

    try:
        audit = client.create_run(
            experiment_id,
            run_name=f"rollback-to-v{target}",
        )

        run_id = audit.info.run_id
        result["audit_run_id"] = run_id

        stage = "target_validation"

        if mode == "prepare_only":
            current = resolve_champion(
                client,
                model_name,
            )

            before = str(current.version)

            result["champion_before"] = before
            result["champion_after"] = before

            load_approved_version(
                client,
                target,
                model_name=model_name,
            )

            confirmed = resolve_champion(
                client,
                model_name,
            )

            result["champion_after"] = str(
                confirmed.version
            )

            if result["champion_after"] != before:
                raise RuntimeError(
                    "Champion changed during preparation"
                )

            result["decision"] = "rollback_target_verified"
            result["success"] = True

        else:
            stage = "rollback_execution"

            released = rollback_model(
                client,
                target,
                reason=reason,
                redeploy=redeploy,
                verify_live=verify_live,
                model_name=model_name,
            )

            result.update(released)

    except Exception as exc:
        result["success"] = False
        result["decision"] = f"{stage}_failed"
        result["failure_type"] = type(exc).__name__

        if stage == "rollback_execution":
            result["champion_after"] = None
            result["alias_changed"] = None

    # Preserve local evidence before remote logging.
    write_decision(output_dir, result)

    if run_id is not None:
        try:
            log_rollback(
                client,
                run_id,
                result,
            )

            client.set_terminated(
                run_id,
                status=(
                    "FINISHED"
                    if result["success"]
                    else "FAILED"
                ),
            )

        except Exception as exc:
            result["success"] = False
            result["audit_logging_failed"] = True
            result["audit_failure_type"] = type(exc).__name__

            write_decision(output_dir, result)

            try:
                client.set_terminated(
                    run_id,
                    status="FAILED",
                )
            except Exception:
                print(
                    "Unable to finalize rollback audit run",
                    file=sys.stderr,
                )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="EmissionLens guarded model rollback"
    )

    parser.add_argument(
        "--to-version",
        required=True,
    )

    parser.add_argument(
        "--reason",
        required=True,
        help="Rollback justification; do not include credentials",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate target without changing champion",
    )

    mode.add_argument(
        "--release",
        action="store_true",
        help="Restore an approved model and verify live deployment",
    )

    args = parser.parse_args()

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", ""
    )

    if not tracking_uri.startswith("https://"):
        raise RuntimeError(
            "Configure the shared HTTPS MLflow URI"
        )

    git_sha = get_git_sha()

    redeploy = None
    verify_live = None

    if args.release:
        deployment = RenderRelease()

        redeploy = deployment.redeploy
        verify_live = deployment.verify_live

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    experiment = mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    client = MlflowClient()

    result = run_rollback(
        client,
        args.to_version,
        reason=args.reason,
        git_sha=git_sha,
        output_dir=args.output_dir,
        experiment_id=experiment.experiment_id,
        redeploy=redeploy,
        verify_live=verify_live,
    )

    print(json.dumps(result, indent=2))

    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()