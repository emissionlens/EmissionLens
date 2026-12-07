"""Continuous training CLI and decision evidence."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from ml.continuous_training import prepare_candidate
from ml.ct_release import execute_release
from ml.registry import MODEL_NAME
from ml.train_baseline import get_git_sha
from scripts.render_release import RenderRelease

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "EmissionLens-CO"
RELEASE_DIR = "data/releases/row-provenance-v1"


def fetch_release(dataset_version):
    """Fetch the selected training and evaluation DVC snapshots."""

    if dataset_version not in {"v1", "v2"}:
        raise ValueError("Unsupported dataset version")

    targets = [
        f"{RELEASE_DIR}/{dataset_version}.csv.dvc",
        f"{RELEASE_DIR}/eval_2015.csv.dvc",
    ]

    subprocess.run(
        [sys.executable, "-m", "dvc", "pull", *targets],
        cwd=ROOT,
        check=True,
    )


def write_decision(output_dir, result):
    """Persist structured decision evidence without credentials."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    destination = output_dir / "decision.json"

    destination.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    return destination


def log_decision(client, run_id, result):
    """Record the final CT outcome in the MLflow audit run."""

    for key in (
        "dataset_version",
        "git_sha",
        "dvc_hash",
        "eval_dvc_hash",
        "mode",
    ):
        value = result.get(key)

        if value is not None:
            client.log_param(run_id, key, value)

    for key in (
        "decision",
        "validation",
        "retrained",
        "retraining_reason",
        "champion_before",
        "champion_after",
        "registered_version",
        "live_verified",
        "recovery_attempted",
        "recovery_succeeded",
        "failure_type",
    ):
        value = result.get(key)

        if value is not None:
            client.set_tag(run_id, key, str(value))

    for key, value in result.get(
        "champion_metrics", {}
    ).items():
        client.log_metric(
            run_id,
            f"champion_{key}",
            value,
        )

    candidate = result.get("candidate")

    if candidate:
        candidate_run_id = candidate["run_id"]

        client.set_tag(
            run_id,
            "candidate_run_id",
            candidate_run_id,
        )

        client.set_tag(
            candidate_run_id,
            "ct_audit_run_id",
            run_id,
        )

        client.set_tag(
            candidate_run_id,
            "ct_decision",
            result["decision"],
        )

        for key in ("champion_after", "registered_version"):
            value = result.get(key)

            if value is not None:
                client.set_tag(
                    candidate_run_id,
                    key,
                    str(value),
                )

        for key, value in candidate["metrics"].items():
            client.log_metric(
                run_id,
                f"candidate_{key}",
                value,
            )

    client.log_dict(
        run_id,
        result,
        "decision.json",
    )


def run_ct(
    client,
    dataset_version,
    *,
    git_sha,
    output_dir,
    experiment_id,
    model_name=MODEL_NAME,
    redeploy=None,
    verify_live=None,
):
    """Execute CT and preserve evidence of success or failure."""

    if dataset_version not in {"v1", "v2"}:
        raise ValueError("Unsupported dataset version")

    if (redeploy is None) != (verify_live is None):
        raise ValueError(
            "Both deployment callbacks are required"
        )

    mode = (
        "prepare_only"
        if redeploy is None
        else "release"
    )

    output_dir = Path(output_dir)

    if (output_dir / "decision.json").exists():
        raise RuntimeError(
            "Use a fresh output directory for each CT run"
        )

    result = {
        "dataset_version": dataset_version,
        "git_sha": git_sha,
        "mode": mode,
        "audit_run_id": None,
        "validation": "not_confirmed",
        "retrained": None,
        "champion_before": None,
        "champion_after": None,
        "candidate": None,
        "decision": "ct_started",
        "success": False,
        "live_verified": False,
        "failure_type": None,
    }

    run_id = None
    stage = "audit_start"

    try:
        # Create a separate audit run, not a fluent active run.
        audit = client.create_run(
            experiment_id,
            run_name=f"ct-{dataset_version}",
        )

        run_id = audit.info.run_id
        result["audit_run_id"] = run_id

        stage = "dataset_fetch"
        fetch_release(dataset_version)

        stage = "candidate_preparation"

        prepared = prepare_candidate(
            client,
            dataset_version,
            git_sha=git_sha,
            model_name=model_name,
            experiment_name=EXPERIMENT_NAME,
        )

        result.update(prepared)

        if mode == "release":
            stage = "release"

            released = execute_release(
                client,
                prepared,
                redeploy=redeploy,
                verify_live=verify_live,
                model_name=model_name,
            )

            result.update(released)

        else:
            # Successful preparation is not a live deployment.
            result["success"] = True
            result["live_verified"] = False

    except Exception as exc:
        result["success"] = False
        result["decision"] = f"{stage}_failed"
        result["failure_type"] = type(exc).__name__

        if stage == "release":
            result["champion_after"] = None

    # Save local evidence before attempting remote logging.
    write_decision(output_dir, result)

    if run_id is not None:
        try:
            log_decision(client, run_id, result)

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
                    "Unable to finalize the MLflow audit run",
                    file=sys.stderr,
                )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="EmissionLens continuous training"
    )

    parser.add_argument(
        "--dataset-version",
        required=True,
        choices=["v1", "v2"],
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
        help="Evaluate and train without changing champion",
    )

    mode.add_argument(
        "--release",
        action="store_true",
        help="Execute CT with verified deployment and recovery",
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

    result = run_ct(
        client,
        args.dataset_version,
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