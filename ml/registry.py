"""Reusable MLflow model registry operations."""

import mlflow
import pandas as pd
from mlflow.sklearn import load_model

from common.config import FEATURES, SMOKE_INPUT
from ml.evaluate import predict_co
from ml.promotion import decide_promotion

MODEL_NAME = "EmissionLens-CO"
CHAMPION_ALIAS = "champion"


def _require_ready(version):
    """Reject versions that are not ready for inference."""
    if version.status != "READY":
        raise RuntimeError("Model version is not ready")

    return version


def _require_approved(version):
    """Reject unapproved versions."""
    _require_ready(version)

    if version.tags.get("approval_status") != "approved":
        raise RuntimeError("Model version is not approved")

    if not version.run_id:
        raise RuntimeError("Model version has no source run")

    if version.tags.get("source_run_id") != version.run_id:
        raise RuntimeError("Model version lineage mismatch")

    return version


def _load_checked_model(model_name, version):
    """Load an exact version and verify its inference contract."""
    model_uri = f"models:/{model_name}/{version}"

    model = load_model(model_uri)

    if list(getattr(model, "feature_names_in_", [])) != list(FEATURES):
        raise RuntimeError("Unexpected model features")

    sample = pd.DataFrame([SMOKE_INPUT], columns=FEATURES)

    # predict_co validates the output and clips negative predictions.
    predict_co(model, sample)

    return model


def resolve_champion(client, model_name=MODEL_NAME):
    """Resolve the current champion to an approved concrete version."""
    version = client.get_model_version_by_alias(
        model_name,
        CHAMPION_ALIAS,
    )

    return _require_approved(version)


def load_approved_version(client, version, model_name=MODEL_NAME):
    """Load a previously approved model version."""
    registered = client.get_model_version(
        model_name,
        str(version),
    )

    _require_approved(registered)

    return _load_checked_model(
        model_name,
        registered.version,
    )


def load_champion(client, model_name=MODEL_NAME):
    """Return champion metadata and its validated model artifact."""
    champion = resolve_champion(client, model_name)

    model = load_approved_version(
        client,
        champion.version,
        model_name,
    )

    return champion, model


def register_candidate(
    client,
    run_id,
    *,
    champion_rmse,
    expected_champion_version,
    model_name=MODEL_NAME,
):
    """Register a passing candidate without changing the champion."""
    champion = resolve_champion(client, model_name)

    if str(champion.version) != str(expected_champion_version):
        raise RuntimeError("Champion changed during evaluation")

    if champion_rmse is None:
        raise RuntimeError("Champion evaluation is required")

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":
        raise RuntimeError("Candidate training run is not finished")

    if run.data.tags.get("quality_gate_passed") != "true":
        raise RuntimeError("Candidate did not pass its quality gates")

    if run.data.tags.get("decision_reason") != "candidate_approved":
        raise RuntimeError("Candidate approval decision is missing")

    dataset_version = run.data.params.get("dataset_version")

    if dataset_version not in {"v1", "v2"}:
        raise RuntimeError("Invalid candidate dataset version")

    candidate_rmse = run.data.metrics.get("rmse")

    if candidate_rmse is None:
        raise RuntimeError("Candidate RMSE is missing")

    decision = decide_promotion(
        candidate_rmse,
        champion_rmse,
    )

    if not decision.approved:
        raise RuntimeError(
            f"Candidate rejected: {decision.reason}"
        )

    model_uri = run.data.tags.get("model_uri", "")

    if not model_uri.startswith("models:/m-"):
        raise RuntimeError("Invalid logged model URI")

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=model_name,
        await_registration_for=300,
    )

    version = client.get_model_version(
        model_name,
        registered.version,
    )

    _require_ready(version)

    if version.run_id != run_id:
        raise RuntimeError("Registered candidate lineage mismatch")

    # Verify inference before marking the version approved.
    _load_checked_model(model_name, version.version)

    tags = {
        "dataset_version": dataset_version,
        "source_run_id": run_id,
        "rmse": str(candidate_rmse),
        "approval_reason": decision.reason,
        "previous_champion": str(champion.version),
        "improvement_pct": str(decision.improvement_pct),
        "approval_status": "approved",
    }

    for key, value in tags.items():
        client.set_model_version_tag(
            model_name,
            version.version,
            key,
            value,
        )

    return str(version.version)


def switch_champion(
    client,
    target_version,
    *,
    expected_current_version,
    model_name=MODEL_NAME,
):
    """Switch to an approved version after validating its artifact."""
    current = resolve_champion(client, model_name)

    if str(current.version) != str(expected_current_version):
        raise RuntimeError("Unexpected current champion")

    target_version = str(target_version)

    # Validate approval, lineage, feature order and inference.
    load_approved_version(
        client,
        target_version,
        model_name,
    )

    # Recheck immediately before modifying the alias.
    current = resolve_champion(client, model_name)

    if str(current.version) != str(expected_current_version):
        raise RuntimeError("Champion changed before alias update")

    if str(current.version) != target_version:
        client.set_registered_model_alias(
            model_name,
            CHAMPION_ALIAS,
            target_version,
        )

    updated = resolve_champion(client, model_name)

    if str(updated.version) != target_version:
        raise RuntimeError("Champion alias verification failed")

    return updated