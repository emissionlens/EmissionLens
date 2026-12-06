"""Guarded CT promotion and deployment recovery."""

from copy import deepcopy

from ml.registry import (
    MODEL_NAME,
    register_candidate,
    resolve_champion,
    switch_champion,
)


def _verify_live(verify_live, version):
    """Require explicit confirmation of the live model version."""
    if verify_live(str(version)) is not True:
        raise RuntimeError("Live model verification failed")


def _current_version(client, model_name):
    """Resolve the current approved champion version."""
    champion = resolve_champion(client, model_name)
    return str(champion.version)


def _validate_candidate(client, result):
    """Verify candidate evidence against the completed MLflow run."""
    candidate = result.get("candidate")

    if not candidate or candidate.get("approved") is not True:
        raise RuntimeError("Candidate is not approved")

    run = client.get_run(candidate["run_id"])

    if run.info.status != "FINISHED":
        raise RuntimeError("Candidate run is not finished")

    expected_params = {
        "dataset_version": result["dataset_version"],
        "git_sha": result["git_sha"],
        "dvc_hash": result["dvc_hash"],
        "eval_dvc_hash": result["eval_dvc_hash"],
    }

    for key, expected in expected_params.items():
        if run.data.params.get(key) != expected:
            raise RuntimeError(f"Candidate metadata mismatch: {key}")

    expected_tags = {
        "quality_gate_passed": "true",
        "decision_reason": "candidate_approved",
        "champion_before": str(result["champion_before"]),
        "model_uri": candidate["model_uri"],
    }

    for key, expected in expected_tags.items():
        if run.data.tags.get(key) != expected:
            raise RuntimeError(f"Candidate tag mismatch: {key}")

    if run.data.metrics.get("rmse") != candidate["metrics"]["rmse"]:
        raise RuntimeError("Candidate RMSE mismatch")

    if run.data.metrics.get("champion_rmse") != result[
        "champion_metrics"
    ]["rmse"]:
        raise RuntimeError("Champion RMSE mismatch")


def execute_release(
    client,
    prepared,
    *,
    redeploy,
    verify_live,
    model_name=MODEL_NAME,
):
    """Promote an eligible candidate and recover on deployment failure.

    redeploy(version) must trigger deployment or model refresh.
    verify_live(version) must return True only after a successful
    live prediction using the expected version.

    Production callers must serialize registry mutations.
    """

    result = deepcopy(prepared)

    if result.get("validation") != "passed":
        raise RuntimeError("Dataset validation is required")

    before = str(result["champion_before"])

    if str(result["champion_after"]) != before:
        raise RuntimeError("Unexpected prepared champion state")

    decision = result["decision"]

    if decision not in {
        "champion_retained",
        "candidate_rejected",
        "candidate_eligible",
    }:
        raise RuntimeError("Unsupported CT decision")

    result.update({
        "success": False,
        "registered_version": None,
        "live_verified": False,
        "recovery_attempted": False,
        "recovery_succeeded": False,
        "failure_type": None,
        "recovery_failure_type": None,
    })

    # 1. Verify that the original champion is still active.
    if _current_version(client, model_name) != before:
        raise RuntimeError("Champion changed before release")

    # 2. Confirm the original live deployment is healthy.
    try:
        _verify_live(verify_live, before)
    except Exception as exc:
        result["decision"] = "preflight_failed"
        result["failure_type"] = type(exc).__name__
        return result

    # 3. Retention requires no registry mutation.
    if decision in {"champion_retained", "candidate_rejected"}:
        result["success"] = True
        result["live_verified"] = True
        return result

    # 4. Verify candidate evidence.
    _validate_candidate(client, result)

    candidate = result["candidate"]
    target = None

    # 5. Register the passing candidate.
    try:
        target = register_candidate(
            client,
            candidate["run_id"],
            champion_rmse=result["champion_metrics"]["rmse"],
            expected_champion_version=before,
            model_name=model_name,
        )

        target = str(target)
        result["registered_version"] = target

    except Exception as exc:
        result["decision"] = "registration_failed"
        result["failure_type"] = type(exc).__name__
        return result

    # 6. Promote and verify the live deployment.
    try:
        switch_champion(
            client,
            target,
            expected_current_version=before,
            model_name=model_name,
        )

        redeploy(target)
        _verify_live(verify_live, target)

        if _current_version(client, model_name) != target:
            raise RuntimeError("Champion changed after deployment")

        result["champion_after"] = target
        result["decision"] = "candidate_promoted"
        result["success"] = True
        result["live_verified"] = True

        return result

    except Exception as exc:
        result["failure_type"] = type(exc).__name__

    # 7. Recover the previously approved champion.
    result["recovery_attempted"] = True
    result["champion_after"] = None

    try:
        current = _current_version(client, model_name)

        if current == target:
            switch_champion(
                client,
                before,
                expected_current_version=target,
                model_name=model_name,
            )

        elif current != before:
            raise RuntimeError("Unexpected champion during recovery")

        redeploy(before)
        _verify_live(verify_live, before)

        if _current_version(client, model_name) != before:
            raise RuntimeError("Recovered champion mismatch")

        result["champion_after"] = before
        result["decision"] = "promotion_failed_recovered"
        result["recovery_succeeded"] = True
        result["live_verified"] = True

    except Exception as exc:
        result["decision"] = "recovery_failed"
        result["recovery_failure_type"] = type(exc).__name__

        try:
            result["champion_after"] = _current_version(
                client,
                model_name,
            )
        except Exception:
            result["champion_after"] = None

    return result