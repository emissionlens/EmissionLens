"""Guarded standalone model rollback."""

from ml.registry import (
    MODEL_NAME,
    load_approved_version,
    resolve_champion,
    switch_champion,
)


def rollback_model(
    client,
    target_version,
    *,
    reason,
    redeploy,
    verify_live,
    model_name=MODEL_NAME,
):
    """Restore an approved model and verify the live deployment."""

    target = str(target_version)

    if not target.isdigit() or int(target) < 1:
        raise ValueError("Invalid target model version")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Rollback reason is required")

    current = resolve_champion(client, model_name)
    before = str(current.version)

    # Validate the target before modifying the champion alias.
    load_approved_version(
        client,
        target,
        model_name=model_name,
    )

    result = {
        "operation": "rollback",
        "reason": reason.strip(),
        "model_name": model_name,
        "champion_before": before,
        "target_version": target,
        "champion_after": before,
        "alias_changed": False,
        "live_verified": False,
        "success": False,
        "decision": "rollback_started",
        "failure_type": None,
    }

    try:
        switch_champion(
            client,
            target,
            expected_current_version=before,
            model_name=model_name,
        )

        result["alias_changed"] = before != target
        result["champion_after"] = target

        redeploy(target)

        if verify_live(target) is not True:
            raise RuntimeError("Live rollback verification failed")

        confirmed = resolve_champion(client, model_name)

        if str(confirmed.version) != target:
            raise RuntimeError("Champion changed during rollback")

        result["live_verified"] = True
        result["success"] = True
        result["decision"] = "rollback_verified"

    except Exception as exc:
        result["decision"] = "rollback_failed"
        result["failure_type"] = type(exc).__name__

        try:
            observed = resolve_champion(client, model_name)
            result["champion_after"] = str(observed.version)
            result["alias_changed"] = (
                str(observed.version) != before
            )

        except Exception:
            result["champion_after"] = None
            result["alias_changed"] = None

    return result