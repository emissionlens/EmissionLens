"""Continuous training trigger policy."""

import math
from dataclasses import dataclass

from ml.train import load_policy


@dataclass(frozen=True)
class RetrainingDecision:
    required: bool
    reason: str


def decide_retraining(
    *,
    dataset_hash,
    champion_dataset_hash,
    champion_rmse,
):
    """Decide whether a validated release requires retraining."""

    if not isinstance(dataset_hash, str) or not dataset_hash.strip():
        raise ValueError("Dataset hash is missing")

    if (
        not isinstance(champion_dataset_hash, str)
        or not champion_dataset_hash.strip()
    ):
        raise ValueError("Champion dataset hash is missing")

    if not math.isfinite(champion_rmse) or champion_rmse < 0:
        raise ValueError("Invalid champion RMSE")

    policy = load_policy()
    ceiling = float(policy["rmse_ceiling"])

    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Invalid RMSE ceiling")

    if dataset_hash != champion_dataset_hash:
        return RetrainingDecision(
            required=True,
            reason="new_dataset_version",
        )

    if champion_rmse > ceiling:
        return RetrainingDecision(
            required=True,
            reason="champion_performance_degraded",
        )

    return RetrainingDecision(
        required=False,
        reason="champion_performance_acceptable",
    )