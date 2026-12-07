"""Model approval and promotion decisions."""

import math
from dataclasses import dataclass

from ml.train import load_policy


@dataclass(frozen=True)
class PromotionDecision:
    approved: bool
    reason: str
    improvement_pct: float | None = None


def decide_promotion(
    candidate_rmse,
    champion_rmse,
):
    """Apply the frozen quality gates."""

    policy = load_policy()

    ceiling = policy["rmse_ceiling"]
    minimum = policy["min_relative_improvement_pct"]

    if (
        not math.isfinite(ceiling)
        or ceiling <= 0
        or not math.isfinite(minimum)
        or not 0 < minimum <= 100
    ):
        raise ValueError("Invalid quality-gate configuration.")

    if not math.isfinite(candidate_rmse) or candidate_rmse < 0:
        return PromotionDecision(
            False,
            "invalid_candidate_rmse",
        )

    if candidate_rmse > ceiling:
        return PromotionDecision(
            False,
            "quality_ceiling_exceeded",
        )

    # Initial release: no existing champion.
    if champion_rmse is None:
        return PromotionDecision(
            True,
            "baseline_approved",
        )

    if not math.isfinite(champion_rmse) or champion_rmse < 0:
        return PromotionDecision(
            False,
            "invalid_champion_rmse",
        )

    if champion_rmse == 0:
        return PromotionDecision(
            False,
            "champion_rmse_is_zero",
        )

    improvement = (
        (champion_rmse - candidate_rmse)
        / champion_rmse
    ) * 100

    if improvement < minimum and not math.isclose(
        improvement,
        minimum,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        return PromotionDecision(
            False,
            "insufficient_improvement",
            improvement,
        )

    return PromotionDecision(
        True,
        "candidate_approved",
        improvement,
    )