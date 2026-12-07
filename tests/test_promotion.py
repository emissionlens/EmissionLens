"""Tests for the frozen model promotion policy."""

import pytest

from ml.promotion import decide_promotion


@pytest.mark.parametrize(
    "candidate, champion, approved, reason",
    [
        (1.8, None, True, "baseline_approved"),
        (2.0, None, True, "baseline_approved"),
        (2.1, None, False, "quality_ceiling_exceeded"),
        (1.7, 1.8, True, "candidate_approved"),
        (1.96, 2.0, True, "candidate_approved"),
        (1.79, 1.8, False, "insufficient_improvement"),
        (1.8, 1.8, False, "insufficient_improvement"),
        (1.9, 1.8, False, "insufficient_improvement"),
        (2.1, 2.5, False, "quality_ceiling_exceeded"),
        (1.0, 0.0, False, "champion_rmse_is_zero"),
        (-1.0, 1.8, False, "invalid_candidate_rmse"),
        (float("nan"), 1.8, False, "invalid_candidate_rmse"),
        (float("inf"), 1.8, False, "invalid_candidate_rmse"),
        (1.0, -1.0, False, "invalid_champion_rmse"),
        (1.0, float("nan"), False, "invalid_champion_rmse"),
        (1.0, float("inf"), False, "invalid_champion_rmse"),
    ],
)
def test_promotion_decisions(
    candidate,
    champion,
    approved,
    reason,
):
    decision = decide_promotion(candidate, champion)

    assert decision.approved is approved
    assert decision.reason == reason


def test_improvement_calculation():
    decision = decide_promotion(1.7, 1.8)

    assert decision.improvement_pct == pytest.approx(
        5.5555556
    )