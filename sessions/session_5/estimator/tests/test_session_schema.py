"""SessionEstimationResult: the code computes the totals (network-free)."""

import pytest
from pydantic import ValidationError

from app.schemas.estimation import EstimationResult
from app.schemas.session import SessionEstimationResult


def _phase(name: str, weeks: int, cost: int) -> dict:
    return {"name": name, "duration_weeks": weeks, "cost_eur": cost, "summary": "Some work."}


def _data(phases: list[dict], **over) -> dict:
    base = {
        "summary": "A booking platform for clinics.",
        "confidence_pct": 70,
        "phases": phases,
        "total_duration_weeks": 5,
        "total_cost_eur": 20000,
    }
    return {**base, **over}


def test_wrong_totals_are_replaced_by_the_sums():
    data = _data([_phase("A", 2, 10000), _phase("B", 3, 5000)])

    result = SessionEstimationResult.model_validate(data)

    assert result.total_cost_eur == 15000
    assert result.total_duration_weeks == 5


def test_totals_are_computed_even_when_missing_or_wrong_weeks():
    data = _data([_phase("A", 2, 10000), _phase("B", 3, 5000)], total_duration_weeks=40)
    del data["total_cost_eur"]

    result = SessionEstimationResult.model_validate(data)

    assert (result.total_cost_eur, result.total_duration_weeks) == (15000, 5)


def test_session_4_base_model_still_rejects_the_same_dict():
    data = _data([_phase("A", 2, 10000), _phase("B", 3, 5000)])

    with pytest.raises(ValidationError, match="does not match total_cost_eur"):
        EstimationResult.model_validate(data)


def test_out_of_scope_placeholder_validates_to_zero_cost_one_week():
    data = _data(
        [_phase("Not estimated", 1, 0)],
        summary="Out of scope: not enough information to estimate.",
        confidence_pct=20,
        total_cost_eur=999,
        total_duration_weeks=7,
    )

    result = SessionEstimationResult.model_validate(data)

    assert (result.total_cost_eur, result.total_duration_weeks) == (0, 1)


def test_phase_instances_are_summed_too():
    phases = EstimationResult.model_validate(
        _data([_phase("A", 2, 10000)], total_cost_eur=10000, total_duration_weeks=2)
    ).phases

    result = SessionEstimationResult.model_validate(
        _data(phases, total_cost_eur=1, total_duration_weeks=1)
    )

    assert (result.total_cost_eur, result.total_duration_weeks) == (10000, 2)


def test_sum_over_104_weeks_still_fails_the_field_bound():
    data = _data([_phase(f"P{i}", 20, 1000) for i in range(6)])  # 120 weeks

    with pytest.raises(ValidationError, match="total_duration_weeks"):
        SessionEstimationResult.model_validate(data)


def test_non_numeric_value_is_left_to_normal_validation():
    data = _data([_phase("A", 2, 10000)])
    data["phases"][0]["cost_eur"] = "lots"

    with pytest.raises(ValidationError, match="cost_eur"):
        SessionEstimationResult.model_validate(data)
