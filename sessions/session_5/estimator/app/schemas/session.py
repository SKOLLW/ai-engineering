"""Schemas for the conversational session endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, model_validator

from app.schemas.estimation import EstimationResult
from app.sessions import ProjectMetadata


class SessionCreated(BaseModel):
    """Response of POST /sessions: the id the client must send later."""

    session_id: str


class AttachmentInfo(BaseModel):
    """What the service read from one attached file."""

    filename: str
    kind: str
    chars: int
    truncated: bool


def _number(value: Any) -> int | float | None:
    """Return ``value`` if it is a real number, else None (bool is not a number)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


class SessionEstimationResult(EstimationResult):
    """``EstimationResult`` where the CODE computes the totals (Session 5).

    Course "fix" policy: correct the answer deterministically instead of
    re-prompting. The model still decides every phase (name, weeks, cost);
    the code does the arithmetic. Small models such as ``gpt-4o-mini`` are weak
    at addition and failed the sum check many times in a row.

    The inherited after-validator stays as a safety net. It can no longer fire
    for a sum mismatch. A sum above 104 weeks still fails the field bound,
    and Instructor re-prompts (correct: the plan is too long).

    Used only on the session path. The Session 4 endpoint keeps
    ``EstimationResult`` and its strict rule unchanged.
    """

    @model_validator(mode="before")
    @classmethod
    def compute_totals_from_phases(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("phases"), list):
            return data
        costs, weeks = [], []
        for phase in data["phases"]:
            if isinstance(phase, dict):
                cost, duration = phase.get("cost_eur"), phase.get("duration_weeks")
            else:
                cost = getattr(phase, "cost_eur", None)
                duration = getattr(phase, "duration_weeks", None)
            costs.append(_number(cost))
            weeks.append(_number(duration))
        if None in costs or None in weeks:
            return data  # normal validation reports the bad value
        return {
            **data,
            "total_cost_eur": sum(costs),
            "total_duration_weeks": sum(weeks),
        }


class SessionEstimationResponse(BaseModel):
    """Response of POST /sessions/{id}/estimate."""

    session_id: str
    result: SessionEstimationResult
    prompt_version: str
    turn_count: int  # turns kept in the window after this call
    max_turns: int
    attachments: list[AttachmentInfo]
    warnings: list[str]
    project_metadata: ProjectMetadata
