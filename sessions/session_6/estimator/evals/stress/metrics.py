"""Stress-test metrics: latency budget, cost budget and memory drift.

Separate from ``evals.metrics`` because these read a turn record or a session
snapshot, not a ``GoldenCase`` + ``EstimationResult``.
"""

from __future__ import annotations

from collections.abc import Iterator

from evals.metrics import MetricResult

_PLACES = ("summary", "anchors", "metadata")


def _budget_result(name: str, key: str, budget: float, observation: dict) -> MetricResult:
    value = observation.get(key)
    if value is None:
        passed = False
        details = f"{key} is unknown (limit {budget})"
    else:
        passed = value <= budget
        details = f"{key}={value} {'within' if passed else 'over'} limit {budget}"
    return MetricResult(name=name, score=float(passed), passed=passed, details=details)


class LatencyBudgetMetric:
    """Passes when the turn's ``latency_ms`` is at or under the budget."""

    name = "latency_budget"

    def __init__(self, budget_ms: int) -> None:
        self.budget_ms = budget_ms

    def evaluate(self, observation: dict) -> MetricResult:
        return _budget_result(self.name, "latency_ms", self.budget_ms, observation)


class CostBudgetMetric:
    """Passes when the turn's ``cost_usd`` is at or under the budget."""

    name = "cost_budget"

    def __init__(self, budget_usd: float) -> None:
        self.budget_usd = budget_usd

    def evaluate(self, observation: dict) -> MetricResult:
        return _budget_result(self.name, "cost_usd", self.budget_usd, observation)


def _values(snapshot: dict, place: str) -> Iterator[str]:
    """Yield each stored value of one place on its own, as text.

    A missing key raises ``KeyError``: a changed response shape must not look
    like a forgotten fact.
    """
    content = snapshot[place]
    if place == "metadata":
        content = list(content.values())
    pending = [content]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif value is not None:
            yield str(value)


class MemoryDriftMetric:
    """Passes when the session still holds ``fact`` (case-insensitive substring)."""

    name = "memory_drift"

    def __init__(self, fact: str, where: list[str] | None = None) -> None:
        places = list(_PLACES) if where is None else list(where)
        if not fact.strip():
            raise ValueError("fact must not be empty or blank")
        if not places or not set(places) <= set(_PLACES):
            raise ValueError(f"where must be a non-empty subset of {_PLACES}, got {where!r}")
        self.fact = fact
        self.where = places

    def evaluate(self, session_snapshot: dict) -> MetricResult:
        needle = self.fact.casefold()
        found = [
            place
            for place in self.where
            if any(needle in value.casefold() for value in _values(session_snapshot, place))
        ]
        passed = bool(found)
        details = (
            f"{self.fact!r} found in: {', '.join(found)}"
            if passed
            else f"{self.fact!r} not found; looked in: {', '.join(self.where)}"
        )
        return MetricResult(name=self.name, score=float(passed), passed=passed, details=details)
