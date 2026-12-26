"""Tests for the three stress-test metrics. No network, no LLM."""

from __future__ import annotations

import pytest

from app.sessions.models import Message, ProjectMetadata
from evals.metrics import MetricResult
from evals.stress.metrics import CostBudgetMetric, LatencyBudgetMetric, MemoryDriftMetric


def _snapshot(*, summary=None, anchors=(), **metadata) -> dict:
    return {"summary": summary, "anchors": list(anchors), "metadata": metadata}


# ---- latency and cost budgets ----

BUDGETS = [
    (LatencyBudgetMetric(budget_ms=2000), "latency_budget", "latency_ms", 1500, 2000, 2001),
    (CostBudgetMetric(budget_usd=0.05), "cost_budget", "cost_usd", 0.01, 0.05, 0.050001),
]


@pytest.mark.parametrize("metric, name, key, under, limit, over", BUDGETS)
def test_budget_passes_under_the_limit(metric, name, key, under, limit, over) -> None:
    result = metric.evaluate({key: under})
    assert isinstance(result, MetricResult)
    assert (result.name, result.score, result.passed) == (name, 1.0, True)


@pytest.mark.parametrize("metric, name, key, under, limit, over", BUDGETS)
def test_budget_fails_over_the_limit(metric, name, key, under, limit, over) -> None:
    result = metric.evaluate({key: over})
    assert (result.name, result.score, result.passed) == (name, 0.0, False)


@pytest.mark.parametrize("metric, name, key, under, limit, over", BUDGETS)
def test_budget_passes_exactly_on_the_limit(metric, name, key, under, limit, over) -> None:
    result = metric.evaluate({key: limit})
    assert (result.score, result.passed) == (1.0, True)


@pytest.mark.parametrize("metric, name, key, under, limit, over", BUDGETS)
@pytest.mark.parametrize("missing", [True, False], ids=["absent", "none"])
def test_budget_fails_on_unknown_value(metric, name, key, under, limit, over, missing) -> None:
    result = metric.evaluate({} if missing else {key: None})
    assert (result.score, result.passed) == (0.0, False)
    assert "unknown" in result.details


# ---- memory drift ----


def test_drift_passes_when_fact_is_remembered() -> None:
    result = MemoryDriftMetric("PostgreSQL").evaluate(_snapshot(summary="We use PostgreSQL."))
    assert (result.name, result.score, result.passed) == ("memory_drift", 1.0, True)


def test_drift_fails_when_fact_is_lost() -> None:
    result = MemoryDriftMetric("PostgreSQL").evaluate(
        _snapshot(summary="We use MySQL.", anchors=["NDA signed."], project_name="Nimbus")
    )
    assert (result.score, result.passed) == (0.0, False)
    for place in ("summary", "anchors", "metadata"):
        assert place in result.details


def test_drift_borderline_partial_fact_does_not_match() -> None:
    """One character short of the fact is not a match; the exact substring is."""
    metric = MemoryDriftMetric("40 weeks")
    assert metric.evaluate(_snapshot(summary="Scope is 40 week.")).passed is False
    assert metric.evaluate(_snapshot(summary="Scope is 40 weeks.")).passed is True


@pytest.mark.parametrize(
    "place, snapshot",
    [
        ("summary", _snapshot(summary="Project Nimbus.")),
        ("anchors", _snapshot(anchors=["other", "Project Nimbus."])),
        ("metadata", _snapshot(project_name="Nimbus")),
        ("metadata", _snapshot(mentioned_technologies=["React", "Nimbus"])),
    ],
)
def test_drift_finds_fact_in_each_place_alone(place, snapshot) -> None:
    result = MemoryDriftMetric("Nimbus").evaluate(snapshot)
    assert result.passed is True
    assert result.details == f"'Nimbus' found in: {place}"


def test_drift_where_restricts_the_search() -> None:
    snapshot = _snapshot(summary="Project Nimbus.")
    result = MemoryDriftMetric("Nimbus", where=["anchors", "metadata"]).evaluate(snapshot)
    assert result.passed is False
    assert "anchors, metadata" in result.details
    assert "summary" not in result.details


def test_drift_is_case_insensitive() -> None:
    assert MemoryDriftMetric("nimbus").evaluate(_snapshot(summary="NIMBUS")).passed is True
    assert MemoryDriftMetric("NIMBUS").evaluate(_snapshot(anchors=["nimbus"])).passed is True


def test_drift_does_not_match_metadata_key_names() -> None:
    snapshot = _snapshot(agreed_scope="MVP only", project_name=None)
    assert MemoryDriftMetric("agreed_scope").evaluate(snapshot).passed is False
    assert MemoryDriftMetric("project_name").evaluate(snapshot).passed is False


@pytest.mark.parametrize(
    "snapshot",
    [
        _snapshot(anchors=["signed the", "NDA today"]),
        _snapshot(mentioned_technologies=["signed the", "NDA"]),
        _snapshot(summary="signed the", anchors=["NDA"]),
        _snapshot(project_name="signed the", agreed_scope="NDA"),
    ],
)
def test_drift_does_not_match_across_two_values(snapshot) -> None:
    for fact in ("the NDA", "theNDA"):
        assert MemoryDriftMetric(fact).evaluate(snapshot).passed is False


def test_drift_handles_null_summary_and_empty_session() -> None:
    empty = _snapshot(**ProjectMetadata().model_dump())
    result = MemoryDriftMetric("none").evaluate(empty)
    assert (result.score, result.passed) == (0.0, False)


def test_drift_handles_numbers_in_metadata() -> None:
    snapshot = _snapshot(assumed_team_size=7, project_name="Nimbus")
    assert MemoryDriftMetric("Nimbus").evaluate(snapshot).passed is True
    assert MemoryDriftMetric("7").evaluate(snapshot).passed is True
    assert MemoryDriftMetric("8").evaluate(snapshot).passed is False


@pytest.mark.parametrize(
    "fact, where",
    [("x", ["history"]), ("x", ["summary", "history"]), ("x", []), ("", None), ("  \n", None)],
)
def test_drift_rejects_bad_arguments(fact, where) -> None:
    with pytest.raises(ValueError):
        MemoryDriftMetric(fact, where=where)


def test_drift_reads_a_real_api_snapshot(conversational_client, fake_wrapper) -> None:
    """Breaks if GET /sessions/{id} changes the shape the metric reads."""
    client, store = conversational_client
    fake_wrapper.add_turn(metadata=ProjectMetadata(project_name="Nimbus"))
    session_id = client.post("/sessions").json()["session_id"]
    response = client.post(
        f"/sessions/{session_id}/estimate",
        data={
            "transcript": "We need to estimate a CRM with React and Postgres for sales.",
            "project_type": "web_saas",
            "detail_level": "medium",
            "output_format": "phases_table",
        },
    )
    assert response.status_code == 200, response.text
    history = store.get_or_404(session_id).history
    history.summary = "Budget is capped at Falcon level."
    history.anchors.append(Message(role="user", content="The Heron NDA is signed."))

    snapshot = client.get(f"/sessions/{session_id}").json()

    for place, fact in (("summary", "Falcon"), ("anchors", "Heron"), ("metadata", "Nimbus")):
        result = MemoryDriftMetric(fact, where=[place]).evaluate(snapshot)
        assert result.passed is True, result.details
