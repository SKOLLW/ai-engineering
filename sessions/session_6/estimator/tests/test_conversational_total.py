"""On the conversational path the total is computed in code from the phases."""

from __future__ import annotations

import copy
import json

import fakeredis
import instructor
import litellm
import pytest
import structlog
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.dependencies import get_estimation_service, get_session_store
from app.main import app
from app.schemas.estimation import ConversationalEstimationResult, EstimationResult
from app.services.cache import EstimationCache
from app.services.estimation import EstimationService
from app.services.llm_wrapper import LLMWrapper
from app.sessions.store import SessionStore


@pytest.fixture(autouse=True)
def _fresh_loggers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loggers are cached on first use, which hides them from ``capture_logs``."""
    monkeypatch.setattr("app.schemas.estimation.log", structlog.get_logger())


def _payload(**changes) -> dict:
    data = {
        "summary": "Small CRM build for the sales team.",
        "confidence_pct": 72,
        "phases": [
            {"name": "Discovery", "duration_weeks": 1, "cost_eur": 5_000,
             "summary": "Scoping workshops."},
            {"name": "Build", "duration_weeks": 5, "cost_eur": 20_000,
             "summary": "Core build and release."},
        ],
        "total_duration_weeks": 6,
        "total_cost_eur": 25_000,
    }
    data.update(changes)
    return data


def _validate(data: dict) -> tuple[ConversationalEstimationResult, list[dict]]:
    with structlog.testing.capture_logs() as logs:
        result = ConversationalEstimationResult.model_validate(data)
    return result, [e for e in logs if e["event"] == "total_cost_corrected"]


def test_wrong_total_is_corrected_and_logged() -> None:
    data = _payload(total_cost_eur=30_000)
    original = copy.deepcopy(data)

    result, events = _validate(data)

    assert result.total_cost_eur == 25_000
    assert data == original  # the input is not mutated
    (event,) = events
    assert event["log_level"] == "info"
    assert (event["model_total"], event["computed_total"]) == (30_000, 25_000)


def test_correct_total_is_not_logged() -> None:
    result, events = _validate(_payload())

    assert result.total_cost_eur == 25_000
    assert events == []


def test_missing_total_is_computed() -> None:
    data = _payload()
    del data["total_cost_eur"]

    result, events = _validate(data)

    assert result.total_cost_eur == 25_000
    assert events == []


@pytest.mark.parametrize(
    "phases",
    [None, "none", [], [None], [{"name": "Build"}], [{"cost_eur": "a lot"}]],
)
def test_malformed_phases_are_left_to_normal_validation(phases) -> None:
    with structlog.testing.capture_logs() as logs:
        with pytest.raises(ValidationError) as error:
            ConversationalEstimationResult.model_validate(_payload(phases=phases))

    assert any(e["loc"][0] == "phases" for e in error.value.errors())
    assert not any(e["event"] == "total_cost_corrected" for e in logs)


def test_missing_phases_are_reported() -> None:
    data = _payload()
    del data["phases"]

    with pytest.raises(ValidationError) as error:
        ConversationalEstimationResult.model_validate(data)

    assert [e["loc"] for e in error.value.errors()] == [("phases",)]


def test_low_confidence_rule_still_applies() -> None:
    with pytest.raises(ValidationError, match="Out of scope"):
        ConversationalEstimationResult.model_validate(_payload(confidence_pct=10))


@pytest.mark.parametrize(
    "changes",
    [{"summary": "short"}, {"confidence_pct": 101}, {"total_duration_weeks": 105}],
)
def test_other_field_limits_still_apply(changes: dict) -> None:
    with pytest.raises(ValidationError):
        ConversationalEstimationResult.model_validate(_payload(**changes))


def test_computed_total_keeps_its_upper_limit() -> None:
    phase = {"name": "Build", "duration_weeks": 1, "cost_eur": 900_000,
             "summary": "Core build and release."}

    with pytest.raises(ValidationError) as error:
        ConversationalEstimationResult.model_validate(_payload(phases=[phase] * 3))

    assert [e["loc"] for e in error.value.errors()] == [("total_cost_eur",)]


def test_base_model_still_rejects_a_wrong_sum() -> None:
    with pytest.raises(ValidationError, match="phases sum"):
        EstimationResult.model_validate(_payload(total_cost_eur=30_000))


# ---- with the real Instructor ----


def _tool_response(name: str, arguments: dict) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                },
            }
        ],
    )


def _wrapper(*responses: litellm.ModelResponse) -> tuple[LLMWrapper, list[dict]]:
    wrapper = LLMWrapper(
        openai_api_key="fake-openai",
        anthropic_api_key="fake-anthropic",
        primary_model="gpt-4o-mini",
        fallback_model="claude-haiku-4-5-20251001",
        timeout=30,
        num_retries=2,
        cache=EstimationCache(fakeredis.FakeRedis(decode_responses=True), ttl=60),
    )
    pending = list(responses)
    calls: list[dict] = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return pending.pop(0)

    wrapper._instructor = instructor.from_litellm(fake_completion)
    return wrapper, calls


def test_wrong_total_needs_exactly_one_completion_call() -> None:
    wrapper, calls = _wrapper(
        _tool_response("EstimationResult", _payload(total_cost_eur=30_000))
    )

    result, _meta = wrapper.complete_structured_chat(
        messages=[{"role": "user", "content": "hi"}],
        response_model=ConversationalEstimationResult,
    )

    assert result.total_cost_eur == 25_000
    assert len(calls) == 1


def test_model_receives_the_same_request_as_for_the_base_model() -> None:
    """Tool name, description and JSON schema are part of the measured prompt."""
    sent = []
    for response_model in (EstimationResult, ConversationalEstimationResult):
        wrapper, calls = _wrapper(_tool_response("EstimationResult", _payload()))
        wrapper.complete_structured_chat(
            messages=[{"role": "user", "content": "hi"}], response_model=response_model
        )
        sent.append({k: calls[0][k] for k in ("messages", "tools", "tool_choice")})

    assert sent[0] == sent[1]


def test_endpoint_returns_the_corrected_total() -> None:
    wrapper, calls = _wrapper(
        _tool_response("EstimationResult", _payload(total_cost_eur=30_000)),
        _tool_response("ProjectMetadata", {}),
    )
    service = EstimationService(llm_wrapper=wrapper, exact_cache=None)
    store = SessionStore(max_turns=6)
    app.dependency_overrides[get_estimation_service] = lambda: service
    app.dependency_overrides[get_session_store] = lambda: store
    try:
        with TestClient(app) as client:
            session_id = client.post("/sessions").json()["session_id"]
            response = client.post(
                f"/sessions/{session_id}/estimate",
                data={
                    "transcript": "We need an estimation for a small CRM for our sales team.",
                    "project_type": "web_saas",
                    "detail_level": "medium",
                    "output_format": "phases_table",
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert response.json()["result"]["total_cost_eur"] == 25_000
    assert len(calls) == 2  # one estimate, one metadata extraction
