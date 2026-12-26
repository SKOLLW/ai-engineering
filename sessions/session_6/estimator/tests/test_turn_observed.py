"""One structured ``turn_observed`` record per conversational turn (stress test input)."""

from __future__ import annotations

import io

import fakeredis
import instructor
import litellm
import pytest
import structlog
from pydantic import BaseModel, field_validator

from app.schemas.estimation import EstimationResult
from app.services.cache import EstimationCache
from app.services.llm_wrapper import LLMWrapper
from tests.conftest import FakeLLMWrapper

FIELDS = {
    "turn_index",
    "session_id",
    "enriched_transcript_chars",
    "attachments_total_chars",
    "messages_in_window",
    "anchors_count",
    "summary_chars",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "latency_ms",
    "cache_hit_kind",
    "last_resolved_tier",
}

FORM = {
    "transcript": "We need an estimation for a small CRM for our sales team.",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table",
}


@pytest.fixture(autouse=True)
def _fresh_loggers(monkeypatch: pytest.MonkeyPatch) -> None:
    """``cache_logger_on_first_use=True`` pins module loggers to an old processor
    list, which hides them from ``capture_logs``. Give each test new proxies."""
    for target in ("app.services.estimation.log", "app.services.llm_wrapper.log"):
        monkeypatch.setattr(target, structlog.get_logger())


# ---- wrapper ----


class Answer(BaseModel):
    value: int

    @field_validator("value")
    @classmethod
    def positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("value must be positive")
        return v


def _response(value: int, usage: tuple[int, int] | None) -> litellm.ModelResponse:
    response = litellm.ModelResponse(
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
                            "function": {"name": "Answer", "arguments": f'{{"value": {value}}}'},
                        }
                    ],
                },
            }
        ],
    )
    if usage is not None:
        response.usage = litellm.Usage(
            prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=sum(usage)
        )
    elif hasattr(response, "usage"):
        del response.usage
    return response


def _wrapper(*responses: litellm.ModelResponse) -> LLMWrapper:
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

    def fake_completion(**_kwargs):
        return pending.pop(0)

    wrapper._instructor = instructor.from_litellm(fake_completion)
    return wrapper


def _call(wrapper: LLMWrapper, method: str) -> dict:
    if method == "complete_structured_chat":
        kwargs = {"messages": [{"role": "user", "content": "hi"}]}
    else:
        kwargs = {"system_prompt": "sys", "user_message": "hi"}
    _result, meta = getattr(wrapper, method)(response_model=Answer, **kwargs)
    return meta


METHODS = ["complete_structured_chat", "complete_structured"]


@pytest.mark.parametrize("method", METHODS)
def test_meta_carries_tokens_and_cost(method: str) -> None:
    with structlog.testing.capture_logs() as logs:
        meta = _call(_wrapper(_response(1, (1_000_000, 2_000_000))), method)

    assert meta["tokens_in"] == 1_000_000
    assert meta["tokens_out"] == 2_000_000
    assert meta["cost_usd"] == pytest.approx(0.15 + 2 * 0.60)
    completed = next(e for e in logs if e["event"].endswith("_completed"))
    assert completed["tokens_in"] == 1_000_000
    assert completed["tokens_out"] == 2_000_000
    assert completed["cost_usd"] == meta["cost_usd"]


@pytest.mark.parametrize("method", METHODS)
def test_missing_usage_gives_none_and_warns(method: str) -> None:
    with structlog.testing.capture_logs() as logs:
        meta = _call(_wrapper(_response(1, None)), method)

    assert (meta["tokens_in"], meta["tokens_out"], meta["cost_usd"]) == (None, None, None)
    assert any(e["log_level"] == "warning" for e in logs)


def test_unpriced_model_gives_no_cost_instead_of_zero() -> None:
    wrapper = _wrapper(_response(1, (100, 50)))
    wrapper.primary_model = "gpt-unpriced"

    meta = _call(wrapper, "complete_structured_chat")

    assert (meta["tokens_in"], meta["tokens_out"], meta["cost_usd"]) == (100, 50, None)


@pytest.mark.parametrize("method", METHODS)
def test_retry_tokens_are_the_sum_of_both_tries(method: str) -> None:
    wrapper = _wrapper(_response(-1, (100, 10)), _response(5, (150, 20)))

    meta = _call(wrapper, method)

    assert meta["tokens_in"] == 250
    assert meta["tokens_out"] == 30


# ---- service, over HTTP ----


class TokenFakeWrapper(FakeLLMWrapper):
    """Main estimate calls report 100/50 tokens; side calls report other values."""

    fail = False

    def complete_structured_chat(self, *, messages, response_model, **kwargs):
        if self.fail and issubclass(response_model, EstimationResult):
            raise RuntimeError("upstream down")
        result, meta = super().complete_structured_chat(
            messages=messages, response_model=response_model, **kwargs
        )
        if issubclass(response_model, EstimationResult):
            usage = {"tokens_in": 100, "tokens_out": 50, "cost_usd": 0.000045, "latency_ms": 7}
        else:
            usage = {"tokens_in": 9, "tokens_out": 9, "cost_usd": 9.0, "latency_ms": 999}
        return result, {**meta, **usage}


@pytest.fixture
def fake_wrapper() -> TokenFakeWrapper:
    return TokenFakeWrapper()


def _new_session(client) -> str:
    return client.post("/sessions").json()["session_id"]


def _estimate(client, session_id: str, **kwargs):
    return client.post(f"/sessions/{session_id}/estimate", data=FORM, **kwargs)


def _turns(logs: list[dict]) -> list[dict]:
    """The ``turn_observed`` events, without structlog's own two keys."""
    return [
        {k: v for k, v in e.items() if k not in ("event", "log_level")}
        for e in logs
        if e["event"] == "turn_observed"
    ]


def test_one_event_per_turn_and_index_counts_past_the_window(conversational_client) -> None:
    client, _store = conversational_client
    session_id = _new_session(client)

    records = []
    for _ in range(8):
        with structlog.testing.capture_logs() as logs:
            assert _estimate(client, session_id).status_code == 200
        (record,) = _turns(logs)
        records.append(record)

    assert all(set(r) == FIELDS for r in records)
    assert [r["turn_index"] for r in records] == list(range(1, 9))
    assert [r["messages_in_window"] for r in records] == [2, 4, 6, 8, 10, 12, 12, 12]
    last = records[-1]
    assert last["session_id"] == session_id
    assert last["enriched_transcript_chars"] == len(FORM["transcript"])
    assert last["attachments_total_chars"] == 0
    assert last["summary_chars"] == len("(canned summary for tests)")
    assert last["anchors_count"] == 0
    assert (last["tokens_in"], last["tokens_out"]) == (100, 50)
    assert (last["cost_usd"], last["latency_ms"]) == (0.000045, 7)
    assert last["cache_hit_kind"] == "none"
    assert last["last_resolved_tier"] is not None


def test_failed_turn_emits_nothing_and_keeps_the_index(
    conversational_client, fake_wrapper: TokenFakeWrapper
) -> None:
    client, _store = conversational_client
    session_id = _new_session(client)

    fake_wrapper.fail = True
    with structlog.testing.capture_logs() as logs:
        assert _estimate(client, session_id).status_code == 502
    assert _turns(logs) == []
    assert client.get(f"/sessions/{session_id}").json()["last_turn_observed"] is None

    fake_wrapper.fail = False
    with structlog.testing.capture_logs() as logs:
        assert _estimate(client, session_id).status_code == 200
    assert [r["turn_index"] for r in _turns(logs)] == [1]


def test_attachment_chars_are_counted(conversational_client) -> None:
    from docx import Document

    client, _store = conversational_client
    session_id = _new_session(client)
    text = "Annexed spec for Nimbus CRM."
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)

    with structlog.testing.capture_logs() as logs:
        response = _estimate(
            client,
            session_id,
            files=[("attachments", ("spec.docx", buf.getvalue(), "application/octet-stream"))],
        )

    assert response.status_code == 200, response.text
    (record,) = _turns(logs)
    assert record["attachments_total_chars"] == len(text)
    assert record["enriched_transcript_chars"] > len(FORM["transcript"]) + len(text)


def test_get_session_returns_last_record_summary_and_anchors(conversational_client) -> None:
    client, store = conversational_client
    session_id = _new_session(client)
    fresh = client.get(f"/sessions/{session_id}").json()
    assert (fresh["last_turn_observed"], fresh["summary"], fresh["anchors"]) == (None, None, [])

    anchored = {**FORM, "transcript": "We signed an NDA, keep the whole project confidential."}
    client.post(f"/sessions/{session_id}/estimate", data=anchored)
    for _ in range(7):
        with structlog.testing.capture_logs() as logs:
            _estimate(client, session_id)

    body = client.get(f"/sessions/{session_id}").json()
    history = store.get(session_id).history
    assert body["last_turn_observed"] == _turns(logs)[0]
    assert body["last_turn_observed"]["anchors_count"] == 2
    assert body["summary"] == "(canned summary for tests)"
    assert body["anchors"] == [a.content for a in history.anchors]
    assert "NDA" in body["anchors"][0]
    assert body["anchors_count"] == 2
