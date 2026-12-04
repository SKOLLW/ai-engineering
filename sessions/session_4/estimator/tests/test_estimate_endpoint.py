"""Endpoint tests for POST /api/v1/estimate (network-free, LLM and cache faked)."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_cache, get_llm_wrapper
from app.main import app

PAYLOAD = {
    "description": "A mobile app to book padel courts with online payments.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table",
}


class FakeWrapper:
    primary_model = "gpt-4o-mini"

    def __init__(self, finish_reason: str = "stop") -> None:
        self.calls: list[dict] = []
        self.finish_reason = finish_reason

    def complete(self, *, system_prompt: str, user_message: str, **kwargs) -> dict:
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        return {
            "estimation": "FAKE ESTIMATE",
            "model": self.primary_model,
            "provider": "openai",
            "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            "cost_usd": 0.0123,
            "latency_ms": 840,
            "finish_reason": self.finish_reason,
            "cache_hit": False,
        }


class FakeCache:
    def __init__(self) -> None:
        self.store: dict = {}

    def get(self, key: str):
        return self.store.get(key)

    def set(self, key: str, value: dict) -> None:
        self.store[key] = value


@pytest.fixture
def fake_llm(client: TestClient) -> Iterator[FakeWrapper]:
    wrapper = FakeWrapper()
    cache = FakeCache()
    app.dependency_overrides[get_llm_wrapper] = lambda: wrapper
    app.dependency_overrides[get_cache] = lambda: cache
    yield wrapper
    app.dependency_overrides.clear()


def test_valid_request_returns_text_and_prompt_version(
    client: TestClient, fake_llm: FakeWrapper
) -> None:
    response = client.post("/api/v1/estimate", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "FAKE ESTIMATE"
    assert body["prompt_version"] == "v1"


def test_model_receives_separate_system_and_user_messages(
    client: TestClient, fake_llm: FakeWrapper
) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD)
    assert len(fake_llm.calls) == 1
    call = fake_llm.calls[0]
    assert call["system_prompt"] != call["user_message"]
    assert "<project_description>" in call["user_message"]
    assert PAYLOAD["description"] in call["user_message"]
    assert PAYLOAD["description"] not in call["system_prompt"]


def test_wrapper_sends_system_then_user_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real wrapper builds two messages, system first, user second."""
    from app.services.llm_wrapper import LLMWrapper

    sent: list[list[dict]] = []

    def fake_dispatch(self, *, model_override, **kwargs):
        sent.append(kwargs["messages"])
        raise RuntimeError("stop before any network call")

    monkeypatch.setattr(LLMWrapper, "_dispatch", fake_dispatch)
    wrapper = LLMWrapper(
        openai_api_key="x",
        anthropic_api_key="x",
        primary_model="gpt-4o-mini",
        fallback_model="claude-haiku-4-5-20251001",
        timeout=1,
        num_retries=0,
        cache=FakeCache(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError):
        wrapper.complete(system_prompt="SYS", user_message="USR")
    assert [m["role"] for m in sent[0]] == ["system", "user"]


@pytest.mark.parametrize(
    "override",
    [
        {"description": "too short"},
        {"project_type": "spaceship"},
        {"detail_level": "huge"},
        {"output_format": "poem"},
    ],
)
def test_bad_input_returns_422_and_skips_llm(
    client: TestClient, fake_llm: FakeWrapper, override: dict
) -> None:
    response = client.post("/api/v1/estimate", json={**PAYLOAD, **override})
    assert response.status_code == 422
    assert fake_llm.calls == []


def test_same_request_twice_is_served_from_cache(client: TestClient, fake_llm: FakeWrapper) -> None:
    first = client.post("/api/v1/estimate", json=PAYLOAD)
    second = client.post("/api/v1/estimate", json=PAYLOAD)
    assert first.json()["text"] == second.json()["text"]
    assert len(fake_llm.calls) == 1


def test_different_output_format_is_a_cache_miss(client: TestClient, fake_llm: FakeWrapper) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD)
    client.post("/api/v1/estimate", json={**PAYLOAD, "output_format": "narrative"})
    assert len(fake_llm.calls) == 2


def test_miss_returns_metrics_from_the_wrapper(client: TestClient, fake_llm: FakeWrapper) -> None:
    metrics = client.post("/api/v1/estimate", json=PAYLOAD).json()["metrics"]
    assert metrics["model"] == "gpt-4o-mini"
    assert metrics["provider"] == "openai"
    assert metrics["input_tokens"] == 100
    assert metrics["output_tokens"] == 50
    assert metrics["cost_usd"] == 0.0123
    assert metrics["finish_reason"] == "stop"
    assert metrics["cache_hit"] is False


def test_endpoint_cache_hit_reports_zero_cost(client: TestClient, fake_llm: FakeWrapper) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD)
    metrics = client.post("/api/v1/estimate", json=PAYLOAD).json()["metrics"]
    assert metrics["cache_hit"] is True
    assert metrics["cost_usd"] == 0.0
    assert metrics["input_tokens"] == 100
    assert len(fake_llm.calls) == 1


def test_old_cache_entry_without_metrics_still_works(
    client: TestClient, fake_llm: FakeWrapper
) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD)
    cache = app.dependency_overrides[get_cache]()
    for key in cache.store:
        cache.store[key] = {"text": "OLD ENTRY"}
    body = client.post("/api/v1/estimate", json=PAYLOAD).json()
    assert body["text"] == "OLD ENTRY"
    assert body["metrics"] is None


def test_length_finish_reason_still_returns_200(client: TestClient) -> None:
    wrapper = FakeWrapper(finish_reason="length")
    app.dependency_overrides[get_llm_wrapper] = lambda: wrapper
    app.dependency_overrides[get_cache] = lambda: FakeCache()
    try:
        response = client.post("/api/v1/estimate", json=PAYLOAD)
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["metrics"]["finish_reason"] == "length"


def test_length_finish_reason_is_not_cached(client: TestClient) -> None:
    wrapper = FakeWrapper(finish_reason="length")
    cache = FakeCache()
    app.dependency_overrides[get_llm_wrapper] = lambda: wrapper
    app.dependency_overrides[get_cache] = lambda: cache
    try:
        first = client.post("/api/v1/estimate", json=PAYLOAD)
        second = client.post("/api/v1/estimate", json=PAYLOAD)
    finally:
        app.dependency_overrides.clear()
    assert first.status_code == 200
    assert second.status_code == 200
    assert len(wrapper.calls) == 2
    assert cache.store == {}


def test_stop_finish_reason_is_cached(client: TestClient, fake_llm: FakeWrapper) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD)
    cache = app.dependency_overrides[get_cache]()
    assert len(cache.store) == 1


def test_no_prompt_version_param_defaults_to_v1(client: TestClient, fake_llm: FakeWrapper) -> None:
    body = client.post("/api/v1/estimate", json=PAYLOAD).json()
    assert body["prompt_version"] == "v1"


def test_prompt_version_v2_is_used_for_the_prompt(
    client: TestClient, fake_llm: FakeWrapper
) -> None:
    response = client.post("/api/v1/estimate?prompt_version=v2", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json()["prompt_version"] == "v2"
    assert "boutique hotel group" in fake_llm.calls[0]["system_prompt"]


def test_unknown_prompt_version_returns_422_and_skips_llm(
    client: TestClient, fake_llm: FakeWrapper
) -> None:
    response = client.post("/api/v1/estimate?prompt_version=v7", json=PAYLOAD)
    assert response.status_code == 422
    assert fake_llm.calls == []


def test_cached_v1_answer_is_not_served_for_v2(client: TestClient, fake_llm: FakeWrapper) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD)
    client.post("/api/v1/estimate?prompt_version=v2", json=PAYLOAD)
    assert len(fake_llm.calls) == 2
    client.post("/api/v1/estimate?prompt_version=v2", json=PAYLOAD)
    assert len(fake_llm.calls) == 2


# --- reference_projects (bonus B2) ---

REFS = [{"name": "Court booking site", "project_type": "web_saas", "actual_hours": 640}]


def test_references_reach_the_user_prompt(client: TestClient, fake_llm: FakeWrapper) -> None:
    response = client.post("/api/v1/estimate", json={**PAYLOAD, "reference_projects": REFS})
    assert response.status_code == 200
    user = fake_llm.calls[0]["user_message"]
    assert "<reference_projects>" in user and "Court booking site" in user


def test_cached_answer_without_references_is_not_served_with_references(
    client: TestClient, fake_llm: FakeWrapper
) -> None:
    client.post("/api/v1/estimate", json=PAYLOAD)
    client.post("/api/v1/estimate", json={**PAYLOAD, "reference_projects": REFS})
    assert len(fake_llm.calls) == 2
    client.post("/api/v1/estimate", json={**PAYLOAD, "reference_projects": REFS})
    assert len(fake_llm.calls) == 2  # same references: served from cache
