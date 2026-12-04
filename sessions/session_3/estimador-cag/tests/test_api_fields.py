"""The API answer: unknown token counts are null, and a cut-off answer says why.

Real LiteLLM against a local fake server (see conftest.provider_server).
"""

import pytest
from fastapi.testclient import TestClient
from provider_server import claude_json, openai_json

from app.config import get_settings


@pytest.fixture
def with_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-claude-value")
    monkeypatch.setenv("FALLBACK_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    get_settings.cache_clear()


def post():
    from app.main import app

    return TestClient(app).post("/api/v1/estimate", json={"transcription": "A transcript."})


def test_a_normal_answer_has_counts_and_no_reason(provider_server):
    provider_server.script("openai", ("json", openai_json("Full", usage=(123, 45))))
    body = post().json()
    assert (body["input_tokens"], body["output_tokens"], body["incomplete_reason"]) == (123, 45, None)


def test_an_answer_without_usage_has_null_counts(provider_server):
    provider_server.script("openai", ("json", openai_json("Full", usage=None)))
    response = post()
    assert response.status_code == 200
    body = response.json()
    assert (body["estimation"], body["input_tokens"], body["output_tokens"]) == ("Full", None, None)


def test_a_cut_off_answer_says_why(provider_server):
    provider_server.script("openai", ("json", openai_json("Half", incomplete_reason="max_output_tokens")))
    body = post().json()
    assert (body["estimation"], body["incomplete_reason"]) == ("Half", "max_output_tokens")


def test_a_claude_cut_off_answer_says_why(provider_server, with_claude):
    provider_server.script("openai", ("status", 500))
    provider_server.script("anthropic", ("json", claude_json("Half", stop="max_tokens")))
    body = post().json()
    assert (body["provider"], body["estimation"], body["incomplete_reason"]) == ("anthropic", "Half", "max_output_tokens")


def test_a_claude_refusal_is_named_refusal(provider_server, with_claude):
    provider_server.script("openai", ("status", 500))
    provider_server.script("anthropic", ("json", claude_json("No.", stop="refusal")))
    body = post().json()
    assert (body["provider"], body["incomplete_reason"]) == ("anthropic", "refusal")
