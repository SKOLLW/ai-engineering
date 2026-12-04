"""Token counts with the REAL LiteLLM against a local fake server (no network, no real key).

When a provider sends no usage, LiteLLM fills in an estimate (OpenAI stream: 23/2, Claude: 0/0).
Those are not real numbers: the wrapper must report None instead. Real counts pass unchanged.
This depends on how LiteLLM 1.110.4 marks its own estimate (see llm_wrapper._real_usage).
"""

import asyncio

import pytest
from provider_server import claude_events, claude_json, openai_events, openai_json

from app.services import llm_service, llm_wrapper

HISTORY = [{"role": "user", "content": "Landing page with a blog."}]


@pytest.fixture
def with_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-claude-value")
    monkeypatch.setenv("FALLBACK_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    from app.config import get_settings

    get_settings.cache_clear()


def run_stream():
    stream = llm_service.stream_estimation(HISTORY)
    text = "".join(stream)
    return text, stream


def test_openai_stream_real_counts_are_kept(provider_server):
    provider_server.script("openai", ("sse", openai_events(["Hi", " there"], usage=(123, 45))))
    text, stream = run_stream()
    assert text == "Hi there"
    assert (stream.input_tokens, stream.output_tokens) == (123, 45)


def test_openai_stream_without_usage_gives_no_numbers(provider_server):
    provider_server.script("openai", ("sse", openai_events(["Hi", " there"], usage=None)))
    text, stream = run_stream()
    assert text == "Hi there"
    assert (stream.input_tokens, stream.output_tokens) == (None, None)


def test_claude_stream_real_counts_are_kept(provider_server, with_claude):
    provider_server.script("openai", ("status", 500))
    provider_server.script("anthropic", ("sse", claude_events(["Cla", "ude"], usage=(200, 77))))
    text, stream = run_stream()
    assert (text, stream.provider) == ("Claude", "anthropic")
    assert (stream.input_tokens, stream.output_tokens) == (200, 77)


def test_claude_stream_without_usage_gives_no_numbers(provider_server, with_claude):
    provider_server.script("openai", ("status", 500))
    provider_server.script("anthropic", ("sse", claude_events(["Cla", "ude"], usage=None)))
    text, stream = run_stream()
    assert (text, stream.provider) == ("Claude", "anthropic")
    assert (stream.input_tokens, stream.output_tokens) == (None, None)


def answer():
    return asyncio.run(llm_wrapper.acomplete([{"role": "user", "content": "x"}]))


def test_openai_answer_real_counts_are_kept(provider_server):
    provider_server.script("openai", ("json", openai_json("Full", usage=(123, 45))))
    result = answer()
    assert (result.input_tokens, result.output_tokens) == (123, 45)


def test_openai_answer_without_usage_gives_no_numbers_and_no_error(provider_server):
    provider_server.script("openai", ("json", openai_json("Full", usage=None)))
    result = answer()
    assert result.text == "Full"
    assert (result.input_tokens, result.output_tokens) == (None, None)


def test_claude_answer_real_counts_are_kept(provider_server, with_claude):
    provider_server.script("openai", ("status", 500))
    provider_server.script("anthropic", ("json", claude_json("Claude", usage=(200, 77))))
    result = answer()
    assert (result.provider, result.input_tokens, result.output_tokens) == ("anthropic", 200, 77)
