"""The provider stream is closed when the consumer stops early, on errors, and at the end.

Real LiteLLM against a local fake server that keeps a stream open: a closed stream shows up as
a disconnect on the server. The garbage collector is off, so only an explicit close counts.
"""

import gc
import time

import pytest
from provider_server import claude_events, openai_events

from app.services import llm_service, llm_wrapper

HISTORY = [{"role": "user", "content": "Landing page with a blog."}]


def slow_openai_stream():
    events = openai_events(["a"])[:2]  # created + first delta, then the answer drips on
    drip = openai_events(["x"])[1]
    return events + [item for _ in range(100) for item in (0.1, drip)]


@pytest.fixture
def held(monkeypatch):
    """Keeps every provider stream alive, so only an explicit close can end it (not garbage)."""
    streams = []
    real = llm_wrapper.litellm.responses

    def keep(**kwargs):
        streams.append(real(**kwargs))
        return streams[-1]

    monkeypatch.setattr(llm_wrapper.litellm, "responses", keep)
    return streams


@pytest.fixture
def no_gc():
    gc.disable()
    yield
    gc.enable()
    gc.collect()


def wait_for_disconnect(server, seconds=4.0):
    deadline = time.time() + seconds
    while time.time() < deadline and not server.disconnects:
        time.sleep(0.05)
    return bool(server.disconnects)


def test_closing_the_chat_early_closes_the_provider_stream(provider_server, no_gc, held):
    provider_server.script("openai", ("sse", slow_openai_stream()))
    items = iter(llm_service.stream_estimation(HISTORY))
    assert next(items) == "a"
    items.close()
    del items
    assert wait_for_disconnect(provider_server)


def test_closing_a_claude_chat_early_closes_the_provider_stream(provider_server, no_gc, held, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-claude-value")
    monkeypatch.setenv("FALLBACK_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    llm_wrapper.get_settings.cache_clear()
    drip = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x"}}
    slow = claude_events(["a"])[:3] + [item for _ in range(100) for item in (0.1, drip)]
    provider_server.script("openai", ("status", 500))
    provider_server.script("anthropic", ("sse", slow))
    items = iter(llm_service.stream_estimation(HISTORY))
    assert next(items) == "a"
    items.close()
    del items
    assert wait_for_disconnect(provider_server)


def test_an_error_while_streaming_closes_the_provider_stream(provider_server, no_gc, held, monkeypatch):
    provider_server.script("openai", ("sse", slow_openai_stream()))
    stream = llm_service.stream_estimation(HISTORY)

    def broken(self, event, target):
        raise RuntimeError("boom")

    monkeypatch.setattr(llm_wrapper.ChatStream, "_read_event", broken)
    with pytest.raises(llm_wrapper.LLMStreamError):
        list(stream)
    assert wait_for_disconnect(provider_server)


def test_a_failure_to_close_does_not_hide_the_answer(monkeypatch):
    class Events:
        def __iter__(self):
            return iter([])

        def close(self):
            raise RuntimeError("close failed")

    events = Events()
    assert llm_wrapper._close_quietly(events) is None  # no exception leaves the helper
