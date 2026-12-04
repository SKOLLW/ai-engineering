"""Safety lock for every test: no test can reach a real LLM provider, and no real backup key is read.

Both fixtures are autouse. A test that needs a different behaviour replaces the lock itself
(monkeypatch.setattr on the same name), so a real call needs a deliberate, visible line.
"""

import pytest

# Imported here, at collection time, on purpose: the wrapper sets LiteLLM's offline switches before
# it imports LiteLLM. Some test files import litellm first; pytest loads this file before them.
from app.services import llm_wrapper


class RealLLMCallBlocked(BaseException):
    """Raised by the lock. A BaseException on purpose: the wrapper turns every Exception into an
    LLMError, which a test could then accept as a normal failure."""


@pytest.fixture(autouse=True)
def no_backup_key_by_default(monkeypatch):
    # An empty variable beats a real ANTHROPIC_API_KEY in the developer's .env, so tests
    # start with "no backup model". A test that wants the backup sets a fake key itself.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")


@pytest.fixture(autouse=True)
def no_real_llm_calls(monkeypatch):
    # No waiting before a retry in tests.
    monkeypatch.setattr(llm_wrapper, "RETRY_DELAY_SECONDS", 0)

    litellm = llm_wrapper.litellm

    def blocked(*args, **kwargs):
        raise RealLLMCallBlocked("A test tried a real LLM call. Replace this entry point in the test.")

    async def blocked_async(*args, **kwargs):
        raise RealLLMCallBlocked("A test tried a real LLM call. Replace this entry point in the test.")

    for name in ("completion", "text_completion", "responses", "embedding", "image_generation"):
        monkeypatch.setattr(litellm, name, blocked)
    for name in ("acompletion", "atext_completion", "aresponses", "aembedding", "aimage_generation"):
        monkeypatch.setattr(litellm, name, blocked_async)


# --- real LiteLLM against a local fake server ------------------------------------------------------

_REAL_ENTRY_POINTS = {
    name: getattr(llm_wrapper.litellm, name) for name in ("responses", "aresponses", "completion", "acompletion")
}  # saved before the lock replaces them


@pytest.fixture
def provider_server(monkeypatch):
    """The REAL LiteLLM, pointed at a local fake of the OpenAI and Anthropic APIs (no network).

    The only deliberate hole in the lock: it puts back the entry points the wrapper uses (LiteLLM calls completion inside, for Claude) and
    sends them to 127.0.0.1. The server's script says what each provider answers.
    """
    from app.config import get_settings
    from provider_server import ProviderServer

    server = ProviderServer()
    for name, function in _REAL_ENTRY_POINTS.items():
        monkeypatch.setattr(llm_wrapper.litellm, name, function)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-value")
    monkeypatch.setenv("OPENAI_BASE_URL", f"{server.url}/v1")
    monkeypatch.setenv("OPENAI_API_BASE", f"{server.url}/v1")
    monkeypatch.setenv("ANTHROPIC_API_BASE", server.url)
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "5")
    get_settings.cache_clear()
    yield server
    server.stop()
    get_settings.cache_clear()
