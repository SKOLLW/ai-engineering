"""Tests for the LLM wrapper: OpenAI first, Claude as an ordered backup. Network-free.

LiteLLM's entry points (responses / aresponses) are replaced by a scripted fake. The fake is
told, per provider, what to do on each call: raise an error, or replay events / return an answer.
A call with no script left fails the test, so an unexpected extra call (for example to Claude)
shows up at once.
"""

import asyncio
import logging
from types import SimpleNamespace

import httpx
import litellm
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.services import llm_service, llm_wrapper

HISTORY = [
    {"role": "user", "content": "Landing page with a blog."},
    {"role": "assistant", "content": "## Estimate: ..."},
    {"role": "user", "content": "Make it cheaper."},
]
PROVIDER_DETAIL = "PROVIDER-DETAIL secret text"


# --- scripted events and answers ------------------------------------------------------------------


def delta(text):
    return SimpleNamespace(type="response.output_text.delta", delta=text)


def refusal(text):
    return SimpleNamespace(type="response.refusal.delta", delta=text)


def reasoning(text):
    return SimpleNamespace(type="response.reasoning_summary_text.delta", delta=text)


def completed(model, input_tokens=11, output_tokens=7):
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    return SimpleNamespace(type="response.completed", response=SimpleNamespace(model=model, usage=usage))


def incomplete(model, reason, input_tokens=900, output_tokens=16000):
    response = SimpleNamespace(
        model=model,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        incomplete_details=SimpleNamespace(reason=reason),
    )
    return SimpleNamespace(type="response.incomplete", response=response)


def answer(text, model, input_tokens=11, output_tokens=7):
    """What aresponses returns for a normal (not streamed) call."""
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    return SimpleNamespace(output_text=text, model=model, usage=usage)


OPENAI_OK = [delta("Hel"), delta("lo"), completed("gpt-test-2026", 123, 45)]
CLAUDE_OK = [delta("Cla"), delta("ude"), completed("claude-test-x", 200, 77)]


# --- errors, built like LiteLLM builds them -------------------------------------------------------

_REQUEST = httpx.Request("POST", "https://provider.invalid/v1")


def _response(status):
    return httpx.Response(status, request=_REQUEST)


def _kw(status=None):
    kw = {"message": PROVIDER_DETAIL, "llm_provider": "openai", "model": "m"}
    if status:
        kw["response"] = _response(status)
    return kw


def _bad_request_with_status(status):
    exc = litellm.BadRequestError(**_kw(400))
    exc.status_code = status  # LiteLLM does this for OpenAI Responses errors: any status, one class
    return exc


RETRYABLE = {
    "timeout": lambda: litellm.Timeout(**_kw()),
    "connection": lambda: litellm.APIConnectionError(**_kw()),
    "429": lambda: litellm.RateLimitError(**_kw(429)),
    "429-as-bad-request": lambda: _bad_request_with_status(429),
    "408": lambda: litellm.APIError(status_code=408, **_kw()),
    "409": lambda: litellm.APIError(status_code=409, **_kw()),
    "500": lambda: litellm.InternalServerError(**_kw(500)),
    "502": lambda: litellm.BadGatewayError(**_kw(502)),
    "503": lambda: litellm.ServiceUnavailableError(**_kw(503)),
    "504": lambda: litellm.APIError(status_code=504, **_kw()),
    "stream-error": lambda: litellm.exceptions.MidStreamFallbackError(
        message=PROVIDER_DETAIL, model="m", llm_provider="openai", original_exception=RETRYABLE_429()
    ),
}


def RETRYABLE_429():
    return litellm.RateLimitError(**_kw(429))


STOPPING = {
    "400": lambda: litellm.BadRequestError(**_kw(400)),
    "401": lambda: litellm.AuthenticationError(**_kw(401)),
    "403": lambda: litellm.PermissionDeniedError(**_kw(403)),
    "404": lambda: litellm.NotFoundError(**_kw(404)),
    "422": lambda: litellm.UnprocessableEntityError(**_kw(422)),
}


def server_error():
    return RETRYABLE["500"]()


# --- the fake provider layer ----------------------------------------------------------------------


def _replay(items):
    for item in items:
        if isinstance(item, BaseException):
            raise item
        yield item


class NoScriptLeft(BaseException):
    """A BaseException on purpose: the wrapper turns every Exception into an LLMError."""


class FakeProviders:
    def __init__(self):
        self.scripts = {"openai": [], "anthropic": []}
        self.calls = []

    def script(self, provider, *behaviours):
        self.scripts[provider].extend(behaviours)

    def count(self, provider):
        return sum(1 for call in self.calls if call["custom_llm_provider"] == provider)

    def calls_to(self, provider):
        return [call for call in self.calls if call["custom_llm_provider"] == provider]

    def _next(self, kwargs):
        self.calls.append(kwargs)
        script = self.scripts[kwargs["custom_llm_provider"]]
        if not script:
            raise NoScriptLeft(f"unexpected extra call to {kwargs['custom_llm_provider']}")
        return script.pop(0)

    def responses(self, **kwargs):
        behaviour = self._next(kwargs)
        if isinstance(behaviour, BaseException):
            raise behaviour
        return _replay(behaviour)

    async def aresponses(self, **kwargs):
        behaviour = self._next(kwargs)
        if isinstance(behaviour, BaseException):
            raise behaviour
        return behaviour


@pytest.fixture(autouse=True)
def settings_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-value")
    monkeypatch.setenv("LLM_MODEL", "configured-model")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def with_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-claude-value")
    monkeypatch.setenv("FALLBACK_MODEL", "claude-test")
    get_settings.cache_clear()


@pytest.fixture
def providers(monkeypatch):
    fake = FakeProviders()
    monkeypatch.setattr(litellm, "responses", fake.responses)
    monkeypatch.setattr(litellm, "aresponses", fake.aresponses)
    return fake


def stream_text(history=HISTORY):
    return list(llm_service.stream_estimation(history))


def estimate(text="A transcript."):
    return asyncio.run(llm_service.generate_estimation(text))


def assert_no_leak(exc):
    for secret in (PROVIDER_DETAIL, "PROVIDER-DETAIL", "fake-openai-value", "fake-claude-value"):
        assert secret not in str(exc)


# --- settings -------------------------------------------------------------------------------------


def test_settings_defaults_for_the_backup(monkeypatch):
    monkeypatch.delenv("FALLBACK_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.fallback_model == "claude-haiku-5-5"
    assert settings.llm_timeout_seconds == 60
    assert settings.llm_max_retries == 1


# --- 1. OpenAI works: Claude is not called --------------------------------------------------------


def test_openai_works_and_claude_is_not_called_in_a_stream(providers, with_claude):
    providers.script("openai", OPENAI_OK)
    stream = llm_service.stream_estimation(HISTORY)
    assert list(stream) == ["Hel", "lo"]
    assert providers.count("anthropic") == 0
    assert stream.used_fallback is False
    assert (stream.model, stream.provider) == ("gpt-test-2026", "openai")


def test_openai_works_and_claude_is_not_called_in_an_answer(providers, with_claude):
    providers.script("openai", answer("OpenAI answer", "gpt-test-2026", 123, 45))
    result = estimate()
    assert (result.estimation, result.model, result.provider) == ("OpenAI answer", "gpt-test-2026", "openai")
    assert (result.input_tokens, result.output_tokens) == (123, 45)
    assert providers.count("anthropic") == 0


def test_a_retry_on_openai_can_succeed_without_claude(providers, with_claude):
    providers.script("openai", RETRYABLE["500"](), answer("Second try", "gpt-test-2026"))
    assert estimate().estimation == "Second try"
    assert providers.count("openai") == 2
    assert providers.count("anthropic") == 0


# --- 2. Retryable errors, async: Claude answers with its own model, provider and tokens -----------


@pytest.mark.parametrize("name", sorted(RETRYABLE))
def test_each_retryable_error_sends_the_answer_to_claude(name, providers, with_claude):
    providers.script("openai", RETRYABLE[name](), RETRYABLE[name]())
    providers.script("anthropic", answer("Claude answer", "claude-test-x", 200, 77))
    result = estimate()
    assert result.estimation == "Claude answer"
    assert (result.model, result.provider) == ("claude-test-x", "anthropic")
    assert (result.input_tokens, result.output_tokens) == (200, 77)
    assert providers.count("openai") == 2  # the call and one retry
    assert providers.count("anthropic") == 1


# --- 3. The same, stream: the error comes before any text -----------------------------------------


@pytest.mark.parametrize("name", sorted(RETRYABLE))
def test_each_retryable_error_when_the_stream_opens_gives_only_claude_text(name, providers, with_claude):
    providers.script("openai", RETRYABLE[name](), RETRYABLE[name]())
    providers.script("anthropic", CLAUDE_OK)
    stream = llm_service.stream_estimation(HISTORY)
    assert list(stream) == ["Cla", "ude"]
    assert (stream.model, stream.provider) == ("claude-test-x", "anthropic")
    assert (stream.input_tokens, stream.output_tokens) == (200, 77)
    assert stream.used_fallback is True


# --- 4. Failure after the first text: error, no Claude, no retry ----------------------------------


def test_a_failure_after_the_first_text_stops_and_does_not_call_claude(providers, with_claude):
    providers.script("openai", [delta("Hi"), server_error()])
    items = iter(llm_service.stream_estimation(HISTORY))
    assert next(items) == "Hi"
    with pytest.raises(llm_wrapper.LLMStreamError) as caught:
        next(items)
    assert_no_leak(caught.value)
    assert providers.count("openai") == 1
    assert providers.count("anthropic") == 0


def test_a_failure_after_text_from_claude_stops_too(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", [delta("Cla"), server_error()])
    items = iter(llm_service.stream_estimation(HISTORY))
    assert next(items) == "Cla"
    with pytest.raises(llm_wrapper.LLMStreamError):
        next(items)
    assert providers.count("anthropic") == 1


# --- 5. A stream error before any text goes to Claude ---------------------------------------------


def test_a_stream_error_before_text_goes_to_claude(providers, with_claude):
    providers.script("openai", [server_error()], [server_error()])
    providers.script("anthropic", CLAUDE_OK)
    assert stream_text() == ["Cla", "ude"]
    assert providers.count("openai") == 2


# --- 6. Invalid prompt: stop ----------------------------------------------------------------------


def test_an_invalid_prompt_error_stops_without_claude(providers, with_claude):
    exc = STOPPING["400"]()
    exc.code = "invalid_prompt"
    providers.script("openai", [exc])
    with pytest.raises(llm_wrapper.LLMError) as caught:
        stream_text()
    assert_no_leak(caught.value)
    assert providers.count("openai") == 1
    assert providers.count("anthropic") == 0


# --- 7. 401 / 403 / 400 / 404 / 422: stop, no retry, no Claude ------------------------------------


@pytest.mark.parametrize("name", sorted(STOPPING))
def test_an_error_that_must_stop_does_not_reach_claude_in_an_answer(name, providers, with_claude):
    providers.script("openai", STOPPING[name]())
    with pytest.raises(llm_wrapper.LLMProviderError) as caught:
        estimate()
    assert_no_leak(caught.value)
    assert providers.count("openai") == 1
    assert providers.count("anthropic") == 0


@pytest.mark.parametrize("name", sorted(STOPPING))
def test_an_error_that_must_stop_does_not_reach_claude_in_a_stream(name, providers, with_claude):
    providers.script("openai", STOPPING[name]())
    with pytest.raises(llm_wrapper.LLMError):
        stream_text()
    assert providers.count("openai") == 1
    assert providers.count("anthropic") == 0


@pytest.mark.parametrize("name", sorted(STOPPING))
def test_an_error_that_must_stop_during_the_stream_does_not_reach_claude(name, providers, with_claude):
    providers.script("openai", [STOPPING[name]()])
    with pytest.raises(llm_wrapper.LLMStreamError):
        stream_text()
    assert providers.count("openai") == 1
    assert providers.count("anthropic") == 0


# --- 8. No Anthropic key (or an empty one): no backup ---------------------------------------------


@pytest.mark.parametrize("key", ["", "   "])
def test_without_an_anthropic_key_there_is_no_backup(key, monkeypatch, providers):
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    get_settings.cache_clear()
    providers.script("openai", server_error(), server_error(), server_error(), server_error())
    with pytest.raises(llm_wrapper.LLMError):
        estimate()
    with pytest.raises(llm_wrapper.LLMError):
        stream_text()
    assert providers.count("anthropic") == 0


# --- 9. Both fail: an error with no key and no provider detail ------------------------------------


def test_both_fail_in_an_answer_raises_an_error_without_secrets(providers, with_claude):
    claude_error = server_error()
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", claude_error, claude_error)
    with pytest.raises(llm_wrapper.LLMProviderError) as caught:
        estimate()
    assert_no_leak(caught.value)
    assert caught.value.__cause__ is claude_error
    assert providers.count("anthropic") == 2


def test_both_fail_in_a_stream_raises_an_error_without_secrets(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", server_error(), server_error())
    with pytest.raises(llm_wrapper.LLMError) as caught:
        stream_text()
    assert_no_leak(caught.value)
    assert caught.value.__cause__ is not None


def test_claude_failing_with_a_stopping_error_stops_without_a_retry(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", STOPPING["401"]())
    with pytest.raises(llm_wrapper.LLMProviderError):
        estimate()
    assert providers.count("anthropic") == 1


def test_using_the_backup_logs_one_warning_with_the_error_type_only(providers, with_claude, caplog):
    providers.script("openai", RETRYABLE["429"](), RETRYABLE["429"]())
    providers.script("anthropic", answer("ok", "claude-test-x"))
    with caplog.at_level(logging.WARNING, logger="app.services.llm_wrapper"):
        estimate()
    (record,) = [r for r in caplog.records if r.name == "app.services.llm_wrapper"]
    assert record.levelno == logging.WARNING
    assert "RateLimitError" in record.getMessage()
    assert "PROVIDER-DETAIL" not in record.getMessage()


# --- 10. What Claude receives ---------------------------------------------------------------------


def test_claude_receives_the_system_prompt_and_all_turns_in_order_in_a_stream(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", CLAUDE_OK)
    stream_text()
    (call,) = providers.calls_to("anthropic")
    assert call["input"] == [{"role": "system", "content": llm_service.build_system_prompt()}, *HISTORY]
    assert call["model"] == "claude-test"
    assert call["api_key"] == "fake-claude-value"
    assert call["max_output_tokens"] == 16000
    assert "temperature" not in call
    assert call["stream"] is True
    assert call["num_retries"] == 0
    assert call["timeout"] == 60


def test_claude_receives_the_system_prompt_and_the_transcript_in_an_answer(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", answer("ok", "claude-test-x"))
    estimate("The transcript.")
    (call,) = providers.calls_to("anthropic")
    assert call["input"] == [
        {"role": "system", "content": llm_service.build_system_prompt()},
        {"role": "user", "content": "The transcript."},
    ]
    assert call["api_key"] == "fake-claude-value"
    assert call["max_output_tokens"] == 16000
    assert "temperature" not in call


def test_openai_calls_pass_the_key_explicitly_and_do_not_retry_inside_litellm(providers):
    providers.script("openai", OPENAI_OK)
    stream_text()
    (call,) = providers.calls
    assert call["api_key"] == "fake-openai-value"
    assert call["custom_llm_provider"] == "openai"
    assert call["num_retries"] == 0
    assert "max_output_tokens" not in call


# --- 11. OpenAI refusal is shown, Claude is not called --------------------------------------------


def test_an_openai_refusal_is_shown_and_does_not_reach_claude(providers, with_claude):
    providers.script("openai", [refusal("I can't "), refusal("help with that."), completed("gpt-test-2026")])
    assert stream_text() == ["I can't ", "help with that."]
    assert providers.count("anthropic") == 0


# --- 12 / 13 / 14. Claude: cut-off, refusal after text, empty -------------------------------------


def test_claude_hitting_the_token_limit_keeps_the_text_and_the_reason(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", [delta("## Estimate: half"), incomplete("claude-test-x", "max_output_tokens")])
    stream = llm_service.stream_estimation(HISTORY)
    assert list(stream) == ["## Estimate: half"]
    assert stream.incomplete_reason == "max_output_tokens"
    assert (stream.input_tokens, stream.output_tokens) == (900, 16000)
    assert (stream.model, stream.provider) == ("claude-test-x", "anthropic")


def test_a_claude_refusal_after_text_keeps_the_text_and_says_refusal(providers, with_claude):
    # LiteLLM reports a Claude refusal as the incomplete reason "content_filter".
    providers.script("openai", server_error(), server_error())
    providers.script(
        "anthropic",
        [delta("Partial answer"), refusal("policy"), incomplete("claude-test-x", "content_filter", 200, 30)],
    )
    stream = llm_service.stream_estimation(HISTORY)
    assert list(stream) == ["Partial answer", "policy"]
    assert stream.incomplete_reason == "refusal"
    assert (stream.input_tokens, stream.output_tokens) == (200, 30)


def test_a_content_filter_stop_from_openai_keeps_its_own_reason(providers):
    providers.script("openai", [delta("Hi"), incomplete("gpt-test-2026", "content_filter")])
    stream = llm_service.stream_estimation(HISTORY)
    list(stream)
    assert stream.incomplete_reason == "content_filter"


def test_an_empty_claude_answer_yields_nothing(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", [completed("claude-test-x")])
    assert stream_text() == []


# --- 15. An empty OpenAI answer is not an error: no Claude ----------------------------------------


def test_an_empty_openai_answer_does_not_reach_claude(providers, with_claude):
    providers.script("openai", [completed("gpt-test-2026")])
    assert stream_text() == []
    assert providers.count("anthropic") == 0


def test_an_empty_openai_answer_in_an_answer_does_not_reach_claude(providers, with_claude):
    providers.script("openai", answer("", "gpt-test-2026"))
    assert estimate().estimation == ""
    assert providers.count("anthropic") == 0


# --- 16. Thinking content is never shown ----------------------------------------------------------


def test_thinking_events_are_not_shown_in_a_stream(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script(
        "anthropic",
        [reasoning("SECRET-THOUGHT"), delta("Cla"), reasoning("more thought"), delta("ude"), completed("claude-test-x")],
    )
    assert stream_text() == ["Cla", "ude"]


def test_thinking_is_not_in_an_answer(providers, with_claude):
    # output_text is the text of the answer only; LiteLLM keeps thinking in a separate output item.
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", answer("Claude answer", "claude-test-x"))
    assert "THOUGHT" not in estimate().estimation


# --- 17. Both fail in the API: 502 with the same text ---------------------------------------------


def test_both_providers_failing_gives_the_same_502(providers, with_claude, caplog):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", server_error(), server_error())
    from app.main import app

    with caplog.at_level(logging.ERROR):
        response = TestClient(app).post("/api/v1/estimate", json={"transcription": "A transcript."})
    assert response.status_code == 502
    assert response.json() == {"detail": "The LLM provider failed. Try again later."}
    assert any("InternalServerError" in record.getMessage() for record in caplog.records)
    assert not any("PROVIDER-DETAIL" in record.getMessage() for record in caplog.records)


def test_the_api_answers_with_the_backup_model_when_openai_is_down(providers, with_claude):
    providers.script("openai", server_error(), server_error())
    providers.script("anthropic", answer("Claude answer", "claude-test-x", 200, 77))
    from app.main import app

    response = TestClient(app).post("/api/v1/estimate", json={"transcription": "A transcript."})
    body = response.json()
    assert response.status_code == 200
    assert (body["estimation"], body["model"], body["provider"]) == ("Claude answer", "claude-test-x", "anthropic")
    assert (body["input_tokens"], body["output_tokens"]) == (200, 77)


# --- 19. A stream that is not read makes no provider call -----------------------------------------


def test_an_unread_stream_makes_no_provider_call(providers, with_claude):
    llm_service.stream_estimation(HISTORY)
    assert providers.calls == []


# --- the fake itself ------------------------------------------------------------------------------


def test_an_unscripted_call_is_not_swallowed_by_the_wrapper(providers):
    # An extra call must fail the test. The wrapper turns every Exception into an LLMError,
    # so the fake's "no script left" signal must not be an Exception.
    with pytest.raises(BaseException) as info:
        stream_text()
    assert not isinstance(info.value, Exception)
