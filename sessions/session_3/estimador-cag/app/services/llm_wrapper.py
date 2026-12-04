"""The one place that talks to an LLM provider: OpenAI first, Claude as an ordered backup.

Rules (see README, "LLM wrapper"):
- Providers are tried in a fixed order, with explicit calls. LiteLLM's Router is not used: its
  fallback also fires on 400, 401, 403, 404 and 422, where this project must stop.
- Retryable errors (timeout, connection, 408, 409, 429, 5xx): retry once on the same provider,
  then go to the next one, but only if no text was shown yet. Any other error stops at once.
- An answer never mixes two models: once the first text is shown, a failure ends the answer.
- LiteLLM's Responses API is used (not chat completions): chat completions drops OpenAI refusal
  text, renames the model and invents token counts when the provider sent none.
"""

import asyncio
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass

# LiteLLM reads these when it is imported: stay offline (no price list or other download).
os.environ["LITELLM_OFFLINE_MODE"] = "true"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["LITELLM_LOG"] = "CRITICAL"

import litellm  # noqa: E402
import openai  # noqa: E402

from app.config import get_settings  # noqa: E402

# No prompts or keys in LiteLLM's own logs, and no debug banner.
litellm.suppress_debug_info = True
litellm.turn_off_message_logging = True
for _name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)

CLAUDE_MAX_OUTPUT_TOKENS = 16000
RETRY_DELAY_SECONDS = 0.5  # pause before the retry on the same provider
_RETRYABLE_STATUS = {408, 409, 429}


class LLMError(RuntimeError):
    """Base error of the wrapper. Its message never holds a key or provider text."""


class LLMProviderError(LLMError):
    """A provider call failed before any answer started (the cause is chained)."""


class LLMStreamError(LLMError):
    """A provider failed while its answer was streaming (the cause is chained)."""


@dataclass(frozen=True)
class _Target:
    provider: str  # "openai" or "anthropic"
    model: str
    api_key: str
    max_output_tokens: int | None


@dataclass
class Completion:
    text: str
    model: str
    provider: str
    input_tokens: int | None  # None: the provider sent no usage
    output_tokens: int | None
    used_fallback: bool
    incomplete_reason: str | None = None  # why the answer stopped early (e.g. max_output_tokens)


def _real_usage(usage) -> tuple[int | None, int | None]:
    """The token counts the provider really sent, or (None, None).

    When a provider sends no usage, LiteLLM fills in an estimate (OpenAI stream: counted by LiteLLM
    itself, e.g. 23/2; Claude: 0/0). Those are not real numbers. The estimate is told apart by
    input_tokens being 0 or by input_tokens_details being None; real usage has neither.
    This depends on LiteLLM 1.110.4 (pinned): check it again when LiteLLM is upgraded. The test
    tests/test_llm_usage.py runs the real LiteLLM and fails if this stops working.
    """
    if usage is None or not usage.input_tokens or getattr(usage, "input_tokens_details", True) is None:
        return None, None
    return usage.input_tokens, usage.output_tokens


def _incomplete_reason(response, target: _Target) -> str | None:
    """Why the provider stopped early, or None. The same values for the API and the chat."""
    reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
    if target.provider == "anthropic" and reason == "content_filter":
        reason = "refusal"  # LiteLLM's name for a Claude refusal
    return reason


def _targets() -> list[_Target]:
    """OpenAI first; Claude second, only when an Anthropic key is set."""
    settings = get_settings()
    targets = [_Target("openai", settings.llm_model, settings.openai_api_key.get_secret_value(), None)]
    key = settings.anthropic_api_key.get_secret_value().strip() if settings.anthropic_api_key else ""
    if key:
        targets.append(_Target("anthropic", settings.fallback_model, key, CLAUDE_MAX_OUTPUT_TOKENS))
    return targets


def _call_kwargs(target: _Target, messages: list[dict[str, str]], stream: bool) -> dict:
    kwargs = {
        "model": target.model,
        "custom_llm_provider": target.provider,
        "input": messages,
        "api_key": target.api_key,  # always explicit, never read from the environment by LiteLLM
        "timeout": get_settings().llm_timeout_seconds,
        "num_retries": 0,  # this module owns the retries
        "stream": stream,
    }
    if target.max_output_tokens:
        kwargs["max_output_tokens"] = target.max_output_tokens
    return kwargs


def _status(exc: BaseException) -> int | None:
    try:
        return int(getattr(exc, "status_code", None))
    except (TypeError, ValueError):
        return None


def _is_retryable(exc: BaseException) -> bool:
    """Decide by status code: for OpenAI, LiteLLM puts every HTTP error in one class."""
    original = getattr(exc, "original_exception", None) or exc  # a stream error wraps the real one
    if getattr(original, "code", None) == "invalid_prompt":
        return False
    if isinstance(original, (openai.APITimeoutError, openai.APIConnectionError)):
        return True
    status = _status(exc)
    return status is not None and (status in _RETRYABLE_STATUS or status >= 500)


def _message(exc: BaseException) -> str:
    """A fixed phrase per kind of failure. Never the provider text, which can echo details."""
    original = getattr(exc, "original_exception", None) or exc
    status = _status(exc)
    if isinstance(original, openai.APITimeoutError) or status == 408:
        kind = "request timed out"
    elif isinstance(original, openai.APIConnectionError):
        kind = "could not connect to the provider"
    elif status == 429:
        kind = "rate limit or quota reached"
    elif status is not None and status >= 500:
        kind = "provider server down or failing"
    elif status in (401, 403):
        kind = "credentials rejected"
    elif status is not None:
        kind = "request rejected"
    else:
        kind = "call failed"
    return f"The LLM call failed: {kind}."


def _log_fallback(exc: BaseException) -> None:
    original = getattr(exc, "original_exception", None) or exc
    logger.warning("OpenAI failed (%s): using the backup model.", type(original).__name__)


async def acomplete(messages: list[dict[str, str]]) -> Completion:
    """One answer, not streamed. For the FastAPI endpoint (async)."""
    targets = _targets()
    retries = get_settings().llm_max_retries
    last: BaseException | None = None
    for index, target in enumerate(targets):
        for attempt in range(retries + 1):
            try:
                response = await litellm.aresponses(**_call_kwargs(target, messages, stream=False))
            except Exception as exc:
                last = exc
                if not _is_retryable(exc):
                    raise LLMProviderError(_message(exc)) from exc
                if attempt < retries:
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                continue
            input_tokens, output_tokens = _real_usage(getattr(response, "usage", None))
            return Completion(
                text=response.output_text,
                model=response.model,
                provider=target.provider,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                used_fallback=index > 0,
                incomplete_reason=_incomplete_reason(response, target),
            )
        if index + 1 < len(targets):
            _log_fallback(last)
    raise LLMProviderError(_message(last)) from last


def _close_quietly(events) -> None:
    """Close the provider stream, so the HTTP connection is freed and the provider stops sending.

    LiteLLM's stream object wraps the real one; closing it is what ends the connection. A failure
    to close is only logged: it must not hide the answer or the error that came first.
    """
    closer = getattr(getattr(events, "litellm_custom_stream_wrapper", events), "close", None)
    if closer is None:
        return
    try:
        closer()
    except Exception as exc:  # noqa: BLE001 - nothing may escape from a cleanup
        logger.debug("Closing the provider stream failed (%s).", type(exc).__name__)


class ChatStream:
    """Streams the answer to a list of messages and keeps the call metrics.

    Iterate it to get the text as plain str (what st.write_stream expects). The request starts
    on the first iteration, not in __init__. When the loop ends, model, provider, input_tokens
    and output_tokens say who answered. Tokens stay None if the provider sent no usage.
    incomplete_reason is set when the answer stopped early; used_fallback is True when Claude
    answered.
    """

    def __init__(self, messages: list[dict[str, str]]):
        self._messages = list(messages)  # a copy: the caller keeps its own list
        self.model: str | None = None
        self.provider: str = get_settings().llm_provider
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.incomplete_reason: str | None = None
        self.used_fallback: bool = False

    def _start_attempt(self, target: _Target, index: int) -> None:
        # Nothing was shown yet when an attempt starts, so earlier numbers are dropped.
        self.model = self.input_tokens = self.output_tokens = self.incomplete_reason = None
        self.provider = target.provider
        self.used_fallback = index > 0

    def __iter__(self) -> Iterator[str]:
        targets = _targets()
        retries = get_settings().llm_max_retries
        shown = False
        last: BaseException | None = None
        last_error_class = LLMProviderError
        for index, target in enumerate(targets):
            for attempt in range(retries + 1):
                self._start_attempt(target, index)
                error_class = LLMProviderError  # until the provider has started to answer
                events = None
                try:
                    events = litellm.responses(**_call_kwargs(target, self._messages, stream=True))
                    error_class = LLMStreamError
                    for event in events:
                        text = self._read_event(event, target)
                        if text:
                            shown = True
                            yield text
                except Exception as exc:
                    last, last_error_class = exc, error_class
                    if shown or not _is_retryable(exc):
                        raise error_class(_message(exc)) from exc
                    if attempt < retries:
                        time.sleep(RETRY_DELAY_SECONDS)
                    continue
                finally:
                    _close_quietly(events)  # also when the consumer stops early (GeneratorExit)
                return
            if index + 1 < len(targets):
                _log_fallback(last)
        raise last_error_class(_message(last)) from last

    def _read_event(self, event, target: _Target) -> str | None:
        # A refusal is the model's answer: it streams like text so the user sees it.
        # Thinking events have other types and are never shown.
        if event.type in ("response.output_text.delta", "response.refusal.delta"):
            return event.delta
        if event.type == "response.completed":
            self._read_metrics(event.response)
        elif event.type == "response.incomplete":
            # Cut off (e.g. token limit): keep the partial text and the real metrics.
            self._read_metrics(event.response)
            self.incomplete_reason = _incomplete_reason(event.response, target)
        return None

    def _read_metrics(self, response) -> None:
        self.model = response.model
        self.input_tokens, self.output_tokens = _real_usage(response.usage)
