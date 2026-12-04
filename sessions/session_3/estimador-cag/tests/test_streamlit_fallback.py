"""Chat page with the backup model. Network-free: LiteLLM's streaming call is a scripted fake."""

from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from streamlit.testing.v1 import AppTest

from app.config import get_settings

APP_FILE = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
BACKUP_LINE = "Answered by the backup model (OpenAI failed)."


def delta(text):
    return SimpleNamespace(type="response.output_text.delta", delta=text)


def completed(model):
    usage = SimpleNamespace(input_tokens=11, output_tokens=7)
    return SimpleNamespace(type="response.completed", response=SimpleNamespace(model=model, usage=usage))


def server_error():
    return litellm.InternalServerError(message="PROVIDER-DETAIL", llm_provider="openai", model="m")


class NoScriptLeft(BaseException):
    """A BaseException on purpose: the wrapper turns every Exception into an LLMError."""


class FakeProviders:
    def __init__(self):
        self.scripts = {"openai": [], "anthropic": []}
        self.calls = []

    def count(self, provider):
        return sum(1 for call in self.calls if call["custom_llm_provider"] == provider)

    def responses(self, **kwargs):
        self.calls.append(kwargs)
        script = self.scripts[kwargs["custom_llm_provider"]]
        if not script:
            raise NoScriptLeft(f"unexpected extra call to {kwargs['custom_llm_provider']}")
        behaviour = script.pop(0)
        if isinstance(behaviour, BaseException):
            raise behaviour
        return iter(behaviour)


@pytest.fixture(autouse=True)
def settings_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-claude-value")
    monkeypatch.setenv("FALLBACK_MODEL", "claude-test")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def providers(monkeypatch):
    fake = FakeProviders()
    monkeypatch.setattr(litellm, "responses", fake.responses)
    return fake


def start():
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def send(app, text="Landing page with a blog."):
    return app.chat_input[0].set_value(text).run()


def sidebar_captions(app):
    return [caption.value for caption in app.sidebar.caption]


def test_both_providers_failing_shows_an_error_and_leaves_the_history_unchanged(providers):
    providers.scripts["openai"] += [server_error(), server_error()]
    providers.scripts["anthropic"] += [server_error(), server_error()]
    app = send(start())
    assert not app.exception
    assert len(app.error) == 1
    assert "PROVIDER-DETAIL" not in app.error[0].value
    assert "OpenAI" not in app.error[0].value  # the text is no longer about one provider
    assert app.session_state["messages"] == []
    assert "last_call" not in app.session_state


def test_an_empty_claude_answer_shows_an_error_and_saves_nothing(providers):
    providers.scripts["openai"] += [server_error(), server_error()]
    providers.scripts["anthropic"] += [[completed("claude-test-x")]]
    app = send(start())
    assert not app.exception
    assert len(app.error) == 1
    assert "empty answer" in app.error[0].value
    assert app.session_state["messages"] == []


def test_an_empty_openai_answer_is_not_sent_to_claude(providers):
    providers.scripts["openai"] += [[completed("gpt-test-2026")]]
    app = send(start())
    assert "empty answer" in app.error[0].value
    assert app.session_state["messages"] == []
    assert providers.count("anthropic") == 0


def test_the_sidebar_says_so_when_the_backup_answered(providers):
    providers.scripts["openai"] += [server_error(), server_error()]
    providers.scripts["anthropic"] += [[delta("Claude "), delta("answer"), completed("claude-test-x")]]
    app = send(start())
    assert not app.exception
    assert app.session_state["messages"][-1] == {"role": "assistant", "content": "Claude answer"}
    assert BACKUP_LINE in sidebar_captions(app)
    assert "claude-test-x" in [metric.value for metric in app.sidebar.metric]


def test_the_sidebar_has_no_backup_line_when_openai_answered(providers):
    providers.scripts["openai"] += [[delta("Hello"), completed("gpt-test-2026")]]
    app = send(start())
    assert not app.exception
    assert BACKUP_LINE not in sidebar_captions(app)
    assert providers.count("anthropic") == 0


def test_the_backup_line_goes_away_after_a_normal_answer(providers):
    providers.scripts["openai"] += [server_error(), server_error(), [delta("Hello"), completed("gpt-test-2026")]]
    providers.scripts["anthropic"] += [[delta("Claude"), completed("claude-test-x")]]
    app = send(start(), "First.")
    assert BACKUP_LINE in sidebar_captions(app)
    app = send(app, "Second.")
    assert BACKUP_LINE not in sidebar_captions(app)
