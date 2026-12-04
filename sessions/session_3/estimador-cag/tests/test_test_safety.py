"""The test safety net itself: it must stay offline and it must not be swallowed by the wrapper."""

import os
import subprocess
import sys

import pytest

from app.config import get_settings
from app.services import llm_wrapper


def test_a_blocked_call_is_not_swallowed_by_the_wrapper(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    get_settings.cache_clear()
    # The wrapper turns every Exception into an LLMError. The lock must not be an Exception,
    # or a test that reaches a real provider could pass by accident.
    with pytest.raises(BaseException) as info:
        list(llm_wrapper.ChatStream([{"role": "user", "content": "hi"}]))
    assert not isinstance(info.value, Exception)


def test_collecting_the_stream_tests_looks_up_no_remote_host(tmp_path):
    # LiteLLM downloads its price list at import unless the offline switches were set first.
    # tests/test_llm_stream.py imports litellm before the wrapper: conftest must set them earlier.
    script = (
        "import socket, sys, pytest\n"
        "hosts = []\n"
        "def blocked(host, *a, **k):\n"
        "    hosts.append(host)\n"
        "    raise OSError('blocked')\n"
        "socket.getaddrinfo = blocked\n"
        "pytest.main(['-q', '--collect-only', '-p', 'no:cacheprovider', 'tests/test_llm_stream.py'])\n"
        "print('HOSTS', sorted(set(h for h in hosts if h not in ('localhost', '127.0.0.1'))))\n"
    )
    # This process already set the offline switches: the child must start without them.
    env = {k: v for k, v in os.environ.items() if not k.startswith("LITELLM")}
    env["OPENAI_API_KEY"] = "fake-key"
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=_project_dir(),
        env=env,
    )
    assert "HOSTS []" in result.stdout, result.stdout + result.stderr


def _project_dir():
    from pathlib import Path

    return str(Path(__file__).resolve().parent.parent)


def test_env_example_lists_the_same_retry_errors_as_the_readme():
    from pathlib import Path

    example = (Path(_project_dir()) / ".env.example").read_text(encoding="utf-8")
    for status in ("408", "409", "429", "5xx"):
        assert status in example
