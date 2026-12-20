"""Tests for the Streamlit conversation client. Network-free: httpx.post is patched."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")

TURN_BODY = {
    "session_id": "sess-1",
    "result": {
        "summary": "A booking app.",
        "confidence_pct": 80,
        "phases": [
            {"name": "Build", "duration_weeks": 4, "cost_eur": 20000, "summary": "Code it"},
        ],
        "total_duration_weeks": 4,
        "total_cost_eur": 20000,
    },
    "prompt_version": "v2",
    "turn_count": 1,
    "max_turns": 6,
    "attachments": [],
    "warnings": ["Be careful"],
    "project_metadata": {
        "project_name": "BookFlow",
        "assumed_team_size": 3,
        "mentioned_technologies": ["React", "Postgres"],
        "agreed_scope": "",
        "rejected_options": [],
    },
}


def _resp(status: int, body: dict) -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.json.return_value = body
    r.text = str(body)
    return r


def _fake_post(turn_status: int = 200, turn_body: dict | None = None):
    """Return (fake post function, list of recorded URLs). Session ids are s1, s2, ..."""
    calls: list[str] = []

    def post(url, **kwargs):
        calls.append(url)
        if url.endswith("/sessions"):
            n = sum(1 for u in calls if u.endswith("/sessions"))
            return _resp(201, {"session_id": f"s{n}"})
        return _resp(turn_status, turn_body if turn_body is not None else TURN_BODY)

    return post, calls


def _submit(at: AppTest, text: str = "We want a booking app") -> None:
    at.text_area[0].set_value(text)
    # The form submit button is the only button in the main area.
    [b for b in at.button if b.label == "Send"][0].click()
    at.run(timeout=30)


def test_session_is_created_once_across_reruns():
    post, calls = _fake_post()
    with patch("httpx.post", side_effect=post):
        at = AppTest.from_file(APP, default_timeout=30).run()
        first_id = at.session_state["session_id"]
        at.run()
    assert [u for u in calls if u.endswith("/sessions")] == [calls[0]]
    assert at.session_state["session_id"] == first_id == "s1"


def test_turn_is_sent_and_sidebar_shows_metadata():
    post, calls = _fake_post()
    with patch("httpx.post", side_effect=post):
        at = AppTest.from_file(APP, default_timeout=30).run()
        _submit(at)
    assert calls[-1].endswith("/sessions/s1/estimate")
    sidebar = " ".join(m.value for m in at.sidebar.markdown)
    assert "BookFlow" in sidebar
    assert "React, Postgres" in sidebar
    assert "1 of 6" in sidebar
    assert len(at.chat_message) == 2


def test_new_conversation_resets_session_and_turns():
    post, _ = _fake_post()
    with patch("httpx.post", side_effect=post):
        at = AppTest.from_file(APP, default_timeout=30).run()
        _submit(at)
        assert len(at.chat_message) == 2
        [b for b in at.sidebar.button if b.label == "New conversation"][0].click()
        at.run()
    assert at.session_state["session_id"] == "s2"
    assert len(at.chat_message) == 0
    assert at.session_state["metadata"] is None


def test_404_on_a_turn_says_the_session_was_lost():
    post, _ = _fake_post(turn_status=404, turn_body={"detail": "Session not found"})
    with patch("httpx.post", side_effect=post):
        at = AppTest.from_file(APP, default_timeout=30).run()
        _submit(at)
    assert any("lost this session" in e.value for e in at.error)
    assert len(at.chat_message) == 0


def test_400_shows_the_guardrail_message():
    post, _ = _fake_post(
        turn_status=400, turn_body={"detail": {"reason": "pii", "message": "No personal data"}}
    )
    with patch("httpx.post", side_effect=post):
        at = AppTest.from_file(APP, default_timeout=30).run()
        _submit(at)
    assert any("No personal data" in e.value for e in at.error)


def test_send_turn_builds_multipart_with_files_under_attachments():
    # The functions sit above the page body; load only that part of the script.
    ns = {}
    source = Path(APP).read_text(encoding="utf-8").split("st.set_page_config")[0]
    exec(compile(source, APP, "exec"), ns)

    with patch("httpx.post", return_value=_resp(200, TURN_BODY)) as mocked:
        ns["send_turn"](
            "http://x",
            "abc",
            "hello",
            [("a.pdf", b"%PDF", "application/pdf"), ("b.docx", b"PK", "application/zip")],
            {"project_type": "web_saas", "detail_level": "medium", "output_format": "narrative"},
        )
    args, kwargs = mocked.call_args
    assert args[0] == "http://x/sessions/abc/estimate"
    assert kwargs["data"]["transcript"] == "hello"
    assert kwargs["data"]["output_format"] == "narrative"
    assert [f[0] for f in kwargs["files"]] == ["attachments", "attachments"]
    assert [f[1][0] for f in kwargs["files"]] == ["a.pdf", "b.docx"]
