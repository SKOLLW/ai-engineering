"""Streamlit client for the conversational estimator (Session 5).

The page talks to the session API of the FastAPI service:
``POST /sessions`` starts a conversation, ``POST /sessions/{id}/estimate``
sends one turn (transcript + optional PDF/DOCX files, multipart). The service
URL is read from ``ESTIMATOR_API_BASE_URL``. The Session 4 JSON endpoint
(``/api/v1/estimate``) still exists in the API, but this page no longer uses it.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
TIMEOUT = httpx.Timeout(180.0, connect=10.0)  # LLM calls are slow

PROJECT_TYPES = ["mobile_app", "web_saas", "internal_tool", "data_pipeline"]
DETAIL_LEVELS = ["summary", "medium", "detailed"]
OUTPUT_FORMATS = ["phases_table", "line_items", "narrative"]


class ApiError(Exception):
    """A failure we can show to the user as is. ``status`` is the HTTP status, if any."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _detail_text(response: Any) -> str:
    """Pull a readable message out of an error response."""
    try:
        detail = response.json().get("detail")
    except Exception:
        return response.text
    if isinstance(detail, dict):  # guardrail: {reason, message}
        return str(detail.get("message") or detail)
    return str(detail)


def create_session(base_url: str) -> str:
    """``POST /sessions``: start a conversation and return its id."""
    try:
        response = httpx.post(f"{base_url.rstrip('/')}/sessions", timeout=TIMEOUT)
    except httpx.HTTPError as exc:
        raise ApiError(f"Could not reach the estimator at {base_url}: {exc}") from exc
    if response.status_code != 201:
        raise ApiError(
            f"Could not create a session ({response.status_code}): {_detail_text(response)}",
            response.status_code,
        )
    return response.json()["session_id"]


def send_turn(
    base_url: str,
    session_id: str,
    transcript: str,
    files: list[tuple[str, bytes, str]],
    options: dict[str, str],
) -> dict[str, Any]:
    """``POST /sessions/{id}/estimate``: one turn, multipart.

    ``files`` is a list of ``(filename, content, mime_type)``. Every file goes
    under the same repeated field name ``attachments``.
    """
    url = f"{base_url.rstrip('/')}/sessions/{session_id}/estimate"
    data = {"transcript": transcript, **options}
    multipart = [("attachments", (name, content, mime)) for name, content, mime in files]
    try:
        response = httpx.post(url, data=data, files=multipart or None, timeout=TIMEOUT)
    except httpx.HTTPError as exc:
        raise ApiError(f"Could not reach the estimator at {base_url}: {exc}") from exc

    status = response.status_code
    if status == 200:
        return response.json()
    detail = _detail_text(response)
    if status == 404:
        raise ApiError(
            "The server lost this session (it was probably restarted). "
            "Click 'New conversation' in the sidebar to start again.",
            status,
        )
    if status == 400:
        raise ApiError(f"Blocked by the input guardrail: {detail}", status)
    if status in (413, 415, 422):
        raise ApiError(f"The request was rejected ({status}): {detail}", status)
    if status == 502:
        raise ApiError("The language model failed upstream. Try again in a moment.", status)
    raise ApiError(f"Unexpected response {status}: {detail}", status)


def _as_text(value: Any) -> str:
    """Lists as comma text, empty values as a dash."""
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value)
    return str(value) if value else "—"


def _render_turn(turn: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.write(turn["transcript"])
        if turn["file_names"]:
            st.caption("Attached: " + ", ".join(turn["file_names"]))
    result = turn["response"]["result"]
    with st.chat_message("assistant"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Total", f"{result['total_cost_eur']:,.0f} EUR")
        c2.metric("Duration", f"{result['total_duration_weeks']} weeks")
        c3.metric("Confidence", f"{result['confidence_pct']}%")
        st.dataframe(
            [
                {
                    "Phase": p["name"],
                    "Weeks": p["duration_weeks"],
                    "EUR": p["cost_eur"],
                    "Summary": p["summary"],
                }
                for p in result["phases"]
            ],
            hide_index=True,
        )
        st.write(result["summary"])


def _start_conversation() -> None:
    """Create a session and reset everything the page shows."""
    st.session_state.session_id = create_session(API_BASE_URL)
    st.session_state.turns = []  # the page's own display list
    st.session_state.metadata = None
    st.session_state.warnings = []
    st.session_state.turn_count = 0
    st.session_state.max_turns = None


st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")

# Streamlit reruns this whole script on every click. Create the session ONLY
# when it is missing, otherwise every interaction would start a new one.
if "session_id" not in st.session_state:
    try:
        _start_conversation()
    except ApiError as exc:
        st.error(str(exc))
        st.stop()

with st.sidebar:
    st.header("Conversation")
    st.caption(f"Session `{st.session_state.session_id[:8]}`")
    max_turns = st.session_state.max_turns
    st.write(
        f"Turns kept by the server: {st.session_state.turn_count} of "
        f"{max_turns if max_turns is not None else '?'}"
    )
    st.subheader("Project metadata")
    st.caption(
        "Memory (what the server remembers: this metadata and the last turns) "
        "is not the same as history (every turn shown on this page)."
    )
    meta = st.session_state.metadata or {}
    for label, key in [
        ("Project name", "project_name"),
        ("Team size", "assumed_team_size"),
        ("Technologies", "mentioned_technologies"),
        ("Agreed scope", "agreed_scope"),
        ("Rejected options", "rejected_options"),
    ]:
        st.markdown(f"**{label}:** {_as_text(meta.get(key))}")
    if st.session_state.warnings:
        st.subheader("Warnings")
        for warning in st.session_state.warnings:
            st.warning(warning)
    if st.button("New conversation"):
        try:
            _start_conversation()
        except ApiError as exc:
            st.error(str(exc))
        else:
            st.rerun()

# The server keeps only a sliding window of the last turns; this list is what
# the page shows, so it can be longer than "turns kept by the server".
for turn in st.session_state.turns:
    _render_turn(turn)

with st.form("turn_form", clear_on_submit=True):
    transcript = st.text_area(
        "Transcript",
        height=160,
        placeholder="Paste the meeting transcript or your next message…",
    )
    uploads = st.file_uploader("Attachments", type=["pdf", "docx"], accept_multiple_files=True)
    col1, col2, col3 = st.columns(3)
    project_type = col1.selectbox("Project type", PROJECT_TYPES, index=1)
    detail_level = col2.selectbox("Detail level", DETAIL_LEVELS, index=1)
    output_format = col3.selectbox("Output format", OUTPUT_FORMATS, index=0)
    submitted = st.form_submit_button("Send", type="primary")

if submitted:
    if not transcript.strip():
        st.error("Write something in the transcript first.")
    else:
        files = [(f.name, f.getvalue(), f.type or "application/octet-stream") for f in uploads]
        options = {
            "project_type": project_type,
            "detail_level": detail_level,
            "output_format": output_format,
        }
        try:
            with st.spinner("Calling the estimator service…"):
                body = send_turn(
                    API_BASE_URL, st.session_state.session_id, transcript.strip(), files, options
                )
        except ApiError as exc:
            st.error(str(exc))
        else:
            st.session_state.turns.append(
                {
                    "transcript": transcript.strip(),
                    "file_names": [f[0] for f in files],
                    "response": body,
                }
            )
            st.session_state.metadata = body.get("project_metadata")
            st.session_state.warnings = body.get("warnings", [])
            st.session_state.turn_count = body.get("turn_count", 0)
            st.session_state.max_turns = body.get("max_turns")
            st.rerun()
