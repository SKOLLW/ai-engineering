"""Tests for the Session 5 state models (network-free)."""

from __future__ import annotations

import uuid

import pytest

from app.config import Settings
from app.sessions import (
    ConversationHistory,
    ProjectMetadata,
    SessionNotFoundError,
    SessionStore,
    apply_extracted_metadata,
)


def test_metadata_is_empty():
    assert ProjectMetadata().is_empty()
    assert not ProjectMetadata(project_name="x").is_empty()
    assert not ProjectMetadata(mentioned_technologies=["Rails"]).is_empty()


def test_is_empty_counts_rejected_options():
    assert not ProjectMetadata(rejected_options=["Rails"]).is_empty()


def test_apply_none_scalar_keeps_old_name():
    old = ProjectMetadata(project_name="BookFlow", assumed_team_size=3, agreed_scope="A")
    new, warning = apply_extracted_metadata(old, ProjectMetadata())
    assert new.project_name == "BookFlow"
    assert new.assumed_team_size == 3
    assert new.agreed_scope == "A"
    assert warning is None
    assert new is not old


def test_apply_new_team_size_replaces():
    old = ProjectMetadata(assumed_team_size=3)
    new, _ = apply_extracted_metadata(old, ProjectMetadata(assumed_team_size=5))
    assert new.assumed_team_size == 5


def test_apply_forget_react_we_use_vue():
    old = ProjectMetadata(mentioned_technologies=["Rails", "React"])
    extracted = ProjectMetadata(mentioned_technologies=["Rails", "Vue"], rejected_options=["React"])
    new, warning = apply_extracted_metadata(old, extracted)
    assert new.mentioned_technologies == ["Rails", "Vue"]
    assert new.rejected_options == ["React"]
    assert warning is None


def test_apply_rejection_wins_over_mention():
    extracted = ProjectMetadata(
        mentioned_technologies=["Rails", "react"], rejected_options=["React"]
    )
    new, _ = apply_extracted_metadata(ProjectMetadata(), extracted)
    assert new.mentioned_technologies == ["Rails"]
    assert new.rejected_options == ["React"]


def test_apply_dropping_most_facts_keeps_old_lists_and_warns():
    old = ProjectMetadata(mentioned_technologies=["A", "B", "C", "D"])
    extracted = ProjectMetadata(mentioned_technologies=["A"], project_name="X")
    new, warning = apply_extracted_metadata(old, extracted)
    assert new.mentioned_technologies == ["A", "B", "C", "D"]
    assert (
        warning == "Project memory: the extractor dropped too many facts; kept the previous lists."
    )
    assert new.project_name == "X"


def test_apply_dropping_exactly_half_is_accepted():
    old = ProjectMetadata(mentioned_technologies=["A", "B"])
    new, warning = apply_extracted_metadata(old, ProjectMetadata(mentioned_technologies=["A"]))
    assert new.mentioned_technologies == ["A"]
    assert warning is None


def test_apply_cleans_the_extracted_values():
    old = ProjectMetadata(project_name="BookFlow")
    extracted = ProjectMetadata(
        project_name="x" * 121,
        agreed_scope="y" * 601,
        mentioned_technologies=["  Python ", "", "python", "z" * 61, "Redis"],
    )
    new, warning = apply_extracted_metadata(old, extracted)
    assert new.project_name == "BookFlow"
    assert new.agreed_scope is None
    assert new.mentioned_technologies == ["Python", "Redis"]
    assert warning is None


def test_apply_caps_list_at_30_items():
    extracted = ProjectMetadata(mentioned_technologies=[f"t{i}" for i in range(40)])
    new, _ = apply_extracted_metadata(ProjectMetadata(), extracted)
    assert len(new.mentioned_technologies) == 30


def test_history_rejects_zero_max_turns():
    with pytest.raises(ValueError):
        ConversationHistory(0)


def test_window_keeps_last_n_turns():
    history = ConversationHistory(6)
    for i in range(1, 9):
        history.add_turn(f"u{i}", f"a{i}")
    assert history.turn_count == 6
    assert len(history) == 6
    assert history.turns == [(f"u{i}", f"a{i}") for i in range(3, 9)]


def test_system_prompt_first_and_once():
    history = ConversationHistory(2)
    for i in range(5):
        history.add_turn(f"u{i}", f"a{i}")
    messages = history.to_messages_list("SYS")
    assert messages[0] == {"role": "system", "content": "SYS"}
    assert sum(1 for m in messages if m["role"] == "system") == 1
    assert [m["role"] for m in messages[1:]] == ["user", "assistant"] * 2
    assert messages[1]["content"] == "u3"


def test_system_prompt_is_regenerated_each_call():
    history = ConversationHistory(2)
    history.add_turn("u", "a")
    assert history.to_messages_list("one")[0]["content"] == "one"
    assert history.to_messages_list("two")[0]["content"] == "two"


def test_turns_returns_a_copy():
    history = ConversationHistory(2)
    history.add_turn("u", "a")
    history.turns.clear()
    assert len(history) == 1


def test_store_create_and_get():
    store = SessionStore(max_turns=3)
    session = store.create()
    assert uuid.UUID(session.session_id).version == 4
    assert store.get(session.session_id) is session
    assert len(store) == 1


def test_store_get_unknown_raises():
    with pytest.raises(SessionNotFoundError):
        SessionStore(max_turns=3).get("nope")


def test_sessions_do_not_share_history():
    store = SessionStore(max_turns=3)
    a, b = store.create(), store.create()
    a.history.add_turn("u", "a")
    assert len(a.history) == 1
    assert len(b.history) == 0
    assert a.metadata is not b.metadata


def test_settings_max_turns_default(monkeypatch):
    monkeypatch.delenv("MAX_TURNS", raising=False)
    assert Settings(OPENAI_API_KEY="test", _env_file=None).MAX_TURNS == 6
