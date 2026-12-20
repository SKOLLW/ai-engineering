"""Conversational session state: history, memory and the in-process store.

Two kinds of state, with different lifetimes:

- History: the raw messages of the chat. A sliding window keeps only the
  last N turns, so old messages are lost on purpose (the prompt stays small).
- Memory: ``ProjectMetadata``, a few distilled facts (name, team size,
  technologies, scope). It is NOT cut by the window, so a fact said in turn 1
  survives even after turn 1 has left the history.

Why an in-process dict: it is the simplest store for the pre-session
exercise. The cost is accepted: a restart deletes every session, and several
replicas or workers do not share sessions. Persistence (Redis or a database)
comes later.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import BaseModel, Field

Message = dict[str, str]  # keys: "role", "content"


class ProjectMetadata(BaseModel):
    """Distilled facts about the project that survive the history window."""

    project_name: str | None = None
    assumed_team_size: int | None = Field(default=None, ge=1)
    mentioned_technologies: list[str] = Field(default_factory=list)
    agreed_scope: str | None = None
    # Options the user explicitly rejected (e.g. "Rails", "microservices").
    rejected_options: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        """True when no field holds a value."""
        return (
            self.project_name is None
            and self.assumed_team_size is None
            and not self.mentioned_technologies
            and self.agreed_scope is None
            and not self.rejected_options
        )


_MAX_ITEM_CHARS = 60
_MAX_ITEMS = 30
_MAX_NAME_CHARS = 120
_MAX_SCOPE_CHARS = 600
DROPPED_FACTS_WARNING = (
    "Project memory: the extractor dropped too many facts; kept the previous lists."
)


def _clean_scalar(value: str | None, max_chars: int) -> str | None:
    """Strip; blank or absurdly long values count as missing."""
    if value is None:
        return None
    value = value.strip()
    if not value or len(value) > max_chars:
        return None
    return value


def _clean_list(items: list[str]) -> list[str]:
    """Strip, drop blanks and long items, dedupe case-insensitively, cap the size."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        item = item.strip()
        if not item or len(item) > _MAX_ITEM_CHARS or item.lower() in seen:
            continue
        seen.add(item.lower())
        cleaned.append(item)
    return cleaned[:_MAX_ITEMS]


def apply_extracted_metadata(
    old: ProjectMetadata, extracted: ProjectMetadata
) -> tuple[ProjectMetadata, str | None]:
    """Combine the old memory with what the extractor returned.

    The extractor sees the whole current memory and returns the whole updated
    memory, so lists REPLACE the old ones. Code only guards against a bad
    extraction: a None scalar keeps the old value, a rejection wins over a
    mention, and a list that lost most of its facts is refused.

    Pure function. Returns ``(new_memory, warning_or_None)``.
    """
    name = _clean_scalar(extracted.project_name, _MAX_NAME_CHARS)
    scope = _clean_scalar(extracted.agreed_scope, _MAX_SCOPE_CHARS)
    rejected = _clean_list(extracted.rejected_options)
    rejected_keys = {r.lower() for r in rejected}
    mentioned = [
        t for t in _clean_list(extracted.mentioned_technologies) if t.lower() not in rejected_keys
    ]

    old_facts = [*old.mentioned_technologies, *old.rejected_options]
    kept_keys = {t.lower() for t in [*mentioned, *rejected]}
    dropped = sum(1 for fact in old_facts if fact.strip().lower() not in kept_keys)
    if len(old_facts) >= 2 and dropped * 2 > len(old_facts):
        mentioned = list(old.mentioned_technologies)
        rejected = list(old.rejected_options)
        warning: str | None = DROPPED_FACTS_WARNING
    else:
        warning = None

    new = ProjectMetadata(
        project_name=name if name is not None else old.project_name,
        assumed_team_size=(
            extracted.assumed_team_size
            if extracted.assumed_team_size is not None
            else old.assumed_team_size
        ),
        mentioned_technologies=mentioned,
        agreed_scope=scope if scope is not None else old.agreed_scope,
        rejected_options=rejected,
    )
    return new, warning


class ConversationHistory:
    """Sliding window over the last `max_turns` turns.

    A turn = one user message + one assistant message. Only turns are stored.
    The system prompt is NEVER stored here, so the window can never drop it:
    `to_messages_list` always puts a freshly passed system prompt first.
    """

    def __init__(self, max_turns: int) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.max_turns = max_turns
        self._turns: list[tuple[str, str]] = []

    def add_turn(self, user_content: str, assistant_content: str) -> None:
        """Append a turn; discard the oldest ones beyond `max_turns`."""
        self._turns.append((user_content, assistant_content))
        if len(self._turns) > self.max_turns:
            self._turns = self._turns[-self.max_turns :]

    def to_messages_list(self, system_prompt: str) -> list[Message]:
        """System prompt first, then kept turns as user/assistant, oldest first."""
        messages: list[Message] = [{"role": "system", "content": system_prompt}]
        for user_content, assistant_content in self._turns:
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": assistant_content})
        return messages

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    @property
    def turns(self) -> list[tuple[str, str]]:
        """A copy of the kept turns, for inspection."""
        return list(self._turns)


@dataclass
class Session:
    """One conversation: its window of history plus its distilled memory."""

    session_id: str
    history: ConversationHistory
    metadata: ProjectMetadata = field(default_factory=ProjectMetadata)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class SessionNotFoundError(KeyError):
    """Raised when a session id is unknown."""


class SessionStore:
    """In-process session store, safe for FastAPI's sync-endpoint thread pool."""

    def __init__(self, max_turns: int) -> None:
        self._max_turns = max_turns
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self) -> Session:
        session = Session(
            session_id=str(uuid.uuid4()),
            history=ConversationHistory(self._max_turns),
        )
        with self._lock:
            self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> Session:
        with self._lock:
            try:
                return self._sessions[session_id]
            except KeyError:
                raise SessionNotFoundError(session_id) from None

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)
