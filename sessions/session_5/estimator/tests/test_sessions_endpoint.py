"""POST /sessions: network-free tests with a fresh store per test."""

import uuid

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_session_store
from app.main import app
from app.sessions import SessionStore


@pytest.fixture
def store(client: TestClient) -> SessionStore:
    fresh = SessionStore(max_turns=6)
    app.dependency_overrides[get_session_store] = lambda: fresh
    yield fresh
    app.dependency_overrides.pop(get_session_store, None)


def test_create_session_returns_201_and_uuid4(client: TestClient, store: SessionStore):
    response = client.post("/sessions")

    assert response.status_code == 201
    session_id = response.json()["session_id"]
    assert uuid.UUID(session_id).version == 4


def test_two_calls_return_different_ids(client: TestClient, store: SessionStore):
    first = client.post("/sessions").json()["session_id"]
    second = client.post("/sessions").json()["session_id"]

    assert first != second
    assert len(store) == 2


def test_created_session_is_in_the_store_and_empty(client: TestClient, store: SessionStore):
    session_id = client.post("/sessions").json()["session_id"]

    session = store.get(session_id)
    assert len(session.history) == 0
    assert session.metadata.is_empty()
