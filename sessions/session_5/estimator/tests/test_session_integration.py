"""Step 7 integration tests (three of them).

They drive the whole ASGI app over HTTP with
``httpx.AsyncClient(transport=httpx.ASGITransport(app=app))``: routing, form
parsing, file extraction, prompt rendering, history window, memory and the
response schema all run for real. Only the LLM (and the metadata extractor
LLM) is fake, so the tests are network-free and deterministic.
"""

import httpx
import pytest

from app.config import Settings
from app.dependencies import get_session_estimation_service, get_session_store
from app.main import app
from app.schemas.estimation import EstimationResult, Phase
from app.services.session_estimation import SessionEstimationService
from app.sessions import ProjectMetadata, SessionStore
from tests.helpers import make_pdf

DESCRIPTION = "We want a web platform to manage bookings for dental clinics."

BASE_PHASES = [
    Phase(name="Discovery", duration_weeks=2, cost_eur=8000, summary="Requirements and design."),
    Phase(name="Build", duration_weeks=8, cost_eur=50000, summary="Implementation and tests."),
]
SAP_PHASE = Phase(
    name="SAP integration", duration_weeks=4, cost_eur=20000, summary="Connect to the ERP."
)


def _estimate(phases: list[Phase]) -> EstimationResult:
    return EstimationResult(
        summary="A booking platform for clinics with calendar and reminders.",
        confidence_pct=70,
        phases=phases,
        total_duration_weeks=sum(p.duration_weeks for p in phases),
        total_cost_eur=sum(p.cost_eur for p in phases),
    )


class FakeLLM:
    """Records every call. ``respond`` may pick the answer from the messages."""

    def __init__(self, respond=None) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.respond = respond or (lambda messages: _estimate(BASE_PHASES))

    def complete_structured_messages(self, *, messages, response_model, **kwargs):
        self.calls.append([dict(m) for m in messages])
        return self.respond(messages), {"model": "fake", "provider": "unknown", "latency_ms": 1}


class FakeExtractor:
    """Returns the scripted full memory for each call, in order."""

    def __init__(self, scripted: list[ProjectMetadata]) -> None:
        self.scripted = list(scripted)

    def extract(self, current, user_message, assistant_summary):
        return self.scripted.pop(0)


@pytest.fixture
def install(monkeypatch):
    """Wire a fake LLM (and extractor) into the real app. Cleans the overrides after."""

    def _install(llm: FakeLLM, extractor=None, max_turns: int = 6) -> SessionStore:
        store = SessionStore(max_turns=max_turns)
        service = SessionEstimationService(llm, metadata_extractor=extractor)
        monkeypatch.setattr("app.services.session_estimation.check_input", lambda *a, **k: None)
        app.dependency_overrides[get_session_store] = lambda: store
        app.dependency_overrides[get_session_estimation_service] = lambda: service
        return store

    yield _install
    app.dependency_overrides.pop(get_session_store, None)
    app.dependency_overrides.pop(get_session_estimation_service, None)


@pytest.fixture
async def http():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def _new_session(http: httpx.AsyncClient) -> str:
    response = await http.post("/sessions")
    assert response.status_code == 201
    return response.json()["session_id"]


async def _turn(http, session_id, transcript, files=None) -> httpx.Response:
    return await http.post(
        f"/sessions/{session_id}/estimate", data={"transcript": transcript}, files=files
    )


async def test_two_linked_turns_update_project_metadata(http, install):
    llm = FakeLLM()
    extractor = FakeExtractor(
        [
            ProjectMetadata(
                project_name="BookFlow",
                assumed_team_size=3,
                mentioned_technologies=["Rails", "React"],
            ),
            # The course extractor returns the FULL updated memory.
            ProjectMetadata(
                project_name="BookFlow",
                assumed_team_size=3,
                mentioned_technologies=["Rails", "Vue"],
                rejected_options=["React"],
            ),
        ]
    )
    install(llm, extractor)
    sid = await _new_session(http)

    first = await _turn(
        http,
        sid,
        "Project BookFlow: bookings for dental clinics. Team of 3, using Rails and React.",
    )
    second = await _turn(http, sid, "Forget React, we will use Vue")

    assert first.status_code == 200
    memory1 = first.json()["project_metadata"]
    assert memory1["project_name"] == "BookFlow"
    assert memory1["assumed_team_size"] == 3
    assert memory1["mentioned_technologies"] == ["Rails", "React"]

    assert second.status_code == 200
    memory2 = second.json()["project_metadata"]
    assert memory2["project_name"] == "BookFlow"
    assert memory2["assumed_team_size"] == 3
    assert "Vue" in memory2["mentioned_technologies"]
    assert "React" in memory2["rejected_options"]
    assert "React" not in memory2["mentioned_technologies"]

    # The memory from turn 1 was injected into the system prompt of turn 2.
    system_turn2 = llm.calls[1][0]
    assert system_turn2["role"] == "system"
    assert "Project name: BookFlow" in system_turn2["content"]


async def test_pdf_attachment_influences_estimate(http, install):
    # The statement asks for a qualitative check (the PDF changes the estimate).
    # Made deterministic here: the fake model reacts to the PDF text it receives.
    def respond(messages):
        if "SAP Business One" in messages[-1]["content"]:
            return _estimate([*BASE_PHASES, SAP_PHASE])
        return _estimate(BASE_PHASES)

    install(FakeLLM(respond))
    plain_sid = await _new_session(http)
    pdf_sid = await _new_session(http)
    pdf = make_pdf("Integration with SAP Business One ERP is required.")

    plain = await _turn(http, plain_sid, DESCRIPTION)
    with_pdf = await _turn(
        http, pdf_sid, DESCRIPTION, files=[("attachments", ("specs.pdf", pdf, "application/pdf"))]
    )

    assert plain.status_code == 200
    assert with_pdf.status_code == 200
    plain_body, pdf_body = plain.json(), with_pdf.json()
    assert pdf_body["result"]["total_cost_eur"] > plain_body["result"]["total_cost_eur"]
    assert "SAP integration" in [p["name"] for p in pdf_body["result"]["phases"]]
    assert pdf_body["attachments"][0]["filename"] == "specs.pdf"
    assert "SAP integration" not in [p["name"] for p in plain_body["result"]["phases"]]
    assert plain_body["attachments"] == []


async def test_history_sent_to_llm_never_exceeds_max_turns(http, install):
    # 6 is the default window; the check below keeps this test honest if it changes.
    max_turns = 6
    assert Settings(OPENAI_API_KEY="x", _env_file=None).MAX_TURNS == max_turns
    llm = FakeLLM()
    install(llm, max_turns=max_turns)
    sid = await _new_session(http)
    n_turns = 8

    for n in range(1, n_turns + 1):
        response = await _turn(http, sid, f"turn {n}: describe more of the dental booking tool")
        assert response.status_code == 200
        assert response.json()["turn_count"] == min(n, max_turns)

    assert len(llm.calls) == n_turns
    for messages in llm.calls:
        assert messages[0]["role"] == "system"
        assert [m["role"] for m in messages].count("system") == 1
        assert (len(messages) - 2) / 2 <= max_turns

    last = llm.calls[-1]
    assert len(last) == 14
    user_messages = [m["content"] for m in last if m["role"] == "user"]
    assert len(user_messages) == 7
    for expected, content in zip(range(2, n_turns + 1), user_messages, strict=True):
        assert f"turn {expected}:" in content
    assert not any("turn 1:" in c for c in user_messages)
