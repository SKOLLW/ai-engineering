"""Stress test inputs: scenarios and PDF fixtures. Network-free."""

import dataclasses
import re

import pytest

from app.attachments.extractor import extract_text
from app.guardrails.input import check_input
from app.sessions.compression.anchors import AnchorDetector
from app.sessions.models import Message, ProjectMetadata
from app.sessions.tier_resolver import Tier, resolve_tier
from evals.stress.fixtures.build_pdfs import ATTACHMENT_FACT, build_all, build_pdf
from evals.stress.scenarios import SCENARIOS, TURN_CHECKPOINTS, Scenario

NAMES = ("growing", "pivot", "contradiction")
SIZES = (5, 20, 50, 100)
APP_CAP = 60_000
UNCAPPED = 1_000_000

ALL_TURNS = [(name, turn) for name in NAMES for turn in SCENARIOS[name].turns]
ALL_FACTS = sorted({t.fact_to_remember for _, t in ALL_TURNS if t.fact_to_remember})


def _anchored(text: str) -> bool:
    return AnchorDetector().detect(Message(role="user", content=text)).is_anchor


def _facts(name: str) -> dict[int, str]:
    return {t.turn_index: t.fact_to_remember for t in SCENARIOS[name].turns if t.fact_to_remember}


def test_scenario_names_and_checkpoints():
    assert tuple(SCENARIOS) == NAMES
    assert all(SCENARIOS[n].name == n for n in NAMES)
    assert TURN_CHECKPOINTS == (1, 3, 6, 10, 20)


def test_scenario_is_frozen():
    scenario = SCENARIOS["growing"]
    assert isinstance(scenario, Scenario)
    with pytest.raises(dataclasses.FrozenInstanceError):
        scenario.name = "other"


@pytest.mark.parametrize("name", NAMES)
def test_twenty_turns_in_order(name):
    turns = SCENARIOS[name].turns
    assert [t.turn_index for t in turns] == list(range(1, 21))


@pytest.mark.parametrize("name", NAMES)
def test_first_n_turns(name):
    scenario = SCENARIOS[name]
    for n in TURN_CHECKPOINTS:
        assert scenario.first(n) == scenario.turns[:n]


@pytest.mark.parametrize(("name", "turn"), ALL_TURNS)
def test_transcript_reads_like_a_client(name, turn):
    assert len(turn.transcript) >= 20
    sentences = [s for s in re.split(r"(?<=[.?!])\s+", turn.transcript) if s]
    low, high = (5, 7) if turn.turn_index == 1 else (1, 3)
    assert low <= len(sentences) <= high


@pytest.mark.parametrize("name", NAMES)
def test_turn_one_describes_the_project(name):
    assert 600 <= len(SCENARIOS[name].turns[0].transcript) <= 800


@pytest.mark.parametrize("name", NAMES)
def test_fact_is_in_its_own_turn_and_no_other(name):
    for index, fact in _facts(name).items():
        hits = [t.turn_index for t in SCENARIOS[name].turns if fact.lower() in t.transcript.lower()]
        assert hits == [index], fact


@pytest.mark.parametrize("name", NAMES)
def test_project_name_only_in_turn_one(name):
    assert _facts(name)[1] == "Nimbus"


def test_growing_has_a_fact_on_every_turn():
    facts = _facts("growing")
    assert len(facts) == 20
    assert len(set(facts.values())) == 20


def test_superseded_facts():
    assert SCENARIOS["growing"].superseded == {}
    assert SCENARIOS["pivot"].superseded == {"React": 5}
    assert SCENARIOS["contradiction"].superseded == {"30,000": 8}
    for name in NAMES:
        introduced = {fact: index for index, fact in _facts(name).items()}
        for fact, stops_at in SCENARIOS[name].superseded.items():
            assert introduced[fact] < stops_at <= 20


def test_pivot_replaces_react_with_flutter():
    facts = _facts("pivot")
    assert facts[2] == "React"
    assert facts[5] == "Flutter"
    turn_five = SCENARIOS["pivot"].turns[4].transcript.lower()
    assert "react" not in turn_five
    assert "drop" in turn_five


def test_contradiction_budgets():
    turns = SCENARIOS["contradiction"].turns
    assert "The budget is locked at 30,000 EUR" in turns[2].transcript
    assert "The budget is locked at 80,000 EUR" in turns[7].transcript
    assert _facts("contradiction")[3] == "30,000"
    assert _facts("contradiction")[8] == "80,000"
    money = re.compile(r"budget|eur|€|\$|\d{1,3},\d{3}", re.IGNORECASE)
    assert [t.turn_index for t in turns if money.search(t.transcript)] == [3, 8]


@pytest.mark.parametrize(("name", "turn"), ALL_TURNS)
def test_no_guardrail_rejection(name, turn):
    check_input(turn.transcript, openai_client=None)


@pytest.mark.parametrize(("name", "turn"), ALL_TURNS)
def test_anchors_only_on_contradiction_budget_turns(name, turn):
    expected = name == "contradiction" and turn.turn_index in (3, 8)
    assert _anchored(turn.transcript) is expected


@pytest.mark.parametrize(("name", "turn"), ALL_TURNS)
def test_default_tier(name, turn):
    tier, _ = resolve_tier(transcript=turn.transcript, metadata=ProjectMetadata())
    assert tier is Tier.DEFAULT


@pytest.fixture(scope="module")
def pdfs(tmp_path_factory):
    paths = build_all(tmp_path_factory.mktemp("pdfs"))
    return dict(zip(SIZES, paths, strict=True))


def _text(path, max_chars=UNCAPPED) -> str:
    return extract_text(filename=path.name, content=path.read_bytes(), max_chars=max_chars)


@pytest.mark.parametrize("size", SIZES)
def test_pdf_text_size(pdfs, size):
    assert pdfs[size].name == f"attach_{size}kb.pdf"
    assert len(_text(pdfs[size])) == pytest.approx(size * 1000, rel=0.05)


def test_pdf_build_is_deterministic(tmp_path):
    first = build_pdf(5, tmp_path / "a").read_bytes()
    second = build_pdf(5, tmp_path / "b").read_bytes()
    assert first == second


@pytest.mark.parametrize("size", SIZES)
def test_marker_once_and_only_in_last_paragraph(pdfs, size):
    text = _text(pdfs[size])
    assert ATTACHMENT_FACT == "Quillmark"
    assert text.count(ATTACHMENT_FACT) == 1
    assert len(text) - text.index(ATTACHMENT_FACT) < 200


@pytest.mark.parametrize(("size", "survives"), [(5, True), (20, True), (50, True), (100, False)])
def test_marker_under_app_cap(pdfs, size, survives):
    assert (ATTACHMENT_FACT in _text(pdfs[size], APP_CAP)) is survives


@pytest.mark.parametrize("size", SIZES)
def test_filler_is_clean(pdfs, size):
    text = _text(pdfs[size])
    flat = " ".join(text.split()).lower()
    for fact in ALL_FACTS:
        assert fact.lower() not in flat, fact
    for candidate in (text, flat):
        check_input(candidate, openai_client=None)
        assert not _anchored(candidate)
        tier, _ = resolve_tier(transcript=candidate, metadata=ProjectMetadata())
        assert tier is Tier.DEFAULT
