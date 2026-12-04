"""The loader logs one safe event per render. No network, no app."""

import hashlib

from structlog.testing import capture_logs

from app.prompts.loader import _short_hash, render_estimation_prompt
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
    ReferenceProject,
)

DESCRIPTION = "A booking portal for dentists with online payments and reminders."
PROJECT_NAME = "Zebra Clinic Portal"


def make_request(**overrides) -> EstimationRequest:
    fields = {
        "description": DESCRIPTION,
        "project_type": ProjectType.WEB_SAAS,
        "detail_level": DetailLevel.MEDIUM,
        "output_format": OutputFormat.PHASES_TABLE,
    }
    fields.update(overrides)
    return EstimationRequest(**fields)


def render_event(request: EstimationRequest, version: str = "v1") -> dict:
    with capture_logs() as logs:
        render_estimation_prompt(request, version=version)
    events = [e for e in logs if e["event"] == "prompt_rendered"]
    assert len(events) == 1
    return events[0]


def test_one_render_emits_one_event_with_all_fields():
    with capture_logs() as logs:
        render_estimation_prompt(make_request(), version="v2")
    assert len(logs) == 1
    event = logs[0]
    assert event["event"] == "prompt_rendered"
    assert event["log_level"] == "info"
    assert event["prompt_version"] == "v2"
    assert len(event["system_hash"]) == 12
    assert len(event["user_hash"]) == 12
    assert event["system_chars"] > 0
    assert event["user_chars"] > 0
    assert event["reference_projects_count"] == 0


def test_reference_projects_count_is_logged():
    refs = [
        ReferenceProject(name=PROJECT_NAME, project_type=ProjectType.WEB_SAAS, actual_hours=100)
    ]
    event = render_event(make_request(reference_projects=refs))
    assert event["reference_projects_count"] == 1


def test_same_request_twice_gives_same_hashes():
    a = render_event(make_request())
    b = render_event(make_request())
    assert a["system_hash"] == b["system_hash"]
    assert a["user_hash"] == b["user_hash"]


def test_different_description_changes_only_user_hash():
    a = render_event(make_request())
    b = render_event(make_request(description="A mobile app to book padel courts online."))
    assert a["system_hash"] == b["system_hash"]
    assert a["user_hash"] != b["user_hash"]


def test_v1_and_v2_differ_in_system_hash_only():
    a = render_event(make_request(), version="v1")
    b = render_event(make_request(), version="v2")
    assert a["system_hash"] != b["system_hash"]
    assert a["user_hash"] == b["user_hash"]


def test_different_output_format_changes_system_hash():
    a = render_event(make_request(output_format=OutputFormat.PHASES_TABLE))
    b = render_event(make_request(output_format=OutputFormat.NARRATIVE))
    assert a["system_hash"] != b["system_hash"]


def test_event_never_holds_description_or_project_name():
    refs = [
        ReferenceProject(name=PROJECT_NAME, project_type=ProjectType.WEB_SAAS, actual_hours=100)
    ]
    event = render_event(make_request(reference_projects=refs))
    text = " ".join(str(v) for v in event.values())
    assert DESCRIPTION not in text
    assert "dentists" not in text
    assert PROJECT_NAME not in text


def test_short_hash_matches_sha256_prefix():
    text = "héllo prompt"
    assert _short_hash(text) == hashlib.sha256(text.encode()).hexdigest()[:12]
