"""Pure template tests for the v2 estimation prompt. No network, no app."""

import pytest

from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import DetailLevel, EstimationRequest, OutputFormat, ProjectType

V1_PHRASE = "local gym network"
V2_PHRASE = "boutique hotel group"


def make_request(**overrides) -> EstimationRequest:
    fields = {
        "description": "A booking portal for dentists with online payments and reminders.",
        "project_type": ProjectType.WEB_SAAS,
        "detail_level": DetailLevel.MEDIUM,
        "output_format": OutputFormat.PHASES_TABLE,
    }
    fields.update(overrides)
    return EstimationRequest(**fields)


def test_v2_renders_for_a_sample_request():
    system, user = render_estimation_prompt(make_request(), version="v2")
    assert system.strip()
    assert "<project_description>" in user


def test_v2_system_uses_v2_examples_only():
    """Pins the include trap: v2 must include v2 examples, not v1 examples."""
    system, _ = render_estimation_prompt(make_request(), version="v2")
    assert V2_PHRASE in system
    assert V1_PHRASE not in system


def test_v1_system_still_uses_v1_examples():
    system, _ = render_estimation_prompt(make_request(), version="v1")
    assert V1_PHRASE in system
    assert V2_PHRASE not in system


@pytest.mark.parametrize("output_format", list(OutputFormat))
def test_v1_and_v2_user_prompts_are_identical(output_format):
    request = make_request(output_format=output_format)
    _, user_v1 = render_estimation_prompt(request, version="v1")
    _, user_v2 = render_estimation_prompt(request, version="v2")
    assert user_v1 == user_v2
