"""Pure template tests for the v1 estimation prompt. No network, no app."""

import re
from itertools import product

import pytest
from jinja2.exceptions import TemplateNotFound, UndefinedError

from app.prompts import loader
from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import DetailLevel, EstimationRequest, OutputFormat, ProjectType

MARKER = "ZX9-UNIQUE-MARKER"
DESCRIPTION = f"A booking portal for dentists, ref {MARKER}, with online payments and reminders."


def make_request(**overrides) -> EstimationRequest:
    """Build a valid request; override any field by keyword."""
    fields = {
        "description": DESCRIPTION,
        "project_type": ProjectType.WEB_SAAS,
        "detail_level": DetailLevel.MEDIUM,
        "output_format": OutputFormat.PHASES_TABLE,
    }
    fields.update(overrides)
    return EstimationRequest(**fields)


def test_description_is_inside_project_description_block():
    """Protects the injection boundary: user text sits inside the tag, never in system."""
    system, user = render_estimation_prompt(make_request())
    block = re.search(r"<project_description>(.*?)</project_description>", user, re.DOTALL)
    assert block is not None
    assert DESCRIPTION in block.group(1)
    assert MARKER not in system


def test_phases_table_format_adds_table_columns():
    """Protects the format switch: only phases_table mentions the table columns."""
    system, _ = render_estimation_prompt(make_request(output_format=OutputFormat.PHASES_TABLE))
    assert "phases_table" in system
    assert "confidence_pct" in system


def test_narrative_format_has_no_table_words():
    """Protects the format switch: narrative must not leak table instructions."""
    system, _ = render_estimation_prompt(make_request(output_format=OutputFormat.NARRATIVE))
    assert "phases_table" not in system
    assert "confidence_pct" not in system


def test_detailed_level_asks_for_assumptions_per_phase():
    """Protects the detail switch: detailed asks for assumptions for each phase."""
    system, _ = render_estimation_prompt(make_request(detail_level=DetailLevel.DETAILED))
    assert "list the assumptions for each phase" in system


def test_summary_level_does_not_ask_for_assumptions_per_phase():
    """Protects the detail switch: summary stays short."""
    system, _ = render_estimation_prompt(make_request(detail_level=DetailLevel.SUMMARY))
    assert "list the assumptions for each phase" not in system


@pytest.mark.parametrize(
    ("project_type", "detail_level", "output_format"),
    list(product(ProjectType, DetailLevel, OutputFormat)),
)
def test_every_combination_renders(project_type, detail_level, output_format):
    """Protects all 36 combinations: each renders two non-empty prompts."""
    request = make_request(
        project_type=project_type, detail_level=detail_level, output_format=output_format
    )
    system, user = render_estimation_prompt(request)
    assert system.strip()
    assert user.strip()
    assert project_type.value in system


def test_strict_undefined_rejects_a_misspelled_variable():
    """Protects against silent typos: an unknown variable must raise, not render empty."""
    context = {"description": DESCRIPTION, "project_type": "web_saas"}
    with pytest.raises(UndefinedError):
        loader._env.from_string("{{ descripton }}").render(**context)


def test_unknown_prompt_version_raises():
    """Protects versioning: a missing version fails loudly."""
    with pytest.raises(TemplateNotFound):
        render_estimation_prompt(make_request(), version="v9")
