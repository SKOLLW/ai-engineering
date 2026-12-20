"""Prompt v2 (project memory) and the metadata extraction prompt."""

from __future__ import annotations

import re

from app.prompts import render_estimation_prompt
from app.prompts.loader import render_metadata_extraction_prompt
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
)
from app.sessions import ProjectMetadata


def _request() -> EstimationRequest:
    return EstimationRequest.model_construct(
        description="A booking platform for dental clinics.",
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )


def _memory_block(system: str) -> str:
    match = re.search(r"\n<project_metadata>\n(.*?)</project_metadata>", system, re.DOTALL)
    assert match, "no <project_metadata> block"
    return match.group(1)


def test_v2_empty_memory_renders_empty_block():
    system, _ = render_estimation_prompt(_request(), version="v2")
    assert "\n<project_metadata>\n" in system
    assert _memory_block(system).strip() == ""
    assert "<conversation>" in system


def test_v2_full_memory_renders_every_line():
    memory = ProjectMetadata(
        project_name="BookFlow",
        assumed_team_size=4,
        mentioned_technologies=["Rails", "Vue"],
        agreed_scope="Booking and reminders",
        rejected_options=["React"],
    )
    system, _ = render_estimation_prompt(_request(), version="v2", project_metadata=memory)
    block = _memory_block(system)
    assert "Project name: BookFlow" in block
    assert "Assumed team size: 4" in block
    assert "Technologies mentioned: Rails, Vue" in block
    assert "Agreed scope: Booking and reminders" in block
    assert "Rejected options: React" in block
    assert "\n\n" not in block.strip()


def test_v1_output_ignores_project_metadata():
    memory = ProjectMetadata(project_name="BookFlow", rejected_options=["React"])
    plain = render_estimation_prompt(_request(), version="v1")
    with_memory = render_estimation_prompt(_request(), version="v1", project_metadata=memory)
    assert plain == with_memory
    assert "project_metadata" not in plain[0]


def test_extraction_prompt_contains_memory_message_and_summary():
    memory = ProjectMetadata(project_name="BookFlow", mentioned_technologies=["Rails"])
    system, user = render_metadata_extraction_prompt(memory, "Forget Rails", "Estimate: 58,000 EUR")
    assert "You do not estimate" in system
    assert "rejected_options" in system
    assert '"project_name": "BookFlow"' in user
    assert "<current_memory>" in user
    assert "<user_message>\nForget Rails\n</user_message>" in user
    assert "<assistant_reply>\nEstimate: 58,000 EUR\n</assistant_reply>" in user


def test_extraction_prompt_caps_user_message_to_last_12000_chars():
    message = "a" * 8000 + "b" * 12000
    _, user = render_metadata_extraction_prompt(ProjectMetadata(), message, "s")
    body = user.split("<user_message>\n")[1].split("\n</user_message>")[0]
    assert body == "b" * 12000


def test_v2_output_schema_lists_phases_before_the_totals():
    system, _ = render_estimation_prompt(_request(), version="v2")

    phases = system.index("- phases (list")
    assert phases < system.index("- total_duration_weeks")
    assert phases < system.index("- total_cost_eur")


def test_v1_output_schema_order_is_unchanged():
    system, _ = render_estimation_prompt(_request(), version="v1")

    assert system.index("- total_duration_weeks") < system.index("- phases (list")
