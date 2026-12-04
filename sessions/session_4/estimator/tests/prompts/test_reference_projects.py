"""Reference projects in the prompt (network-free)."""

import pytest

from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import EstimationRequest

BASE = {
    "description": "A mobile app to book padel courts with online payments.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table",
}
EXPECTED_USER_WITHOUT_REFS = (
    "<project_description>\n"
    "A mobile app to book padel courts with online payments.\n"
    "</project_description>\n"
    "\n"
    "Write the estimate for this project. Follow the rules and the output format "
    "from the system message."
)
REFS = [
    {
        "name": "Court booking site",
        "project_type": "web_saas",
        "actual_hours": 640.0,
        "actual_cost_eur": 48000.0,
        "duration_weeks": 12.0,
    },
    {"name": "Club members app", "project_type": "mobile_app", "actual_hours": 910.5},
]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_no_references_keeps_user_prompt_unchanged(version: str) -> None:
    _, user = render_estimation_prompt(EstimationRequest(**BASE), version=version)
    assert user == EXPECTED_USER_WITHOUT_REFS
    assert "<reference_projects>" not in user


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_references_are_rendered(version: str) -> None:
    request = EstimationRequest(**BASE, reference_projects=REFS)
    _, user = render_estimation_prompt(request, version=version)
    assert "<reference_projects>" in user
    assert "Court booking site" in user and "Club members app" in user
    assert "640.0" in user and "910.5" in user
    assert "48000.0 EUR" in user and "12.0 weeks" in user


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_missing_optional_values_leave_no_none_text(version: str) -> None:
    request = EstimationRequest(**BASE, reference_projects=REFS[1:])
    _, user = render_estimation_prompt(request, version=version)
    assert "None" not in user
    assert "EUR" not in user and "weeks" not in user


def test_v1_and_v2_user_prompts_match_with_references() -> None:
    request = EstimationRequest(**BASE, reference_projects=REFS)
    assert render_estimation_prompt(request, "v1")[1] == render_estimation_prompt(request, "v2")[1]
