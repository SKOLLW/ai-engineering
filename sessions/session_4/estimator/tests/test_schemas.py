"""Contract tests for the Session 4 request/response schemas (network-free)."""

import pytest
from pydantic import ValidationError

from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)

DESCRIPTION = "A mobile app to book padel courts with online payments."


def make_request(**overrides) -> EstimationRequest:
    data = {
        "description": DESCRIPTION,
        "project_type": "mobile_app",
        "detail_level": "medium",
        "output_format": "phases_table",
    }
    data.update(overrides)
    return EstimationRequest(**data)


def test_valid_request_passes():
    request = make_request()
    assert request.project_type is ProjectType.MOBILE_APP
    assert request.detail_level is DetailLevel.MEDIUM
    assert request.output_format is OutputFormat.PHASES_TABLE


def test_description_too_short_fails():
    with pytest.raises(ValidationError):
        make_request(description="x" * 19)


def test_description_at_limits_passes():
    make_request(description="x" * 20)
    make_request(description="x" * 2000)


def test_description_too_long_fails():
    with pytest.raises(ValidationError):
        make_request(description="x" * 2001)


@pytest.mark.parametrize(
    "field,value",
    [
        ("project_type", "mobile app"),
        ("detail_level", "huge"),
        ("output_format", "pdf"),
    ],
)
def test_unknown_enum_value_fails(field, value):
    with pytest.raises(ValidationError):
        make_request(**{field: value})


def test_missing_field_fails():
    with pytest.raises(ValidationError):
        EstimationRequest(description=DESCRIPTION)


def test_json_dump_uses_enum_values():
    dumped = make_request().model_dump(mode="json")
    assert dumped == {
        "description": DESCRIPTION,
        "project_type": "mobile_app",
        "detail_level": "medium",
        "output_format": "phases_table",
        "reference_projects": None,
    }


def test_response_round_trips():
    response = EstimationResponse(text="## Estimate", prompt_version="v1")
    restored = EstimationResponse.model_validate(response.model_dump(mode="json"))
    assert restored == response


def test_response_without_metrics_still_validates():
    response = EstimationResponse(text="## Estimate", prompt_version="v1")
    assert response.metrics is None


# --- reference_projects (bonus B2) ---

_BASE_REQUEST = {
    "description": "A mobile app to book padel courts with online payments.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table",
}
_REF = {"name": "Court booking site", "project_type": "web_saas", "actual_hours": 100}


def test_reference_projects_valid_list_is_accepted() -> None:
    request = EstimationRequest(**_BASE_REQUEST, reference_projects=[_REF])
    assert request.reference_projects[0].actual_hours == 100


def test_reference_projects_more_than_five_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EstimationRequest(**_BASE_REQUEST, reference_projects=[_REF] * 6)


def test_reference_project_zero_hours_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EstimationRequest(**_BASE_REQUEST, reference_projects=[{**_REF, "actual_hours": 0}])


def test_reference_projects_empty_list_becomes_none() -> None:
    assert EstimationRequest(**_BASE_REQUEST, reference_projects=[]).reference_projects is None
