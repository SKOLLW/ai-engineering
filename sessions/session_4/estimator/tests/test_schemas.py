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
    }


def test_response_round_trips():
    response = EstimationResponse(text="## Estimate", prompt_version="v1")
    restored = EstimationResponse.model_validate(response.model_dump(mode="json"))
    assert restored == response


def test_response_without_metrics_still_validates():
    response = EstimationResponse(text="## Estimate", prompt_version="v1")
    assert response.metrics is None
