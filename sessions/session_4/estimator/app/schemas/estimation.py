from enum import Enum

from pydantic import BaseModel, Field

# --- Session 4 contract: typed form request/response ---


class ProjectType(str, Enum):
    """Kind of project to estimate."""

    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(str, Enum):
    """How much detail the estimate should have."""

    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(str, Enum):
    """Shape of the estimate text."""

    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


class EstimationRequest(BaseModel):
    """Typed form request: what the client sends to the AI service."""

    description: str = Field(
        min_length=20, max_length=2000, description="Project description (20-2000 chars)"
    )
    project_type: ProjectType
    detail_level: DetailLevel
    output_format: OutputFormat


class EstimationMetrics(BaseModel):
    """Per-call observability numbers.

    An addition beyond the exercise's minimal contract (text + prompt_version).
    """

    model: str
    provider: str | None = None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    finish_reason: str | None = None
    cache_hit: bool


class EstimationResponse(BaseModel):
    """What the AI service sends back to the client."""

    text: str
    prompt_version: str
    # Addition beyond the minimal contract. Optional, so old clients keep working.
    metrics: EstimationMetrics | None = None
