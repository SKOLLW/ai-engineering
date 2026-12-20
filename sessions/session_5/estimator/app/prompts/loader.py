"""Jinja2 loader for versioned prompt templates.

The on-disk layout is ``app/prompts/<use_case>/<version>/<role>.j2``. Versioning
is required from day one: switching prompts becomes a string change at the
call site (``version="v2"``), not a code refactor.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimation import EstimationRequest
from app.sessions import ProjectMetadata

_BASE_DIR = Path(__file__).resolve().parent

_env = Environment(
    loader=FileSystemLoader(_BASE_DIR),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,
    keep_trailing_newline=True,
)


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = "v1",
    project_metadata: ProjectMetadata | None = None,
) -> tuple[str, str]:
    """Render the system and user prompts for the estimation use case.

    Returns:
        A tuple ``(system_prompt, user_prompt)`` ready to be sent to the LLM
        as separate ``role: "system"`` and ``role: "user"`` messages.
        ``project_metadata`` is the session memory; v1 templates ignore it.
    """
    context = {
        "description": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        "project_metadata": project_metadata or ProjectMetadata(),
    }
    system = _env.get_template(f"estimation/{version}/system.j2").render(**context)
    user = _env.get_template(f"estimation/{version}/user.j2").render(**context)
    return system, user


_MAX_USER_MESSAGE_CHARS = 12_000


def render_metadata_extraction_prompt(
    current: ProjectMetadata,
    user_message: str,
    assistant_summary: str,
) -> tuple[str, str]:
    """Render the prompts that ask an LLM to update the project memory.

    The user message is cut to its LAST 12000 characters to bound the cost
    (attachments can be very long).
    """
    context = {
        "current_memory_json": current.model_dump_json(indent=2),
        "user_message": user_message[-_MAX_USER_MESSAGE_CHARS:],
        "assistant_summary": assistant_summary,
    }
    system = _env.get_template("metadata_extraction/v1/system.j2").render(**context)
    user = _env.get_template("metadata_extraction/v1/user.j2").render(**context)
    return system, user
