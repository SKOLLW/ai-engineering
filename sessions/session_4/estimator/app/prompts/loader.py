"""Versioned prompt templates (Jinja2).

Layout: ``app/prompts/<feature>/<version>/{system,user,examples}.j2``.
A prompt change is a new version folder (v2, v3...), not an edit of v1.
This keeps old answers traceable: the response reports the version used.
The loader builds the template path from the version string, so a new
version needs no code change.

Each render logs one ``prompt_rendered`` event: version, short hashes and
sizes. The event never holds prompt text. ``system_hash`` for the same
version and options must be stable. If it changes, someone edited the
template in place.
"""

import hashlib
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimation import EstimationRequest

_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,
)


log = structlog.get_logger()


def _short_hash(text: str) -> str:
    """First 12 hex chars of the SHA-256 of the UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def render_estimation_prompt(request: EstimationRequest, version: str = "v1") -> tuple[str, str]:
    """Render the (system, user) prompt pair for an estimation request."""
    context = {
        "description": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        "reference_projects": (
            [p.model_dump(mode="json") for p in request.reference_projects]
            if request.reference_projects
            else None
        ),
    }
    system = _env.get_template(f"estimation/{version}/system.j2").render(**context)
    user = _env.get_template(f"estimation/{version}/user.j2").render(**context)
    log.info(
        "prompt_rendered",
        prompt_version=version,
        system_hash=_short_hash(system),
        user_hash=_short_hash(user),
        system_chars=len(system),
        user_chars=len(user),
        reference_projects_count=len(request.reference_projects or []),
    )
    return system, user
