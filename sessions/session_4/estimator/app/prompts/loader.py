"""Versioned prompt templates (Jinja2).

Layout: ``app/prompts/<feature>/<version>/{system,user,examples}.j2``.
A prompt change is a new version folder (v2, v3...), not an edit of v1.
This keeps old answers traceable: the response reports the version used.
The loader builds the template path from the version string, so a new
version needs no code change.
"""

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimation import EstimationRequest

_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,
)


def render_estimation_prompt(request: EstimationRequest, version: str = "v1") -> tuple[str, str]:
    """Render the (system, user) prompt pair for an estimation request."""
    context = {
        "description": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
    }
    system = _env.get_template(f"estimation/{version}/system.j2").render(**context)
    user = _env.get_template(f"estimation/{version}/user.j2").render(**context)
    return system, user
