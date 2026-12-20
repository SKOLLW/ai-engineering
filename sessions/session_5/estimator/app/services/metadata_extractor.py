"""LLM extractor that keeps the project memory up to date (Session 5).

Why an LLM and not a regex: people state facts in many wordings and
languages ("we are 4 devs", "somos cuatro", "forget React, we use Vue").
A regex would miss most of them. The cost is one cheap extra call per turn,
with a small non-reasoning model.

The extractor gets the CURRENT memory plus the new turn and returns the FULL
updated memory. Code then checks the result (see ``apply_extracted_metadata``).
"""

from __future__ import annotations

from typing import Any

import structlog

from app.prompts.loader import render_metadata_extraction_prompt
from app.sessions import ProjectMetadata

log = structlog.get_logger()


class MetadataExtractor:
    def __init__(self, llm_wrapper: Any, model: str) -> None:
        self.llm_wrapper = llm_wrapper
        self.model = model

    def extract(
        self,
        current: ProjectMetadata,
        user_message: str,
        assistant_summary: str,
    ) -> ProjectMetadata:
        system_prompt, user_prompt = render_metadata_extraction_prompt(
            current, user_message, assistant_summary
        )
        extracted, meta = self.llm_wrapper.complete_structured(
            system_prompt=system_prompt,
            user_message=user_prompt,
            response_model=ProjectMetadata,
            model_override=self.model,
            max_tokens=800,
            max_retries=2,
        )
        log.info(
            "metadata_extracted",
            model=self.model,
            latency_ms=meta.get("latency_ms"),
            technologies=len(extracted.mentioned_technologies),
            rejected=len(extracted.rejected_options),
            has_name=extracted.project_name is not None,
            has_team_size=extracted.assumed_team_size is not None,
            has_scope=extracted.agreed_scope is not None,
        )
        return extracted
