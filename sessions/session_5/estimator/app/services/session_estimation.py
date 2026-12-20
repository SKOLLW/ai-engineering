"""One conversational estimation turn (Session 5).

Flow: build the augmented transcript (text + attachment text), validate it,
run the input guardrails, render the prompt (with the project memory inside
the system prompt), send ``system + history + new user message`` to the LLM,
filter the answer, and only then store the turn.

Memory is READ before the call (rendered into the system prompt) and WRITTEN
after it: a cheap extractor LLM gets the current memory plus the new turn and
returns the updated memory. If the extractor fails, the turn still succeeds
(the estimate is valid); the memory stays as it was and a warning says so.

No exact or semantic cache here, on purpose. Both caches key on the request
text only. In a conversation the same sentence ("add a mobile app") means
something different in every session, so a hit from another session would
return another client's estimate. Caching a conversation needs the history in
the key; that is out of scope for this exercise.
"""

from __future__ import annotations

from typing import Any

import structlog

from app.attachments import ExtractedAttachment, build_augmented_transcript
from app.guardrails.input import check_input
from app.guardrails.output import enforce_scope_response
from app.prompts import render_estimation_prompt
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResult,
    OutputFormat,
    ProjectType,
)
from app.schemas.session import (
    AttachmentInfo,
    SessionEstimationResponse,
    SessionEstimationResult,
)
from app.services.metadata_extractor import MetadataExtractor
from app.sessions import ProjectMetadata, Session, apply_extracted_metadata

log = structlog.get_logger()

FIRST_TURN_MIN_CHARS = 20
FOLLOW_UP_MIN_CHARS = 1
MAX_AUGMENTED_CHARS = 80_000
_SUMMARY_CHARS = 300


class TurnValidationError(ValueError):
    """The turn text is not acceptable. The message is safe to show to a user."""


def summarize_for_history(result: EstimationResult) -> str:
    """Short text that stands for the assistant answer in the history.

    The full JSON would fill the window fast. The model only needs the key
    numbers to understand a follow-up such as "make it cheaper".
    """
    phases = "; ".join(
        f"{p.name} ({p.duration_weeks} w, {p.cost_eur:,} EUR)" for p in result.phases
    )
    return (
        f"Estimate: {result.total_cost_eur:,} EUR, {result.total_duration_weeks} weeks, "
        f"confidence {result.confidence_pct}%. Phases: {phases}. "
        f"Summary: {result.summary[:_SUMMARY_CHARS]}"
    )


class SessionEstimationService:
    def __init__(
        self,
        llm_wrapper: Any,
        openai_client: Any | None = None,
        prompt_version: str = "v2",
        metadata_extractor: MetadataExtractor | None = None,
    ) -> None:
        self.llm_wrapper = llm_wrapper
        self.openai_client = openai_client
        self.prompt_version = prompt_version
        self.metadata_extractor = metadata_extractor

    def estimate_turn(
        self,
        session: Session,
        *,
        transcript: str,
        attachments: list[ExtractedAttachment],
        project_type: ProjectType,
        detail_level: DetailLevel,
        output_format: OutputFormat,
    ) -> SessionEstimationResponse:
        text = transcript.strip()
        augmented = build_augmented_transcript(text, attachments)

        is_first_turn = session.history.turn_count == 0
        min_chars = FIRST_TURN_MIN_CHARS if is_first_turn else FOLLOW_UP_MIN_CHARS
        if len(text) < min_chars:
            if is_first_turn:
                raise TurnValidationError(
                    f"The first message must describe the project (at least {min_chars} characters)."
                )
            raise TurnValidationError("The message is empty.")
        if len(augmented) > MAX_AUGMENTED_CHARS:
            raise TurnValidationError(
                f"The message plus attachments is too long ({len(augmented)} characters; "
                f"the limit is {MAX_AUGMENTED_CHARS})."
            )

        check_input(augmented, openai_client=self.openai_client)

        # model_construct skips validation on purpose: the checks above already
        # ran, and the Session 4 min_length=20 would reject short follow-ups
        # such as "make it cheaper".
        request = EstimationRequest.model_construct(
            description=augmented,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
        system_prompt, user_message = render_estimation_prompt(
            request, version=self.prompt_version, project_metadata=session.metadata
        )

        messages = session.history.to_messages_list(system_prompt) + [
            {"role": "user", "content": user_message}
        ]
        result, meta = self.llm_wrapper.complete_structured_messages(
            messages=messages, response_model=SessionEstimationResult
        )
        # enforce_scope_response may return the base class (low-confidence
        # rewrite); the response field needs the session subclass.
        result = SessionEstimationResult.model_validate(enforce_scope_response(result).model_dump())

        # Only after success: a failed turn must not enter the history.
        summary = summarize_for_history(result)
        session.history.add_turn(user_message, summary)

        warnings = [a.warning for a in attachments if a.warning]
        warnings.extend(self._update_memory(session, augmented, summary))

        log.info(
            "session_turn_completed",
            session_id=session.session_id,
            turn_count=session.history.turn_count,
            message_count=len(messages),
            attachments=len(attachments),
            model=meta.get("model"),
            provider=meta.get("provider"),
            latency_ms=meta.get("latency_ms"),
        )
        return SessionEstimationResponse(
            session_id=session.session_id,
            result=result,
            prompt_version=self.prompt_version,
            turn_count=session.history.turn_count,
            max_turns=session.history.max_turns,
            attachments=[
                AttachmentInfo(
                    filename=a.filename, kind=a.kind, chars=a.chars, truncated=a.truncated
                )
                for a in attachments
            ],
            warnings=warnings,
            project_metadata=session.metadata,
        )

    def _update_memory(self, session: Session, user_text: str, summary: str) -> list[str]:
        """Run the extractor and store the new memory. Never raises."""
        if self.metadata_extractor is None:
            return []
        old = session.metadata
        try:
            extracted = self.metadata_extractor.extract(old, user_text, summary)
        except Exception as exc:  # noqa: BLE001 - the estimate is valid, memory is optional
            log.warning(
                "metadata_extraction_failed",
                session_id=session.session_id,
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            return ["Project memory was not updated this turn (extractor failed)."]

        new, warning = apply_extracted_metadata(old, extracted)
        session.metadata = new
        log.info(
            "project_metadata_updated",
            session_id=session.session_id,
            changed_fields=_changed_fields(old, new),
        )
        return [warning] if warning else []


def _changed_fields(old: ProjectMetadata, new: ProjectMetadata) -> list[str]:
    return [
        name for name in ProjectMetadata.model_fields if getattr(old, name) != getattr(new, name)
    ]
