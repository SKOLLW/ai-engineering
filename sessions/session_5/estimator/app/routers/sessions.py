"""Conversational session endpoints.

- ``POST /sessions``: create a conversation. The client keeps the returned id
  and sends it on every later request.
- ``POST /sessions/{session_id}/estimate``: one estimation turn. It is
  ``multipart/form-data``: typed form fields (transcript, project_type,
  detail_level, output_format) and optional PDF/DOCX files in the same request.

Error mapping for the estimate turn: unknown session 404, too many or too
large files 413, wrong file type 415, unreadable file or invalid text 422,
input guardrail 400 (``{reason, message}``), any other failure 502.
"""

from __future__ import annotations

import re

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.attachments import (
    AttachmentReadError,
    AttachmentTooLargeError,
    ExtractedAttachment,
    UnsupportedAttachmentError,
    extract_attachment,
)
from app.config import get_settings
from app.dependencies import get_session_estimation_service, get_session_store
from app.guardrails.input import InputGuardrailViolation
from app.schemas.estimation import DetailLevel, OutputFormat, ProjectType
from app.schemas.session import SessionCreated, SessionEstimationResponse
from app.services.session_estimation import SessionEstimationService, TurnValidationError
from app.sessions import SessionNotFoundError, SessionStore

log = structlog.get_logger()

router = APIRouter(prefix="/sessions", tags=["sessions"])

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_DASH_RUN = re.compile(r"-{3,}")
_MAX_FILENAME_CHARS = 120


def _safe_filename(name: str | None) -> str:
    """Make a client file name safe to write into the ``--- attachment: name ---`` marker.

    A crafted name (newline, ``---`` runs) could fake a section boundary.
    Keep the basename only, drop control chars, collapse ``---`` runs.
    """
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = _CONTROL_CHARS.sub("", base)
    base = _DASH_RUN.sub("-", base).strip()
    base = base[-_MAX_FILENAME_CHARS:].strip()  # keep the tail: it holds the extension
    return base or "attachment"


@router.post("", status_code=201, response_model=SessionCreated)
def create_session(
    store: SessionStore = Depends(get_session_store),
) -> SessionCreated:
    """Create an empty session and return its id."""
    session = store.create()
    log.info("session_created", session_id=session.session_id)
    return SessionCreated(session_id=session.session_id)


@router.post("/{session_id}/estimate", response_model=SessionEstimationResponse)
def estimate_turn(
    session_id: str,
    transcript: str = Form(...),
    project_type: ProjectType = Form(ProjectType.WEB_SAAS),
    detail_level: DetailLevel = Form(DetailLevel.MEDIUM),
    output_format: OutputFormat = Form(OutputFormat.PHASES_TABLE),
    # No `| None`: the `anyOf` it produces breaks Swagger UI's file picker.
    attachments: list[UploadFile] = File(default=[]),
    store: SessionStore = Depends(get_session_store),
    service: SessionEstimationService = Depends(get_session_estimation_service),
) -> SessionEstimationResponse:
    """Run one estimation turn inside a session."""
    try:
        session = store.get(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc

    # Browsers send one empty-name part when no file is picked.
    files = [f for f in attachments if f.filename]
    settings = get_settings()
    if len(files) > settings.ATTACHMENT_MAX_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Too many files (limit {settings.ATTACHMENT_MAX_FILES})",
        )

    extracted: list[ExtractedAttachment] = []
    try:
        for upload in files:
            # Read one byte over the limit: enough to detect "too large"
            # without loading a huge upload whole.
            content = upload.file.read(settings.ATTACHMENT_MAX_BYTES + 1)
            extracted.append(
                extract_attachment(
                    _safe_filename(upload.filename),
                    content,
                    max_bytes=settings.ATTACHMENT_MAX_BYTES,
                    max_chars=settings.ATTACHMENT_MAX_CHARS,
                )
            )
    except UnsupportedAttachmentError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except AttachmentTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except AttachmentReadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        return service.estimate_turn(
            session,
            transcript=transcript,
            attachments=extracted,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
    except TurnValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except InputGuardrailViolation as exc:
        log.info("session_turn_blocked_by_input_guardrail", reason=exc.reason, message=exc.message)
        raise HTTPException(
            status_code=400, detail={"reason": exc.reason, "message": exc.message}
        ) from exc
    except Exception as exc:
        log.error(
            "session_turn_error",
            session_id=session_id,
            error=str(exc)[:400],
            error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=502, detail="Upstream LLM call failed") from exc
