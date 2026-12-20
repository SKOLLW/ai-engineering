"""Extract text from attached PDF and Word files (Session 5, path B).

Path B means the service reads the file itself and appends the text to the
transcript. Why we chose it:

- It does not depend on the LLM provider (no provider-specific file input).
- We can see, log, test and cut the text before it reaches the model.
- It prepares the text for RAG chunking in Module 3.

Cost: images and diagrams inside the file are lost. A scanned PDF gives no text.
"""

import io
import re
from typing import Literal

from pydantic import BaseModel


class AttachmentError(Exception):
    """Base class. Messages name the file and are safe to show to a user."""


class UnsupportedAttachmentError(AttachmentError):
    """Wrong file type (router maps to 415)."""


class AttachmentTooLargeError(AttachmentError):
    """File is over the byte limit (router maps to 413)."""


class AttachmentReadError(AttachmentError):
    """File is corrupt or unreadable (router maps to 422)."""


class ExtractedAttachment(BaseModel):
    filename: str
    kind: Literal["pdf", "docx"]
    text: str
    chars: int  # length of the kept text
    truncated: bool
    warning: str | None = None


_PDF_MAGIC = b"%PDF"
_ZIP_MAGIC = b"PK"
_FENCE_LINE = re.compile(r"^(\s*)---", re.MULTILINE)
_MANY_NEWLINES = re.compile(r"\n{3,}")


def _extract_pdf(filename: str, content: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted and not reader.decrypt(""):
            raise AttachmentReadError(
                f"{filename}: the PDF is password protected and cannot be read"
            )
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except AttachmentReadError:
        raise
    except Exception as exc:
        raise AttachmentReadError(f"{filename}: the PDF could not be read") from exc


def _extract_docx(filename: str, content: bytes) -> str:
    from docx import Document

    try:
        doc = Document(io.BytesIO(content))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(lines)
    except Exception as exc:
        raise AttachmentReadError(f"{filename}: the Word file could not be read") from exc


def extract_attachment(
    filename: str, content: bytes, *, max_bytes: int, max_chars: int
) -> ExtractedAttachment:
    """Extract text from one PDF or DOCX file. Raise AttachmentError on failure."""
    name = filename.lower()
    if name.endswith(".pdf"):
        kind, magic = "pdf", _PDF_MAGIC
    elif name.endswith(".docx"):
        kind, magic = "docx", _ZIP_MAGIC
    else:
        raise UnsupportedAttachmentError(f"{filename}: only .pdf and .docx files are supported")

    if len(content) > max_bytes:
        raise AttachmentTooLargeError(
            f"{filename}: file is larger than the limit of {max_bytes} bytes"
        )
    if not content:
        raise AttachmentReadError(f"{filename}: the file is empty")
    if not content.startswith(magic):
        raise AttachmentReadError(f"{filename}: the content does not match a {kind} file")

    raw = _extract_pdf(filename, content) if kind == "pdf" else _extract_docx(filename, content)

    text = _MANY_NEWLINES.sub("\n\n", raw.strip())
    # A hostile file could contain a line like "--- end attachment ---" and fake
    # a new section. Lines starting with "---" cannot imitate our markers.
    text = _FENCE_LINE.sub(r"\1- - -", text)

    if not text:
        return ExtractedAttachment(
            filename=filename,
            kind=kind,
            text="",
            chars=0,
            truncated=False,
            warning=f"{filename}: no text found (maybe a scanned PDF or an image-only file)",
        )

    truncated = len(text) > max_chars
    warning = None
    if truncated:
        warning = f"{filename}: text cut to {max_chars} characters (original {len(text)})"
        text = text[:max_chars]
    return ExtractedAttachment(
        filename=filename,
        kind=kind,
        text=text,
        chars=len(text),
        truncated=truncated,
        warning=warning,
    )


def build_augmented_transcript(transcript: str, attachments: list[ExtractedAttachment]) -> str:
    """Append each attachment that has text to the transcript, with markers."""
    parts = [transcript]
    for att in attachments:
        if att.text:
            parts.append(
                f"\n\n--- attachment: {att.filename} ---\n{att.text}\n--- end attachment ---"
            )
    return "".join(parts)
