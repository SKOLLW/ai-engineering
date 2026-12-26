"""Build the stress-test PDF attachments.

The size in the file name is the amount of extracted text (1 KB = 1,000
characters), not the file size on disk. The output is deterministic.

Run: ``uv run python -m evals.stress.fixtures.build_pdfs``
"""

from __future__ import annotations

import random
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

from app.attachments.extractor import extract_text

SIZES_KB = (5, 20, 50, 100)
ATTACHMENT_FACT = "Quillmark"

_DEFAULT_DIR = Path(__file__).resolve().parent
_MARKER = f"In closing, the system must integrate with the {ATTACHMENT_FACT} ledger."
_SUBJECTS = (
    "The booking screen",
    "The settings page",
    "The notification service",
    "The invoice list",
    "The customer profile",
    "The upload form",
    "The calendar view",
    "The support queue",
)
_ACTIONS = (
    "should load quickly",
    "must keep a clear record of who edited it",
    "needs a plain error message",
    "should work on a narrow phone screen",
    "must be usable with a keyboard alone",
    "should save work automatically",
    "needs an undo step",
    "must show when it was last updated",
)
_CONDITIONS = (
    "during the busiest hours of the week",
    "when the connection is slow",
    "for first-time visitors",
    "after a long period without use",
    "when two colleagues edit the same item",
    "while a large file is still uploading",
    "for people who use a screen reader",
    "when an administrator changes a setting",
)
_SENTENCES_PER_PARAGRAPH = 4


def _paragraphs(target_chars: int) -> list[str]:
    """Filler paragraphs of about ``target_chars`` in total, then the marker."""
    rng = random.Random(target_chars)
    paragraphs: list[list[str]] = []
    length = len(_MARKER)
    while length < target_chars:
        sentence = f"{rng.choice(_SUBJECTS)} {rng.choice(_ACTIONS)} {rng.choice(_CONDITIONS)}."
        if not paragraphs or len(paragraphs[-1]) == _SENTENCES_PER_PARAGRAPH:
            paragraphs.append([])
        paragraphs[-1].append(sentence)
        length += len(sentence) + 1
    return [" ".join(p) for p in paragraphs] + [_MARKER]


def build_pdf(size_kb: int, out_dir: Path) -> Path:
    pdf = FPDF()
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=timezone.utc))
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for paragraph in _paragraphs(size_kb * 1000):
        pdf.multi_cell(0, 5, paragraph, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"attach_{size_kb}kb.pdf"
    pdf.output(str(path))
    return path


def build_all(out_dir: Path = _DEFAULT_DIR) -> list[Path]:
    return [build_pdf(size_kb, out_dir) for size_kb in SIZES_KB]


def main() -> None:
    for path in build_all():
        text = extract_text(filename=path.name, content=path.read_bytes(), max_chars=1_000_000)
        print(f"{path.name}: {len(text)} extracted characters")


if __name__ == "__main__":
    main()
