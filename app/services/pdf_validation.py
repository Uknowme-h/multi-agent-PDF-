"""Deterministic PDF validation and text extraction. Runs before any model sees the file."""

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import pymupdf

from app.core.config import Settings
from app.core.errors import InvalidFileError, PayloadTooLargeError, UnsupportedMediaError
from app.services.security import sanitize_text, scan_for_injection

logger = logging.getLogger(__name__)

_WHITE = 0xFFFFFF
_MIN_FONT_SIZE = 1.0
_MIN_TEXT_CHARS = 20
_ACTIVE_CONTENT = re.compile(r"/(JavaScript|JS|Launch|OpenAction|AA)\b")


@dataclass
class PageText:
    page: int  # 1-based
    text: str


@dataclass
class ExtractedPdf:
    sha256: str
    page_count: int
    pages: list[PageText]
    flags: list[dict[str, Any]] = field(default_factory=list)


def validate_and_extract(data: bytes, filename: str, settings: Settings) -> ExtractedPdf:
    _check_basics(data, filename, settings)

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidFileError("The file is not a readable PDF (it may be corrupted).") from exc

    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise InvalidFileError("Password-protected PDFs are not supported.")
        if doc.page_count == 0:
            raise InvalidFileError("The PDF has no pages.")
        if doc.page_count > settings.max_pages:
            raise PayloadTooLargeError(
                f"The PDF has {doc.page_count} pages; the limit is {settings.max_pages}."
            )

        flags = _active_content_flags(doc)
        pages: list[PageText] = []
        for index, page in enumerate(doc, start=1):
            visible, hidden_spans = _visible_text(page)
            cleaned = sanitize_text(visible)
            pages.append(PageText(page=index, text=cleaned.text))

            if hidden_spans:
                flags.append({"type": "hidden_text_removed", "page": index, "count": hidden_spans})
            if cleaned.invisible_chars_removed:
                flags.append(
                    {
                        "type": "invisible_characters_removed",
                        "page": index,
                        "count": cleaned.invisible_chars_removed,
                    }
                )
            for finding in scan_for_injection(cleaned.text):
                flags.append({"type": "possible_prompt_injection", "page": index, **finding})

        if sum(len(p.text) for p in pages) < _MIN_TEXT_CHARS:
            raise InvalidFileError(
                "No extractable text found. Scanned/image-only PDFs are not supported (no OCR)."
            )

        if flags:
            logger.warning("Security flags for %s: %s", filename, flags)
        return ExtractedPdf(
            sha256=hashlib.sha256(data).hexdigest(),
            page_count=doc.page_count,
            pages=pages,
            flags=flags,
        )


def _check_basics(data: bytes, filename: str, settings: Settings) -> None:
    if not data:
        raise InvalidFileError("The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"The file exceeds the {settings.max_upload_mb} MB limit.")
    # Check the magic bytes, not just the extension: a renamed .exe/.docx is rejected here.
    if b"%PDF-" not in data[:1024]:
        raise UnsupportedMediaError(f"'{filename}' is not a PDF file.")


def _visible_text(page: pymupdf.Page) -> tuple[str, int]:
    """Extract text a human reader would see, dropping spans that are hidden.

    Hidden = fully transparent / invisible render mode, white, microscopic, or outside the
    page area. These are common places to hide instructions aimed at the model.
    Caveat: white text on a dark background is legitimate but will be dropped too.
    """
    page_rect = page.rect
    hidden = 0
    lines_out: list[str] = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            parts = []
            for span in line["spans"]:
                if not span["text"].strip():
                    parts.append(span["text"])
                    continue
                if (
                    span.get("alpha", 255) == 0
                    or span["color"] == _WHITE
                    or span["size"] < _MIN_FONT_SIZE
                    or not pymupdf.Rect(span["bbox"]).intersects(page_rect)
                ):
                    hidden += 1
                    continue
                parts.append(span["text"])
            line_text = "".join(parts).strip()
            if line_text:
                lines_out.append(line_text)
        lines_out.append("")  # paragraph break between blocks
    return "\n".join(lines_out), hidden


def _active_content_flags(doc: pymupdf.Document) -> list[dict[str, Any]]:
    """Flag scripts, auto-actions and attachments. They are never executed or extracted."""
    flags: list[dict[str, Any]] = []
    if doc.embfile_count():
        flags.append({"type": "embedded_files", "count": doc.embfile_count()})
    kinds: set[str] = set()
    for xref in range(1, doc.xref_length()):
        try:
            kinds.update(_ACTIVE_CONTENT.findall(doc.xref_object(xref, compressed=True)))
        except Exception:
            continue
    if kinds:
        flags.append({"type": "active_content", "kinds": sorted(kinds)})
    return flags
