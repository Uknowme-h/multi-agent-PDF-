"""Deterministic PDF edit tools, modelled on coding-agent edit tools.

The model never produces PDF bytes. It calls these tools, which:
- match text exactly (case-sensitive) and fail loudly on zero or ambiguous matches,
- require `replace_all=True` or a `page` to disambiguate multiple matches,
- truly remove redacted text (apply_redactions), not just draw boxes over it,
- work on an in-memory copy; `commit()` writes the result as a NEW version, so the
  uploaded original (and every earlier version) is never modified.

Limitations: matching works within a single line of text; phrases that wrap across lines
are not found. PDF text does not reflow, so replacement text (Helvetica, original size and
colour) must fit in the space up to the next glyph; it may shrink to 60% of the original
size, and is refused rather than overlapping neighbouring text.
"""

import re
from dataclasses import dataclass, field
from typing import Any

import pymupdf
from sqlalchemy.orm import Session

from app.core.errors import EditFailedError
from app.db.models import Document, DocumentVersion
from app.services import storage
from app.services.documents import index_pages
from app.services.pdf_validation import PageText, visible_text
from app.services.security import sanitize_text

_MAX_REPORTED_MATCHES = 10
_MIN_FONT_SIZE = 5.0
_MIN_SHRINK = 0.6  # never shrink replacement text below 60% of the original size
_PAGE_MARGIN = 36.0


@dataclass
class Match:
    page: int  # 1-based
    rect: pymupdf.Rect
    context: str

    def describe(self) -> dict[str, Any]:
        return {"page": self.page, "context": self.context}


@dataclass
class EditSession:
    document: Document
    base: DocumentVersion
    doc: pymupdf.Document
    operations: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def open(cls, document: Document) -> "EditSession":
        base = document.latest_version
        doc = pymupdf.open(stream=storage.read_file(base.path), filetype="pdf")
        return cls(document=document, base=base, doc=doc)

    # ------------------------------------------------------------------ read tools

    def read_page(self, page: int) -> str:
        pdf_page = self.doc[self._page_index(page)]
        text, _ = visible_text(pdf_page)
        return sanitize_text(text).text

    def search_text(self, text: str, page: int | None = None) -> list[dict[str, Any]]:
        return [m.describe() for m in self._find(text, page)]

    # ------------------------------------------------------------------ write tools

    def replace_text(
        self, old: str, new: str, *, page: int | None = None, replace_all: bool = False
    ) -> dict[str, Any]:
        if not old.strip():
            raise EditFailedError("The text to replace must not be empty.")
        if old == new:
            raise EditFailedError("The replacement is identical to the original text.")
        matches = self._require_matches(old, page, replace_all)

        # Plan every replacement before touching the page, so a misfit leaves no partial edit.
        plans: dict[int, list[tuple[Match, dict[str, Any], float]]] = {}
        shrunk = False
        for m in matches:
            pdf_page = self.doc[m.page - 1]
            style = _style_at(pdf_page, m.rect)
            size = _fit_size(new, style["size"], _available_width(pdf_page, m.rect))
            if size is None:
                raise EditFailedError(
                    f"'{new}' is too long to fit where '{old}' is on page {m.page}: PDF text "
                    "does not reflow, so the replacement must be about the same length. "
                    "Try a shorter replacement."
                )
            shrunk = shrunk or size < style["size"]
            plans.setdefault(m.page, []).append((m, style, size))

        for page_no, page_plans in plans.items():
            pdf_page = self.doc[page_no - 1]
            for m, _, _ in page_plans:
                pdf_page.add_redact_annot(m.rect, fill=False)
            _apply_redactions(pdf_page)
            for m, style, size in page_plans:
                if new:
                    pdf_page.insert_text(
                        (m.rect.x0, style["baseline"]),
                        new,
                        fontsize=size,
                        fontname="helv",
                        color=style["color"],
                    )

        op = {"op": "replace_text", "old": old, "new": new, "page": page}
        if shrunk:
            op["note"] = "font size reduced to fit"
        return self._record(op, matches)

    def redact(
        self, text: str, *, page: int | None = None, is_regex: bool = False
    ) -> dict[str, Any]:
        """Black out and permanently remove every occurrence (redaction is always 'all')."""
        targets = self._regex_targets(text, page) if is_regex else [text]
        matches = [m for t in targets for m in self._find(t, page)]
        if not matches:
            what = f"pattern /{text}/" if is_regex else f"'{text}'"
            raise EditFailedError(f"No occurrences of {what} found to redact.")

        for page_no, page_matches in _group_by_page(matches).items():
            pdf_page = self.doc[page_no - 1]
            for m in page_matches:
                pdf_page.add_redact_annot(m.rect, fill=(0, 0, 0))
            _apply_redactions(pdf_page)

        return self._record(
            {"op": "redact", "text": text, "is_regex": is_regex, "page": page}, matches
        )

    def delete_pages(self, pages: list[int]) -> dict[str, Any]:
        unique = sorted(set(pages))
        if not unique:
            raise EditFailedError("No pages given to delete.")
        for p in unique:
            self._page_index(p)
        if len(unique) >= self.doc.page_count:
            raise EditFailedError("Cannot delete every page of the document.")
        self.doc.delete_pages([p - 1 for p in unique])
        op = {"op": "delete_pages", "pages": unique}
        self.operations.append(op)
        return {**op, "remaining_pages": self.doc.page_count}

    def revert_to(self, version: DocumentVersion) -> dict[str, Any]:
        """Make the next version a copy of an earlier one (undo). History is kept."""
        if version.document_id != self.document.id:
            raise EditFailedError("That version belongs to a different document.")
        self.doc.close()
        self.doc = pymupdf.open(stream=storage.read_file(version.path), filetype="pdf")
        op = {"op": "revert", "to_version": version.version}
        self.operations.append(op)
        return {**op, "pages": self.doc.page_count}

    # ------------------------------------------------------------------ commit

    def commit(self, db: Session) -> DocumentVersion | None:
        """Save all operations as one new version and index it. No-op if nothing changed."""
        if not self.operations:
            return None
        data = self.doc.tobytes(garbage=4, deflate=True, clean=True)
        number = self.base.version + 1
        path = storage.write_version(self.document.id, number, data)
        try:
            version = DocumentVersion(
                document_id=self.document.id,
                version=number,
                path=str(path),
                page_count=self.doc.page_count,
                operations=self.operations,
            )
            pages = [
                PageText(page=i, text=sanitize_text(visible_text(p)[0]).text)
                for i, p in enumerate(self.doc, start=1)
            ]
            index_pages(version, pages)
            db.add(version)
            db.commit()
        except Exception:
            db.rollback()
            path.unlink(missing_ok=True)
            raise
        db.refresh(self.document)
        return version

    def close(self) -> None:
        self.doc.close()

    # ------------------------------------------------------------------ helpers

    def _record(self, op: dict[str, Any], matches: list[Match]) -> dict[str, Any]:
        op = {k: v for k, v in op.items() if v is not None}
        op["occurrences"] = len(matches)
        op["pages_affected"] = sorted({m.page for m in matches})
        self.operations.append(op)
        return op

    def _page_index(self, page: int) -> int:
        if not 1 <= page <= self.doc.page_count:
            raise EditFailedError(
                f"Page {page} does not exist; the document has {self.doc.page_count} pages."
            )
        return page - 1

    def _pages(self, page: int | None) -> list[int]:
        return [page] if page is not None else list(range(1, self.doc.page_count + 1))

    def _find(self, text: str, page: int | None) -> list[Match]:
        """Exact, case-sensitive matches (PyMuPDF's search is case-insensitive)."""
        needle = " ".join(text.split())
        matches = []
        for page_no in self._pages(page):
            pdf_page = self.doc[self._page_index(page_no)]
            for rect in pdf_page.search_for(text):
                found = " ".join(pdf_page.get_textbox(rect).split())
                if needle in found:
                    matches.append(Match(page_no, rect, _context(pdf_page, rect)))
        return matches

    def _require_matches(self, text: str, page: int | None, replace_all: bool) -> list[Match]:
        matches = self._find(text, page)
        scope = f" on page {page}" if page else ""
        if not matches:
            raise EditFailedError(
                f"'{text}' was not found{scope}. Text must match exactly (case-sensitive) and "
                "sit on one line. Use read_page or search_text to find the exact wording."
            )
        if len(matches) > 1 and not replace_all:
            raise EditFailedError(
                f"'{text}' appears {len(matches)} times{scope}. Pass a page number to narrow "
                "it down, or replace_all=true to change every occurrence.",
                details=[m.describe() for m in matches[:_MAX_REPORTED_MATCHES]],
            )
        return matches

    def _regex_targets(self, pattern: str, page: int | None) -> list[str]:
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise EditFailedError(f"Invalid regular expression: {exc}") from exc
        found: set[str] = set()
        for page_no in self._pages(page):
            text = self.doc[self._page_index(page_no)].get_text("text")
            for line in text.splitlines():
                found.update(m.group(0) for m in compiled.finditer(line) if m.group(0).strip())
        return sorted(found, key=len, reverse=True)


def _group_by_page(matches: list[Match]) -> dict[int, list[Match]]:
    grouped: dict[int, list[Match]] = {}
    for m in matches:
        grouped.setdefault(m.page, []).append(m)
    return grouped


def _context(page: pymupdf.Page, rect: pymupdf.Rect) -> str:
    line = pymupdf.Rect(page.rect.x0, rect.y0, page.rect.x1, rect.y1)
    return " ".join(page.get_textbox(line).split())[:160]


def _style_at(page: pymupdf.Page, rect: pymupdf.Rect) -> dict[str, Any]:
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"].strip() and pymupdf.Rect(span["bbox"]).intersects(rect):
                    return {
                        "size": span["size"],
                        "color": pymupdf.sRGB_to_pdf(span["color"]),
                        "baseline": span["origin"][1],
                    }
    return {"size": 11.0, "color": (0, 0, 0), "baseline": rect.y1 - rect.height * 0.2}


def _apply_redactions(page: pymupdf.Page) -> None:
    # Remove text only; keep images and vector graphics that merely overlap the area.
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE
    )


def _available_width(page: pymupdf.Page, rect: pymupdf.Rect) -> float:
    """Room from the match start to the next glyph on the same line (or the right margin)."""
    next_start = page.rect.x1 - _PAGE_MARGIN
    middle = (rect.y0 + rect.y1) / 2
    for x0, y0, x1, y1, *_ in page.get_text("words"):
        if y0 <= middle <= y1 and x1 > rect.x1 + 0.5:
            next_start = min(next_start, max(x0, rect.x1))
    return max(rect.width, next_start - rect.x0 - 1.0)


def _fit_size(text: str, size: float, available: float) -> float | None:
    """Largest font size (down to 60% of the original) at which `text` fits, else None."""
    if not text:
        return size
    floor = max(_MIN_FONT_SIZE, size * _MIN_SHRINK)
    while size >= floor:
        if pymupdf.get_text_length(text, "helv", size) <= available:
            return size
        size -= 0.25
    return None

