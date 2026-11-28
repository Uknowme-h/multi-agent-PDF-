from types import SimpleNamespace

import pymupdf
import pytest

from app.core.errors import EditFailedError
from app.services.pdf_editing import EditSession


@pytest.fixture
def session(make_pdf):
    data = make_pdf([
        [("Budget: $50,000. Owner: Priya.", {}), ("Contact priya@acme.com today.", {}),
         ("Status: Draft", {})],
        [("Appendix. Status: Draft", {})],
        [("Last page.", {})],
    ])
    doc = pymupdf.open(stream=data, filetype="pdf")
    s = EditSession(document=SimpleNamespace(id="doc"), base=SimpleNamespace(version=1), doc=doc)
    yield s
    s.close()


def all_text(session: EditSession) -> str:
    return "\n".join(p.get_text() for p in session.doc)


def test_replace_unique_text(session):
    result = session.replace_text("$50,000", "$65,000")
    assert result["occurrences"] == 1
    assert "$65,000" in all_text(session)
    assert "$50,000" not in all_text(session)


def test_matching_is_case_sensitive(session):
    with pytest.raises(EditFailedError, match="not found"):
        session.replace_text("budget: $50,000", "x")


def test_ambiguous_match_is_refused_with_locations(session):
    with pytest.raises(EditFailedError, match="appears 2 times") as exc:
        session.replace_text("Status: Draft", "Status: Final")
    assert [d["page"] for d in exc.value.details] == [1, 2]
    assert session.operations == []


def test_ambiguity_resolved_by_page_or_replace_all(session):
    session.replace_text("Status: Draft", "Status: Final", page=2)
    assert "Status: Final" in session.read_page(2)
    assert "Status: Draft" in session.read_page(1)

    session.replace_text("Status: Draft", "Status: Final", replace_all=True)
    assert "Status: Draft" not in all_text(session)


def test_replacement_that_cannot_fit_is_refused_without_changes(session):
    with pytest.raises(EditFailedError, match="too long"):
        session.replace_text("$50,000", "$65,000 approved by the finance committee")
    assert "$50,000" in session.read_page(1)
    assert session.operations == []


def test_redaction_removes_the_underlying_text(session):
    result = session.redact(r"[\w.+-]+@[\w-]+\.\w+", is_regex=True)
    assert result["occurrences"] == 1
    assert "priya@acme.com" not in all_text(session)


def test_redact_missing_text_fails(session):
    with pytest.raises(EditFailedError):
        session.redact("not in the document")


def test_delete_pages(session):
    result = session.delete_pages([2])
    assert result["remaining_pages"] == 2
    assert "Appendix" not in all_text(session)


@pytest.mark.parametrize("pages", [[9], [1, 2, 3]], ids=["out-of-range", "all-pages"])
def test_delete_pages_rejects_invalid_requests(session, pages):
    with pytest.raises(EditFailedError):
        session.delete_pages(pages)
