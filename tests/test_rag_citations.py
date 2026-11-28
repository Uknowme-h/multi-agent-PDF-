from app.agents.rag import Citation, RagAnswer, _verify_and_render
from app.services.retrieval import RetrievedChunk


def chunk(cid: str, page: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(cid, "doc-1", "policy.pdf", 1, page, text, 0.9)


SOURCES = {
    "S1": chunk("c1", 2, "The nightly hotel limit is $180 in most cities and $250 in London."),
    "S2": chunk("c2", 3, "The daily meal allowance is $60. Alcohol is not reimbursable."),
}


def test_verified_citations_use_database_pages_and_renumber_markers():
    answer = RagAnswer(
        found=True,
        answer="London hotels are capped at $250 [S1]; meals at $60 [S2].",
        citations=[
            Citation(source_id="S1", quote="$250 in London"),
            Citation(source_id="S2", quote="The daily meal allowance is $60."),
        ],
    )
    text, citations = _verify_and_render(answer, SOURCES)
    assert [(c["id"], c["page"], c["verified"]) for c in citations] == [
        (1, 2, "exact"),
        (2, 3, "exact"),
    ]
    assert "[1]" in text and "[2]" in text and "[S1]" not in text
    assert "policy.pdf, p. 2" in text


def test_fabricated_quotes_and_unknown_sources_are_dropped():
    answer = RagAnswer(
        found=True,
        answer="Everything is reimbursable [S2][S9].",
        citations=[
            Citation(source_id="S2", quote="All expenses are reimbursable without limits"),
            Citation(source_id="S9", quote="anything"),
        ],
    )
    text, citations = _verify_and_render(answer, SOURCES)
    assert citations == []
    assert "couldn't verify" in text
    assert "[S" not in text


def test_not_found_answer_has_no_warning_or_sources():
    answer = RagAnswer(found=False, answer="The documents don't cover parental leave.")
    text, citations = _verify_and_render(answer, SOURCES)
    assert citations == []
    assert text == "The documents don't cover parental leave."
