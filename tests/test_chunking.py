from app.services.chunking import chunk_pages
from app.services.pdf_validation import PageText


def test_chunks_never_span_pages_and_respect_size():
    long_text = " ".join(f"Sentence {i} is about topic {i % 7}." for i in range(400))
    chunks = chunk_pages([PageText(1, long_text), PageText(2, "Short page.")], size=500)

    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text) <= 500 for c in chunks)
    assert [c.text for c in chunks if c.page == 2] == ["Short page."]
    page_one = [c.index for c in chunks if c.page == 1]
    assert page_one == list(range(len(page_one)))


def test_consecutive_chunks_overlap():
    text = " ".join(f"word{i}" for i in range(600))
    chunks = chunk_pages([PageText(1, text)], size=400, overlap=80)
    assert len(chunks) > 1
    tail = chunks[0].text.split()[-3:]
    assert " ".join(tail) in chunks[1].text


def test_empty_pages_produce_no_chunks():
    assert chunk_pages([PageText(1, "   "), PageText(2, "")]) == []
