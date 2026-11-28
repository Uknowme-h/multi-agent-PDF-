import os

# Never send test runs to LangSmith, whatever .env says (env vars override .env).
os.environ["LANGSMITH_TRACING"] = "false"

import hashlib  # noqa: E402
import math  # noqa: E402
from collections.abc import Callable, Iterator  # noqa: E402

import pymupdf
import pytest

from app.core.config import get_settings
from app.core.errors import LLMError


def build_pdf(pages: list[str | list[tuple]]) -> bytes:
    """Build a PDF. Each page is a string, or a list of (text, insert_text kwargs) lines."""
    doc = pymupdf.open()
    for page in pages:
        pdf_page = doc.new_page()
        lines = [(page, {})] if isinstance(page, str) else page
        y = 72
        for text, kwargs in lines:
            pdf_page.insert_text((72, y), text, **{"fontsize": 12, **kwargs})
            y += 28
    return doc.tobytes()


@pytest.fixture
def make_pdf() -> Callable[..., bytes]:
    return build_pdf


def _fake_vector(text: str) -> list[float]:
    """Deterministic pseudo-embedding: hashed bag of words, L2-normalised."""
    dim = get_settings().embedding_dim
    vec = [0.0] * dim
    for word in text.lower().split():
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.services.documents.embed_documents", lambda texts: [_fake_vector(t) for t in texts]
    )
    monkeypatch.setattr("app.services.retrieval.embed_query", _fake_vector)


@pytest.fixture
def llm_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the LLM provider being unavailable for every agent."""

    def unavailable():
        raise LLMError("The language model is unavailable right now. Please try again.")

    for module in ("orchestrator", "respond", "upload", "rag", "edit"):
        monkeypatch.setattr(f"app.agents.{module}.get_chat_model", unavailable)


@pytest.fixture(scope="session")
def database() -> Iterator[None]:
    from app.db.session import init_db, ping_db

    if not ping_db():
        pytest.skip("Postgres is not reachable (start it with `docker compose up -d db`).")
    init_db()
    yield


@pytest.fixture
def client(database, tmp_path, monkeypatch) -> Iterator:
    from fastapi.testclient import TestClient

    from app.agents import graph
    from app.main import app

    monkeypatch.setattr(get_settings(), "storage_dir", tmp_path)
    with TestClient(app) as test_client:
        yield test_client
    graph.close_graph()
