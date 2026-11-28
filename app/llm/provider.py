"""Single place that knows which LLM/embedding provider is used.

Everything else asks for `get_chat_model()` or calls `embed_documents` / `embed_query`,
and any provider failure surfaces as `LLMError` so callers handle one exception type.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.core.config import get_settings
from app.core.errors import LLMError

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "your-gemini-api-key"}


def _api_key() -> str:
    key = get_settings().google_api_key
    if key in _PLACEHOLDER_KEYS:
        raise LLMError("GOOGLE_API_KEY is not configured. Set it in your .env file.")
    return key


@lru_cache
def get_chat_model() -> BaseChatModel:
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=_api_key(),
        # No temperature: Gemini 4 models use fixed sampling defaults and ignore it.
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


@lru_cache
def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    settings = get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=_api_key(),
        output_dimensionality=settings.embedding_dim,
    )


@contextmanager
def llm_call(action: str) -> Iterator[None]:
    """Convert any provider exception into an LLMError with a user-safe message."""
    try:
        yield
    except LLMError:
        raise
    except Exception as exc:
        logger.exception("LLM call failed during %s", action)
        raise LLMError(
            f"The language model is unavailable right now ({action} failed). Please try again."
        ) from exc


def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    with llm_call("embedding documents"):
        return _get_embeddings().embed_documents(texts, task_type="RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    with llm_call("embedding the query"):
        return _get_embeddings().embed_query(text, task_type="RETRIEVAL_QUERY")
