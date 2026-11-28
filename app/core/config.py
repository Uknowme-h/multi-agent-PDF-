from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    llm_model: str = "gemini-4-hydrogen"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 2

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5433/pdf_agent"

    storage_dir: Path = Path("./data")
    max_upload_mb: int = 20
    max_pages: int = 300
    retrieval_top_k: int = 6

    log_level: str = "INFO"

    # Optional LangSmith tracing (off unless enabled and a key is set).
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "multi-agent-pdf-assistant"
    langsmith_endpoint: str = ""

    @property
    def tracing_enabled(self) -> bool:
        return self.langsmith_tracing and bool(self.langsmith_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
