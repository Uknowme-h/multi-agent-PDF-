"""Optional LangSmith tracing.

LangChain/LangGraph read tracing settings from process environment variables, while our
settings may come from a .env file. This exports them when tracing is enabled, so local
runs and Docker behave the same. With tracing off, nothing is sent anywhere.
"""

import logging
import os

from app.core.config import Settings

logger = logging.getLogger(__name__)


def configure_tracing(settings: Settings) -> None:
    if not settings.tracing_enabled:
        os.environ["LANGSMITH_TRACING"] = "false"
        return
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    logger.info("LangSmith tracing enabled (project %s)", settings.langsmith_project)
