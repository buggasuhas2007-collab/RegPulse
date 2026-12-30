"""
LangSmith Tracer Setup
======================
Call setup_langsmith() once at application startup.
"""

import logging
import os

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def setup_langsmith():
    """Configure environment variables required for LangSmith auto-tracing."""
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY", "")
    project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT", "regpulse")
    endpoint = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")

    if not api_key:
        logger.warning(
            "[LangSmith] LANGSMITH_API_KEY not set — tracing DISABLED. "
            "Add it to .env to enable observability."
        )
        return

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ["LANGCHAIN_ENDPOINT"] = endpoint

    logger.info(f"[LangSmith] Tracing ENABLED → project: '{project}'  endpoint: {endpoint}")