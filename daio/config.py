"""Configuration shared by every part of the project.

Secrets are read from Colab Secrets when running on Colab, and from the
repo's `.env` file when running locally. Keys are never hardcoded or printed.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent

# Override with GEMINI_MODEL in .env (or the environment) to swap models
# without editing code. In Dec 2026 the full Flash models (3.5-3.8) returned
# 503/504 on the free tier and the 2.5 models were closed to new keys, so the
# default is Flash-Lite. Try GEMINI_MODEL=gemini-3.8-flash when it's available.
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Load .env once at import time. Existing environment variables win.
load_dotenv(REPO_ROOT / ".env")


def in_colab() -> bool:
    """Return True when running inside a Google Colab kernel."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def get_secret(name: str) -> str | None:
    """Look up a secret in Colab Secrets first, then in the environment/.env."""
    if in_colab():
        try:
            from google.colab import userdata

            value = userdata.get(name)
            if value:
                return value
        except Exception:
            # Secret missing or notebook access not granted; fall through.
            pass
    return os.getenv(name) or None


def get_api_key() -> str:
    """Return the Gemini API key, or raise with instructions on where to add it."""
    key = get_secret("GEMINI_API_KEY")
    if not key:
        where = (
            "Colab Secrets (key icon in the left sidebar, with Notebook access on)"
            if in_colab()
            else f"{REPO_ROOT / '.env'} as GEMINI_API_KEY=..."
        )
        raise RuntimeError(f"GEMINI_API_KEY not found. Add it to {where}.")
    return key


MODEL = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL

# Where the Olist DuckDB file lives. Override with OLIST_DB_PATH.
DEFAULT_DB_PATH = (
    Path("/content/olist.duckdb") if in_colab() else REPO_ROOT / "data" / "olist.duckdb"
)
DB_PATH = Path(os.getenv("OLIST_DB_PATH") or DEFAULT_DB_PATH)
