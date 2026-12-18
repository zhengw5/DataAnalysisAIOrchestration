"""The single entry point for LLM calls: every agent uses `ask_llm`.

Keeping all calls in one place gives one spot for retries on free-tier rate
limits, structured (Pydantic) output, and counting how many calls each
question uses.
"""

from __future__ import annotations

import random
import time
from typing import Any, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from daio import config

T = TypeVar("T", bound=BaseModel)

# 429 = rate limited, 503 = model overloaded, 504 = request hit its deadline.
RETRYABLE_CODES = {429, 503, 504}
MAX_RETRIES = 5
BASE_DELAY_SECONDS = 1.0
# Without a timeout a stalled request can hang forever. The server turns this
# deadline into a 504, which is retried like the others.
REQUEST_TIMEOUT_MS = 60_000

_client: genai.Client | None = None
_stats = {"calls": 0, "retries": 0}


def get_client() -> genai.Client:
    """Create the Gemini client on first use and reuse it afterwards."""
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=config.get_api_key(),
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        )
    return _client


def llm_stats() -> dict[str, int]:
    """Return a copy of the call counter: successful calls and retries."""
    return dict(_stats)


def reset_llm_stats() -> None:
    """Zero the call counter, e.g. at the start of each question."""
    _stats["calls"] = 0
    _stats["retries"] = 0


def _sleep_before_retry(attempt: int) -> None:
    """Exponential backoff (1s, 2s, 4s, ...) with a little random jitter."""
    time.sleep(BASE_DELAY_SECONDS * (2**attempt) + random.uniform(0, 0.5))


def ask_llm(
    prompt: str,
    system: str | None = None,
    schema: type[T] | None = None,
    model: str | None = None,
) -> str | T | Any:
    """Send one prompt to Gemini and return the answer.

    Args:
        prompt: The user prompt.
        system: Optional system instruction.
        schema: Optional Pydantic model. When given, Gemini is asked for JSON
            matching it and the parsed object is returned instead of text.
        model: Optional model override; defaults to `config.MODEL`.

    Returns:
        The response text, or an instance of `schema` when one is given.

    Raises:
        ValueError: A schema was given but the response could not be parsed.
        google.genai.errors.APIError: A non-retryable API error, or a
            retryable one that persisted after MAX_RETRIES retries.
    """
    config_kwargs: dict[str, Any] = {"system_instruction": system}
    if schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = schema
    gen_config = types.GenerateContentConfig(**config_kwargs)

    attempt = 0
    while True:
        try:
            resp = get_client().models.generate_content(
                model=model or config.MODEL,
                contents=prompt,
                config=gen_config,
            )
            break
        except errors.APIError as e:
            if e.code not in RETRYABLE_CODES or attempt >= MAX_RETRIES:
                raise
            _stats["retries"] += 1
            _sleep_before_retry(attempt)
            attempt += 1

    _stats["calls"] += 1

    if schema is None:
        return resp.text
    if resp.parsed is None:
        raise ValueError(
            f"Expected a {schema.__name__} but the response could not be parsed: "
            f"{(resp.text or '')[:300]!r}"
        )
    return resp.parsed
