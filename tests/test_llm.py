"""Tests for daio.llm.

Unit tests swap in a fake Gemini client, so they need no network or key.
Tests marked `live` call the real API and are skipped without a key.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors
from pydantic import BaseModel

from daio import config, llm


class Capital(BaseModel):
    country: str
    capital: str


class FakeModels:
    """Stands in for client.models; replays a scripted list of outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def generate_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": "fake"}})


def response(text="hello", parsed=None):
    return SimpleNamespace(text=text, parsed=parsed)


@pytest.fixture
def fake(monkeypatch):
    """Install a fake client and make retries instant. Returns a setter."""
    monkeypatch.setattr(llm, "_sleep_before_retry", lambda attempt: None)
    llm.reset_llm_stats()

    def install(*outcomes):
        models = FakeModels(outcomes)
        monkeypatch.setattr(llm, "_client", SimpleNamespace(models=models))
        return models

    yield install
    llm.reset_llm_stats()


def test_plain_prompt_returns_text_and_passes_system(fake):
    models = fake(response(text="Paris"))
    assert llm.ask_llm("Capital of France?", system="Be brief.") == "Paris"
    req = models.requests[0]
    assert req["contents"] == "Capital of France?"
    assert req["model"] == config.MODEL
    assert req["config"].system_instruction == "Be brief."
    assert req["config"].response_schema is None


def test_schema_sets_json_config_and_returns_parsed(fake):
    expected = Capital(country="France", capital="Paris")
    models = fake(response(text="{}", parsed=expected))
    assert llm.ask_llm("Capital of France?", schema=Capital) is expected
    cfg = models.requests[0]["config"]
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is Capital


def test_unparseable_schema_response_raises(fake):
    fake(response(text="not json", parsed=None))
    with pytest.raises(ValueError, match="Capital"):
        llm.ask_llm("Capital of France?", schema=Capital)


@pytest.mark.parametrize("code", [429, 503, 504])
def test_retryable_errors_are_retried(fake, code):
    models = fake(api_error(code), api_error(code), response(text="ok"))
    assert llm.ask_llm("hi") == "ok"
    assert len(models.requests) == 3
    assert llm.llm_stats() == {"calls": 1, "retries": 2}


def test_non_retryable_error_raises_immediately(fake):
    models = fake(api_error(400), response(text="never reached"))
    with pytest.raises(errors.APIError):
        llm.ask_llm("hi")
    assert len(models.requests) == 1
    assert llm.llm_stats() == {"calls": 0, "retries": 0}


def test_gives_up_after_max_retries(fake):
    models = fake(*[api_error(429)] * (llm.MAX_RETRIES + 1))
    with pytest.raises(errors.APIError):
        llm.ask_llm("hi")
    assert len(models.requests) == llm.MAX_RETRIES + 1
    assert llm.llm_stats()["retries"] == llm.MAX_RETRIES


def test_counter_counts_and_resets(fake):
    fake(response(), response())
    llm.ask_llm("one")
    llm.ask_llm("two")
    assert llm.llm_stats()["calls"] == 2
    llm.reset_llm_stats()
    assert llm.llm_stats() == {"calls": 0, "retries": 0}


def test_missing_api_key_raises_helpful_error(monkeypatch):
    monkeypatch.setattr(config, "get_secret", lambda name: None)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        config.get_api_key()


# --- Live tests: the two step 1 checks against the real API ---------------

live = pytest.mark.skipif(
    not config.get_secret("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"
)


@pytest.fixture
def real_client(monkeypatch):
    """Use a fresh real client (undoes any fake left by other tests)."""
    monkeypatch.setattr(llm, "_client", None)


@pytest.mark.live
@live
def test_live_plain_text(real_client):
    answer = llm.ask_llm("Reply with exactly the word: pong")
    assert "pong" in answer.lower()


@pytest.mark.live
@live
def test_live_structured(real_client):
    result = llm.ask_llm(
        "What is the capital of France?",
        system="Answer with the country and its capital.",
        schema=Capital,
    )
    assert isinstance(result, Capital)
    assert result.capital.lower() == "paris"
