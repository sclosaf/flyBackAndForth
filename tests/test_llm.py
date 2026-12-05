"""LLM setup and request parsing failures, offline: no API keys, no network."""
from datetime import date

import pytest
from langchain_core.exceptions import OutputParserException

from fly_back_and_forth.config import SearchConfig
from fly_back_and_forth.graph import nodes
from fly_back_and_forth.llm import LLMConfigError, check_model, make_llm

KEYS = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize("model", ["gemini-3.1-flash-lite", "google_genai:", "mistral:large"])
def test_malformed_or_unsupported_model_is_rejected(model):
    with pytest.raises(LLMConfigError):
        check_model(model)


@pytest.mark.parametrize(("model", "key"), [("google_genai:gemini-x", "GOOGLE_API_KEY"),
                                           ("openai:gpt-x", "OPENAI_API_KEY")])
def test_missing_key_is_reported_before_any_request(model, key):
    with pytest.raises(LLMConfigError, match=key):
        check_model(model)


def test_gemini_accepts_either_key_name(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    assert check_model("google_genai:gemini-x") == "google_genai"


def test_ollama_needs_no_key():
    assert check_model("ollama:llama3.1") == "ollama"


def test_gemini_model_builds_offline(monkeypatch):
    pytest.importorskip("langchain_google_genai")
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    llm = make_llm("google_genai:gemini-3.1-flash-lite")
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"


class StubLLM:
    """Stands in for a chat model whose structured output fails in a given way."""

    def __init__(self, outcome):
        self.outcome = outcome

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize("outcome", [None, OutputParserException("not JSON")])
def test_unparsable_model_answer_becomes_an_error_not_a_crash(outcome):
    parse = nodes.make_parse_request(StubLLM(outcome), SearchConfig())
    out = parse({"today": date(2026, 12, 5), "user_input": "somewhere nice"})
    assert out["request"] is None
    assert "could not understand the request" in out["errors"][0]
