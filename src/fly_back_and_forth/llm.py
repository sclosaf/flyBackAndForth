"""Builds the chat model named in FLY_BACK_AND_FORTH_MODEL ("provider:model").

Supported providers and what each one needs:
- google_genai:<model>  Gemini, GOOGLE_API_KEY (or GEMINI_API_KEY), extra "gemini"
- openai:<model>        OpenAI, OPENAI_API_KEY, installed by default
- ollama:<model>        local Ollama, no key, extra "local"

A missing key or package is reported with what to do, before any request is made.
"""
from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

PROVIDERS: dict[str, tuple[tuple[str, ...], str | None]] = {
    # provider: (accepted key variables, pip extra that installs it)
    "google_genai": (("GOOGLE_API_KEY", "GEMINI_API_KEY"), "gemini"),
    "openai": (("OPENAI_API_KEY",), None),
    "ollama": ((), "local"),
}


class LLMConfigError(RuntimeError):
    pass


def check_model(model: str) -> str:
    """Validate "provider:model" and its API key; return the provider."""
    provider, sep, name = model.partition(":")
    if not sep or not name:
        raise LLMConfigError(f"FLY_BACK_AND_FORTH_MODEL={model!r}: use the form provider:model, "
                             "e.g. google_genai:gemini-3.1-flash-lite")
    if provider not in PROVIDERS:
        raise LLMConfigError(f"unsupported provider {provider!r}: use one of {', '.join(PROVIDERS)}")
    keys, _ = PROVIDERS[provider]
    if keys and not any(os.environ.get(k) for k in keys):
        raise LLMConfigError(f"{' or '.join(keys)} is not set: add it to .env (see .env.example)")
    return provider


def make_llm(model: str) -> BaseChatModel:
    from langchain.chat_models import init_chat_model

    provider = check_model(model)
    try:
        return init_chat_model(model, temperature=0)
    except ImportError as exc:
        extra = PROVIDERS[provider][1]
        hint = f'uv pip install -e ".[{extra}]"' if extra else "uv pip install -e ."
        raise LLMConfigError(f"the package for {provider} is not installed: run {hint}") from exc
