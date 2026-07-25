"""LLM factory — supports OpenAI and NVIDIA NIM (OpenAI-compatible) backends."""

from __future__ import annotations

import os
from typing import Optional

from langchain_openai import ChatOpenAI


def _resolve_provider() -> str:
    return os.getenv("LLM_PROVIDER", "openai").strip().lower()


def _resolve_model(explicit_model: Optional[str]) -> str:
    if explicit_model:
        return explicit_model

    provider = _resolve_provider()
    if provider == "nvidia":
        return os.getenv("LLM_MODEL", "z-ai/glm-5.2")
    return os.getenv("LLM_MODEL", "gpt-4o-mini")


def validate_llm_credentials() -> None:
    """Raise a clear error when required API credentials are missing."""
    provider = _resolve_provider()
    if provider == "nvidia":
        if not os.getenv("NVIDIA_API_KEY"):
            raise EnvironmentError(
                "NVIDIA_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )


def create_chat_llm(
    *,
    model: Optional[str] = None,
    temperature: float = 0.0,
    timeout: Optional[int] = None,
    max_retries: int = 2,
    streaming: bool = False,
    max_tokens: Optional[int] = None,
) -> ChatOpenAI:
    """
    Create a LangChain chat model.

    Set ``LLM_PROVIDER=nvidia`` to route through NVIDIA's OpenAI-compatible API
    (e.g. GLM-5.2). Defaults to OpenAI when unset.
    """
    provider = _resolve_provider()
    resolved_model = _resolve_model(model)
    resolved_timeout = timeout or int(os.getenv("LLM_REQUEST_TIMEOUT", "300"))
    resolved_max_tokens = max_tokens or int(os.getenv("LLM_MAX_TOKENS", "4096"))

    common_kwargs = {
        "model": resolved_model,
        "temperature": temperature,
        "timeout": resolved_timeout,
        "max_retries": max_retries,
        "streaming": streaming,
        "max_tokens": resolved_max_tokens,
    }

    if provider == "nvidia":
        return ChatOpenAI(
            api_key=os.getenv("NVIDIA_API_KEY"),
            base_url=os.getenv(
                "NVIDIA_BASE_URL",
                "https://integrate.api.nvidia.com/v1",
            ),
            **common_kwargs,
        )

    return ChatOpenAI(**common_kwargs)
