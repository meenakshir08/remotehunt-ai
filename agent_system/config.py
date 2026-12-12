"""Model and secrets configuration for RemoteHunt AI."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

GROQ_MODEL = "openai/gpt-oss-120b"
DEEPSEEK_MODEL = "deepseek-chat"


def _read_streamlit_secret(name: str) -> str:
    """Safely read a key from st.secrets without failing if secrets.toml is absent."""
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return ""


def get_secret(name: str, override: str | None = None) -> str:
    """Resolve a secret from an explicit override, st.secrets, or environment/.env."""
    if override and override.strip():
        return override.strip()
    from_secrets = _read_streamlit_secret(name)
    if from_secrets:
        return from_secrets
    return os.getenv(name, "").strip()


def which_provider(groq_override: str | None = None) -> str:
    """Return active LLM provider name: 'Groq', 'DeepSeek', or 'none'."""
    if get_secret("GROQ_API_KEY", groq_override):
        return "Groq"
    if get_secret("DEEPSEEK_API_KEY"):
        return "DeepSeek"
    return "none"


def get_model(
    temperature: float = 0.0,
    max_tokens: int = 800,
    groq_override: str | None = None,
):
    """Build a chat model instance.

    Groq's openai/gpt-oss-120b counts reasoning tokens inside max_tokens,
    so we keep reasoning_effort='low' and add a +700 token buffer.
    """
    groq_key = get_secret("GROQ_API_KEY", groq_override)
    if groq_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=GROQ_MODEL,
            api_key=groq_key,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=6,
        )

    deepseek_key = get_secret("DEEPSEEK_API_KEY")
    if deepseek_key:
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=deepseek_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    raise RuntimeError(
        "No API key found. Add GROQ_API_KEY to .streamlit/secrets.toml, .env, "
        "or enter a key in the sidebar."
    )
