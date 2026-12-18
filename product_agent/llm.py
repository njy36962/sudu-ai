"""LLM provider factory supporting Groq (default), Gemini, and OpenRouter."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel


def create_chat_model(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiate a configured LangChain chat model from environment settings."""
    load_dotenv()
    selected_provider = (provider or os.getenv("LLM_PROVIDER") or "groq").strip().lower()

    if selected_provider == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in environment or .env.")
        return ChatGroq(
            model=model or os.getenv("LLM_MODEL") or "qwen/qwen3.8-27b",
            api_key=api_key,
            temperature=temperature,
        )

    if selected_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is not set in environment or .env.")
        return ChatGoogleGenerativeAI(
            model=model or os.getenv("LLM_MODEL") or "gemini-2.5-flash",
            google_api_key=api_key,
            temperature=temperature,
        )

    if selected_provider == "openrouter":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in environment or .env.")
        return ChatOpenAI(
            model=model or os.getenv("LLM_MODEL") or "openrouter/free",
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER '{selected_provider}'. Use groq, gemini, or openrouter.")
