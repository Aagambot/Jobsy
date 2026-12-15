"""Configurable LangChain chat model factory supporting Gemini, OpenAI, and Anthropic."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from jobsy.config import Settings, get_settings


class LLMConfigurationError(RuntimeError):
    """Raised when the configured LLM provider lacks credentials or is unsupported."""


def build_chat_model(
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain chat model pinned for a pipeline node."""
    cfg = settings or get_settings()
    chosen_provider = (provider or cfg.llm_provider).strip().lower()
    chosen_model = model or cfg.llm_model
    chosen_temp = cfg.llm_temperature if temperature is None else temperature

    if chosen_provider == "gemini":
        if not cfg.google_api_key:
            raise LLMConfigurationError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=cfg.google_api_key,
            temperature=chosen_temp,
        )

    if chosen_provider == "openai":
        if not cfg.openai_api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=chosen_model,
            api_key=cfg.openai_api_key,
            temperature=chosen_temp,
        )

    if chosen_provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise LLMConfigurationError(
                "ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic."
            )
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=chosen_model,
            api_key=cfg.anthropic_api_key,
            temperature=chosen_temp,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER={chosen_provider!r}. "
        "Expected 'gemini', 'openai', or 'anthropic'."
    )
