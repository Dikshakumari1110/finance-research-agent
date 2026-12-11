"""Factories for chat models and embedding models.

The rest of the code base depends only on LangChain's abstract interfaces
(:class:`~langchain_core.language_models.BaseChatModel` and
:class:`~langchain_core.embeddings.Embeddings`), so switching providers is a
configuration change rather than a code change.
"""

from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from finance_agent.config import (
    EmbeddingProvider,
    EmbeddingSettings,
    LLMProvider,
    LLMSettings,
    PineconeSettings,
)
from finance_agent.exceptions import ConfigurationError
from finance_agent.logging_config import get_logger

logger = get_logger(__name__)


def create_chat_model(settings: LLMSettings) -> BaseChatModel:
    """Instantiate the configured chat model.

    Raises:
        ConfigurationError: if the provider's API key is missing or the optional
            provider package is not installed.
    """
    if not settings.is_configured:
        env_var = (
            "OPENAI_API_KEY" if settings.provider is LLMProvider.OPENAI else "ANTHROPIC_API_KEY"
        )
        raise ConfigurationError(
            f"LLM provider '{settings.provider.value}' selected but {env_var} is not set."
        )

    common: dict[str, Any] = {
        "model": settings.resolved_model,
        "max_retries": settings.max_retries,
        "timeout": settings.timeout_seconds,
        "max_tokens": settings.max_tokens,
    }
    if settings.temperature is not None:
        common["temperature"] = settings.temperature
    if settings.base_url:
        common["base_url"] = settings.base_url

    if settings.provider is LLMProvider.OPENAI:
        from langchain_openai import ChatOpenAI

        assert settings.openai_api_key is not None  # guaranteed by is_configured
        model: BaseChatModel = ChatOpenAI(api_key=settings.openai_api_key, **common)
    else:
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ConfigurationError(
                "LLM_PROVIDER=anthropic requires the optional extra: "
                "pip install 'finance-research-agent[anthropic]'"
            ) from exc
        assert settings.anthropic_api_key is not None
        model = ChatAnthropic(api_key=settings.anthropic_api_key, **common)

    logger.info(
        "Chat model ready", extra={"provider": settings.provider.value, "model": common["model"]}
    )
    return model


def create_embeddings(
    settings: EmbeddingSettings,
    llm_settings: LLMSettings,
    pinecone_settings: PineconeSettings,
) -> Embeddings:
    """Instantiate the configured embedding model."""
    if settings.provider is EmbeddingProvider.OPENAI:
        api_key = llm_settings.openai_api_key
        if api_key is None or not api_key.get_secret_value():
            raise ConfigurationError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY.")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.resolved_model,
            dimensions=settings.dimensions,  # None keeps the model's native size
            openai_api_key=api_key,
            chunk_size=settings.batch_size,
        )

    if not pinecone_settings.is_configured:
        raise ConfigurationError("EMBEDDING_PROVIDER=pinecone requires PINECONE_API_KEY.")
    from finance_agent.rag.embeddings import PineconeInferenceEmbeddings

    assert pinecone_settings.api_key is not None
    return PineconeInferenceEmbeddings(
        api_key=pinecone_settings.api_key.get_secret_value(),
        model=settings.resolved_model,
        dimensions=settings.dimensions,
        batch_size=min(settings.batch_size, 96),
    )
