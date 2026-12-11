"""Application configuration.

All configuration is read from environment variables (and an optional ``.env``
file) using *pydantic-settings*. Settings are grouped by concern so each
component receives only the slice it needs, which keeps constructors small and
makes testing straightforward::

    settings = get_settings()
    settings.llm.model  # -> "gpt-6.1-terra"
    settings.pinecone.index_name

Every variable is documented in ``.env.example`` and ``docs/configuration.md``.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Annotated, Any

from pydantic import AliasChoices, Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_ENV_FILE_CONFIG = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    extra="ignore",
    case_sensitive=False,
)


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class LLMProvider(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class EmbeddingProvider(StrEnum):
    OPENAI = "openai"
    PINECONE = "pinecone"


class VectorStoreBackend(StrEnum):
    PINECONE = "pinecone"
    MEMORY = "memory"


class RoutingStrategy(StrEnum):
    LLM = "llm"
    DETERMINISTIC = "deterministic"


class LogFormat(StrEnum):
    TEXT = "text"
    JSON = "json"


# --------------------------------------------------------------------------- #
# Setting groups
# --------------------------------------------------------------------------- #
class AppSettings(BaseSettings):
    """General service settings."""

    model_config = SettingsConfigDict(env_prefix="APP_", **_ENV_FILE_CONFIG)

    name: str = "Finance Research Agent"
    env: Environment = Environment.DEVELOPMENT
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.TEXT
    api_key: SecretStr | None = Field(
        default=None,
        description="When set, every /api/v1 request must send it in the X-API-Key header.",
    )
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])
    report_store_max_items: int = Field(default=200, ge=1)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("log_level")
    @classmethod
    def _normalise_level(cls, value: str) -> str:
        return value.upper()


class LLMSettings(BaseSettings):
    """Chat model used by the supervisor and the agents."""

    model_config = SettingsConfigDict(env_prefix="LLM_", **_ENV_FILE_CONFIG)

    provider: LLMProvider = LLMProvider.OPENAI
    model: str | None = Field(
        default=None,
        description="Model name. Defaults to a sensible model for the selected provider.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Leave unset for reasoning models that only accept the default.",
    )
    max_tokens: int = Field(default=8192, ge=256)
    base_url: str | None = Field(
        default=None,
        description="Custom endpoint, e.g. an OpenAI-compatible gateway or proxy.",
    )
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0)

    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "LLM_OPENAI_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "LLM_ANTHROPIC_API_KEY"),
    )

    @property
    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return DEFAULT_CHAT_MODELS[self.provider]

    @property
    def is_configured(self) -> bool:
        key = self.openai_api_key if self.provider is LLMProvider.OPENAI else self.anthropic_api_key
        return key is not None and bool(key.get_secret_value())


class EmbeddingSettings(BaseSettings):
    """Embedding model used by the RAG pipeline."""

    model_config = SettingsConfigDict(env_prefix="EMBEDDING_", **_ENV_FILE_CONFIG)

    provider: EmbeddingProvider = EmbeddingProvider.OPENAI
    model: str | None = None
    dimensions: int | None = Field(default=None, ge=1)
    batch_size: int = Field(default=64, ge=1, le=2048)

    @property
    def resolved_model(self) -> str:
        return self.model or DEFAULT_EMBEDDING_MODELS[self.provider][0]

    @property
    def resolved_dimensions(self) -> int:
        if self.dimensions:
            return self.dimensions
        return DEFAULT_EMBEDDING_MODELS[self.provider][1]


class PineconeSettings(BaseSettings):
    """Pinecone vector database."""

    model_config = SettingsConfigDict(env_prefix="PINECONE_", **_ENV_FILE_CONFIG)

    api_key: SecretStr | None = None
    index_name: str = "finance-research"
    namespace: str = "default"
    cloud: str = "aws"
    region: str = "us-east-1"
    metric: str = "cosine"
    auto_create_index: bool = True

    @property
    def is_configured(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value())


class RAGSettings(BaseSettings):
    """Chunking, enrichment and retrieval behaviour."""

    model_config = SettingsConfigDict(env_prefix="RAG_", **_ENV_FILE_CONFIG)

    vector_store: VectorStoreBackend = VectorStoreBackend.PINECONE
    chunk_size: int = Field(default=1200, ge=200, le=8000)
    chunk_overlap: int = Field(default=200, ge=0)
    contextualize_chunks: bool = Field(
        default=True,
        description="Ask the LLM for a short situating context per chunk before embedding.",
    )
    contextualize_concurrency: int = Field(default=4, ge=1, le=32)
    top_k: int = Field(default=6, ge=1, le=50)
    fetch_k: int = Field(default=24, ge=1, le=200)
    min_score: float = Field(default=0.25, ge=-1.0, le=1.0)
    mmr_lambda: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="1.0 = pure relevance, lower values favour diversity.",
    )
    rerank_enabled: bool = False
    rerank_model: str = "bge-reranker-v2-m3"
    max_upload_mb: int = Field(default=25, ge=1, le=200)

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_smaller_than_chunk(cls, value: int, info: ValidationInfo) -> int:
        chunk_size = info.data.get("chunk_size", 1200)
        if value >= chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        return value


class TavilySettings(BaseSettings):
    """Tavily web research."""

    model_config = SettingsConfigDict(env_prefix="TAVILY_", **_ENV_FILE_CONFIG)

    api_key: SecretStr | None = None
    search_depth: str = "advanced"
    topic: str = "finance"
    max_results: int = Field(default=5, ge=1, le=20)
    max_queries: int = Field(default=4, ge=1, le=10)
    timeout_seconds: float = Field(default=30.0, gt=0)

    @property
    def is_configured(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value())


class AlphaVantageSettings(BaseSettings):
    """Alpha Vantage market data."""

    model_config = SettingsConfigDict(env_prefix="ALPHA_VANTAGE_", **_ENV_FILE_CONFIG)

    api_key: SecretStr | None = None
    base_url: str = "https://www.alphavantage.co/query"
    timeout_seconds: float = Field(default=20.0, gt=0)
    min_request_interval_seconds: float = Field(
        default=1.2,
        ge=0.0,
        description="Spacing between calls; the free tier allows ~5 requests per minute.",
    )
    cache_ttl_seconds: int = Field(default=900, ge=0)
    include_news_sentiment: bool = Field(
        default=False,
        description="Adds one NEWS_SENTIMENT call per ticker (counts against the quota).",
    )
    max_retries: int = Field(default=3, ge=0)

    @property
    def is_configured(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value())


class AgentSettings(BaseSettings):
    """LangGraph orchestration."""

    model_config = SettingsConfigDict(env_prefix="AGENT_", **_ENV_FILE_CONFIG)

    routing_strategy: RoutingStrategy = RoutingStrategy.LLM
    max_iterations: int = Field(default=8, ge=3, le=50)
    max_tickers: int = Field(default=5, ge=1, le=20)
    recursion_limit: int = Field(default=40, ge=10, le=200)


# --------------------------------------------------------------------------- #
# Defaults per provider
# --------------------------------------------------------------------------- #
DEFAULT_CHAT_MODELS: dict[LLMProvider, str] = {
    LLMProvider.OPENAI: "gpt-6.1-terra",
    LLMProvider.ANTHROPIC: "claude-sonnet-5-5",
}

#: provider -> (model, dimensions)
DEFAULT_EMBEDDING_MODELS: dict[EmbeddingProvider, tuple[str, int]] = {
    EmbeddingProvider.OPENAI: ("text-embedding-3-small", 1536),
    EmbeddingProvider.PINECONE: ("llama-text-embed-v2", 1024),
}


# --------------------------------------------------------------------------- #
# Root settings
# --------------------------------------------------------------------------- #
class Settings(BaseSettings):
    """Root settings object composed of the groups above."""

    model_config = SettingsConfigDict(**_ENV_FILE_CONFIG)

    app: AppSettings = Field(default_factory=AppSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    pinecone: PineconeSettings = Field(default_factory=PineconeSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    tavily: TavilySettings = Field(default_factory=TavilySettings)
    alpha_vantage: AlphaVantageSettings = Field(default_factory=AlphaVantageSettings)
    agents: AgentSettings = Field(default_factory=AgentSettings)

    def integration_status(self) -> dict[str, bool]:
        """Report which external integrations have credentials configured."""
        openai_key = self.llm.openai_api_key
        return {
            "llm": self.llm.is_configured,
            "embeddings": (
                self.pinecone.is_configured
                if self.embeddings.provider is EmbeddingProvider.PINECONE
                else openai_key is not None and bool(openai_key.get_secret_value())
            ),
            "vector_store": (
                self.rag.vector_store is VectorStoreBackend.MEMORY or self.pinecone.is_configured
            ),
            "tavily": self.tavily.is_configured,
            "alpha_vantage": self.alpha_vantage.is_configured,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
