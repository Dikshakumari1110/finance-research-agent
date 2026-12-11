"""Configuration, LLM factory, structured output and schema validation."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from finance_agent.config import (
    EmbeddingProvider,
    EmbeddingSettings,
    LLMProvider,
    LLMSettings,
    PineconeSettings,
    RAGSettings,
    Settings,
)
from finance_agent.exceptions import ConfigurationError, LLMResponseError
from finance_agent.llm.factory import create_chat_model, create_embeddings
from finance_agent.llm.structured import invoke_structured
from finance_agent.schemas.common import normalize_ticker
from finance_agent.schemas.research import ResearchPlan, ResearchRequest
from tests.fakes import ScriptedChatModel


class TestSettings:
    def test_reads_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("APP_CORS_ORIGINS", "https://a.com, https://b.com")
        monkeypatch.setenv("RAG_VECTOR_STORE", "memory")
        settings = Settings()
        assert settings.llm.provider is LLMProvider.ANTHROPIC
        assert settings.llm.resolved_model == "claude-sonnet-5-5"
        assert settings.llm.is_configured
        assert settings.app.cors_origins == ["https://a.com", "https://b.com"]
        assert settings.integration_status()["vector_store"] is True

    def test_reads_dotenv_file(self, tmp_path: object) -> None:
        from pathlib import Path

        Path(".env").write_text("TAVILY_API_KEY=tvly-from-file\nAGENT_MAX_TICKERS=3\n")
        settings = Settings()
        assert settings.tavily.is_configured
        assert settings.agents.max_tickers == 3

    def test_defaults(self) -> None:
        settings = Settings()
        assert settings.llm.resolved_model == "gpt-6.1-terra"
        assert settings.embeddings.resolved_dimensions == 1536
        assert EmbeddingSettings(provider=EmbeddingProvider.PINECONE).resolved_dimensions == 1024
        assert not settings.llm.is_configured
        assert settings.integration_status() == {
            "llm": False,
            "embeddings": False,
            "vector_store": False,
            "tavily": False,
            "alpha_vantage": False,
        }

    def test_overlap_must_be_smaller_than_chunk(self) -> None:
        with pytest.raises(ValidationError, match="RAG_CHUNK_OVERLAP"):
            RAGSettings(chunk_size=500, chunk_overlap=500)


class TestFactory:
    def test_missing_key_raises(self) -> None:
        with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
            create_chat_model(LLMSettings())

    def test_openai_model(self) -> None:
        model = create_chat_model(LLMSettings(openai_api_key="sk-test", temperature=0.2))
        assert model.model_name == "gpt-6.1-terra"  # type: ignore[attr-defined]
        assert model.temperature == 0.2  # type: ignore[attr-defined]

    def test_anthropic_model(self) -> None:
        model = create_chat_model(
            LLMSettings(provider="anthropic", anthropic_api_key="sk-ant", model="claude-haiku-5-5")
        )
        assert model.model == "claude-haiku-5-5"  # type: ignore[attr-defined]

    def test_openai_embeddings(self) -> None:
        embeddings = create_embeddings(
            EmbeddingSettings(), LLMSettings(openai_api_key="sk-test"), PineconeSettings()
        )
        assert embeddings.model == "text-embedding-3-small"  # type: ignore[attr-defined]

    def test_embeddings_require_keys(self) -> None:
        with pytest.raises(ConfigurationError):
            create_embeddings(EmbeddingSettings(), LLMSettings(), PineconeSettings())
        with pytest.raises(ConfigurationError):
            create_embeddings(
                EmbeddingSettings(provider="pinecone"), LLMSettings(), PineconeSettings()
            )


class Answer(BaseModel):
    value: int


class TestInvokeStructured:
    async def test_returns_instance(self) -> None:
        llm = ScriptedChatModel(structured={Answer: Answer(value=3)})
        result = await invoke_structured(
            llm, Answer, system_prompt="s", user_prompt="u", operation="test"
        )
        assert result == Answer(value=3)

    async def test_dict_output_is_validated(self) -> None:
        llm = ScriptedChatModel(structured={Answer: lambda _: {"value": 7}})
        result = await invoke_structured(
            llm, Answer, system_prompt="s", user_prompt="u", operation="test"
        )
        assert result.value == 7

    async def test_invalid_output(self) -> None:
        llm = ScriptedChatModel(structured={Answer: lambda _: {"value": "not a number"}})
        with pytest.raises(LLMResponseError, match="did not match"):
            await invoke_structured(
                llm, Answer, system_prompt="s", user_prompt="u", operation="test"
            )

    async def test_provider_errors_are_wrapped(self) -> None:
        llm = ScriptedChatModel(structured={Answer: RuntimeError("timeout")})
        with pytest.raises(LLMResponseError, match="timeout"):
            await invoke_structured(
                llm, Answer, system_prompt="s", user_prompt="u", operation="test"
            )


class TestSchemas:
    @pytest.mark.parametrize(
        ("raw", "expected"), [("aapl", "AAPL"), ("$msft", "MSFT"), ("brk.b", "BRK.B")]
    )
    def test_normalize_ticker(self, raw: str, expected: str) -> None:
        assert normalize_ticker(raw) == expected

    @pytest.mark.parametrize("raw", ["", "123", "TOO-LONG-TICKER", "A B"])
    def test_invalid_tickers(self, raw: str) -> None:
        with pytest.raises(ValueError, match="not a valid ticker"):
            normalize_ticker(raw)

    def test_plan_drops_invalid_llm_tickers(self) -> None:
        plan = ResearchPlan(objective="x", tickers=["nvda", "NVDA", "not valid", "$amd"])
        assert plan.tickers == ["NVDA", "AMD"]

    def test_request_normalises_tickers(self) -> None:
        request = ResearchRequest(query="Compare these", tickers=["msft", "MSFT", "aapl"])
        assert request.tickers == ["MSFT", "AAPL"]
        with pytest.raises(ValidationError):
            ResearchRequest(query="Compare these", tickers=["???"])
