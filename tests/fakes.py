"""Deterministic test doubles for every external dependency.

The whole system - including the LangGraph workflow and the HTTP API - runs
offline against these fakes, so the test suite needs no API keys or network.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict, Field

from finance_agent.exceptions import RateLimitError, SymbolNotFoundError
from finance_agent.integrations.alpha_vantage import sentiment_label
from finance_agent.integrations.tavily import SearchHit
from finance_agent.schemas.common import Sentiment
from finance_agent.schemas.market import Fundamentals, Headline, NewsSentiment, PricePoint
from finance_agent.schemas.report import CompanyAnalysis, ReportNarrative
from finance_agent.schemas.research import (
    KeyFinding,
    ReportType,
    ResearchFindings,
    ResearchPlan,
    RoutingDecision,
)

# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
ScriptedValue = BaseModel | Exception | Callable[[list[BaseMessage]], BaseModel]


class ScriptedChatModel(BaseChatModel):
    """A chat model whose structured outputs are scripted per schema.

    ``structured`` maps a Pydantic schema to an instance, a callable producing
    one, or an exception to raise. Plain ``invoke`` calls return ``text``.
    Every call is recorded in ``calls`` (schema name or ``"text"``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    structured: dict[type, Any] = Field(default_factory=dict)
    text: str = "This chunk comes from the document and discusses its main topic."
    calls: list[str] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append("text")
        self.prompts.append(str(messages[-1].content))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.text))])

    def with_structured_output(
        self, schema: Any, *, include_raw: bool = False, **kwargs: Any
    ) -> Any:
        def respond(messages: list[BaseMessage]) -> Any:
            self.calls.append(schema.__name__)
            self.prompts.append("\n".join(str(message.content) for message in messages))
            if schema not in self.structured:
                raise LookupError(f"No scripted response for {schema.__name__}")
            value = self.structured[schema]
            if isinstance(value, Exception):
                raise value
            if callable(value) and not isinstance(value, BaseModel):
                return value(messages)
            return value

        return RunnableLambda(respond)

    def count(self, schema_name: str) -> int:
        return self.calls.count(schema_name)


def default_plan(tickers: Sequence[str] = ("ACME", "INIT")) -> ResearchPlan:
    companies = {"ACME": "Acme Corporation", "INIT": "Initech Inc."}
    return ResearchPlan(
        objective="Compare the two companies on growth, valuation and risk.",
        tickers=list(tickers),
        companies=[companies.get(t, t) for t in tickers],
        report_type=ReportType.COMPARISON if len(tickers) > 1 else ReportType.SINGLE_COMPANY,
        research_questions=[
            "Acme Corporation latest earnings and guidance",
            "Initech Inc. competitive position and risks",
        ],
        needs_market_data=True,
        needs_web_research=True,
        needs_knowledge_base=True,
    )


def default_findings() -> ResearchFindings:
    return ResearchFindings(
        summary="Acme grew revenue strongly [W1] while Initech faces margin pressure [W2].",
        key_findings=[
            KeyFinding(statement="Acme raised full-year guidance.", source_ids=["W1"]),
            KeyFinding(statement="Acme's internal notes flag supply risk.", source_ids=["K1"]),
        ],
        sentiment=Sentiment.MIXED,
        catalysts=["New product cycle"],
        risks=["Supply-chain concentration"],
        information_gaps=["Segment-level margins"],
    )


def default_narrative(tickers: Sequence[str] = ("ACME", "INIT")) -> ReportNarrative:
    return ReportNarrative(
        title="Acme vs Initech: growth leader against a value laggard",
        executive_summary=(
            "Acme shows stronger momentum and raised guidance [W1][M1], while Initech trades "
            "at a discount amid margin pressure [W2]."
        ),
        key_takeaways=["Acme leads on growth [M1]", "Initech is cheaper on P/E [M1]"],
        company_analyses=[
            CompanyAnalysis(
                ticker=ticker,
                headline=f"{ticker} thesis",
                analysis=f"{ticker} analysis paragraph citing evidence [M1].",
                strengths=["Strong balance sheet [K1]"],
                concerns=["Valuation risk"],
            )
            for ticker in tickers
        ],
        market_context="Sector demand remains healthy [W1].",
        risks=["Supply-chain concentration at the controller supplier [K3]"],
        outlook="Balanced outlook; watch the next earnings release.",
        cited_source_ids=["W1", "W2", "K1", "K3", "M1"],
    )


def scripted_llm(**overrides: ScriptedValue) -> ScriptedChatModel:
    """A model scripted with sensible defaults for the whole workflow."""
    responses: dict[type, Any] = {
        ResearchPlan: default_plan(),
        RoutingDecision: RoutingDecision(
            next_agent="researcher", rationale="Gather qualitative context first."
        ),
        ResearchFindings: default_findings(),
        ReportNarrative: default_narrative(),
    }
    for name, value in overrides.items():
        schema = {
            "plan": ResearchPlan,
            "routing": RoutingDecision,
            "findings": ResearchFindings,
            "narrative": ReportNarrative,
        }[name]
        responses[schema] = value
    return ScriptedChatModel(structured=responses)


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"[a-z0-9]+")


class KeywordEmbeddings(Embeddings):
    """Hashing-trick bag-of-words embeddings.

    Texts that share words get a higher cosine similarity, which makes
    retrieval tests meaningful without a real embedding model.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in _TOKEN.findall(text.lower()):
            if len(token) < 3:
                continue
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)


# --------------------------------------------------------------------------- #
# Web search
# --------------------------------------------------------------------------- #
class FakeSearchClient:
    """Returns two query-specific hits plus one hit shared by every query."""

    def __init__(self, *, fail_on: Sequence[str] = ()) -> None:
        self.queries: list[str] = []
        self.fail_on = list(fail_on)
        self.closed = False

    async def search(self, query: str, *, max_results: int | None = None) -> list[SearchHit]:
        self.queries.append(query)
        if any(fragment in query for fragment in self.fail_on):
            raise RateLimitError("Tavily usage limit exceeded", provider="tavily")
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:40]
        hits = [
            SearchHit(
                title=f"Analysis: {query}",
                url=f"https://news.example.com/{slug}",
                content=f"Detailed coverage of {query}. Revenue grew 12% year over year.",
                score=0.9,
                published_date="2026-12-01",
            ),
            SearchHit(
                title=f"Opinion: {query}",
                url=f"https://blog.example.com/{slug}",
                content=f"Commentary on {query} with a cautious tone.",
                score=0.6,
            ),
            SearchHit(
                title="Sector outlook 2027",
                url="https://research.example.com/sector-outlook/",
                content="Industry demand is expected to stay healthy into 2027.",
                score=0.75,
            ),
        ]
        return hits[: max_results or len(hits)]

    async def aclose(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------- #
# Market data
# --------------------------------------------------------------------------- #
def synthetic_series(
    *, start_price: float = 100.0, drift: float = 0.002, days: int = 100, end: date | None = None
) -> list[PricePoint]:
    """Deterministic daily bars: an exponential trend with a gentle oscillation."""
    current = end or date(2026, 12, 9)
    sessions: list[date] = []
    while len(sessions) < days:
        if current.weekday() < 5:
            sessions.append(current)
        current -= timedelta(days=1)
    sessions.reverse()

    points: list[PricePoint] = []
    for index, day in enumerate(sessions):
        close = start_price * (1 + drift) ** index * (1 + 0.02 * math.sin(index / 4))
        points.append(
            PricePoint(
                day=day,
                open=round(close * 0.995, 4),
                high=round(close * 1.01, 4),
                low=round(close * 0.99, 4),
                close=round(close, 4),
                volume=1_000_000 + index * 1000,
            )
        )
    return points


_PROFILES: dict[str, dict[str, Any]] = {
    "ACME": {
        "name": "Acme Corporation",
        "sector": "Technology",
        "start": 100.0,
        "drift": 0.003,
        "pe": 32.5,
    },
    "INIT": {
        "name": "Initech Inc.",
        "sector": "Technology",
        "start": 50.0,
        "drift": -0.001,
        "pe": 14.2,
    },
}


class FakeMarketDataProvider:
    """Synthetic Alpha Vantage replacement for the fictional tickers ACME and INIT."""

    def __init__(
        self,
        *,
        rate_limited: bool = False,
        overview_unavailable: Sequence[str] = (),
    ) -> None:
        self.rate_limited = rate_limited
        self.overview_unavailable = set(overview_unavailable)
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    def _profile(self, symbol: str) -> dict[str, Any]:
        if self.rate_limited:
            raise RateLimitError("Alpha Vantage rate limit reached", provider="alpha_vantage")
        if symbol not in _PROFILES:
            raise SymbolNotFoundError(f"Unknown symbol {symbol}")
        return _PROFILES[symbol]

    async def get_daily_series(self, symbol: str) -> list[PricePoint]:
        self.calls.append(("daily", symbol))
        profile = self._profile(symbol)
        return synthetic_series(start_price=profile["start"], drift=profile["drift"])

    async def get_company_overview(self, symbol: str) -> Fundamentals:
        self.calls.append(("overview", symbol))
        profile = self._profile(symbol)
        if symbol in self.overview_unavailable:
            raise SymbolNotFoundError(f"No overview for {symbol}")
        return Fundamentals(
            symbol=symbol,
            name=profile["name"],
            sector=profile["sector"],
            industry="Software",
            currency="USD",
            market_capitalization=250_000_000_000 if symbol == "ACME" else 12_000_000_000,
            pe_ratio=profile["pe"],
            forward_pe=profile["pe"] * 0.85,
            peg_ratio=1.4,
            profit_margin=0.24,
            operating_margin=0.3,
            return_on_equity=0.35,
            revenue_ttm=80_000_000_000,
            quarterly_revenue_growth_yoy=0.12 if symbol == "ACME" else -0.03,
            beta=1.1,
            week_52_high=profile["start"] * 1.6,
            week_52_low=profile["start"] * 0.8,
        )

    async def get_news_sentiment(self, symbol: str, *, limit: int = 50) -> NewsSentiment:
        self.calls.append(("news", symbol))
        self._profile(symbol)
        return NewsSentiment(
            article_count=3,
            average_score=0.21,
            label=sentiment_label(0.21),
            headlines=[Headline(title=f"{symbol} beats estimates", url="https://example.com/n1")],
        )

    async def aclose(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
ACME_NOTE = """\
# Acme Corporation - FY2026 Internal Research Note

This note is a fictional sample used for testing.

## Business Overview

Acme Corporation designs industrial robotics software. Subscription revenue now
represents 70% of total revenue, up from 55% two years ago.

## Risk Factors

The company depends on a single contract manufacturer for its robot controllers.
A disruption at that supplier would delay shipments for at least two quarters.
Supply-chain concentration is the most significant operational risk.

## Liquidity and Capital Resources

Acme holds 12 billion dollars in cash and has no long-term debt. Management plans
to fund a 3 billion dollar share repurchase programme over the next year.
"""


def make_pdf(pages: Sequence[str]) -> bytes:
    """Build a minimal, valid PDF with one line of Helvetica text per page."""
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for index, text in enumerate(pages):
        content_id = page_ids[index] + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )

    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(output)
