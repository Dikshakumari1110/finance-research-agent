"""Shared primitives used across schemas."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator

_TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{0,9}([.\-][A-Z0-9]{1,4})?$")


class AgentName(StrEnum):
    """Nodes of the LangGraph workflow."""

    SUPERVISOR = "supervisor"
    RESEARCHER = "researcher"
    DATA_ANALYST = "data_analyst"
    SYNTHESIZER = "synthesizer"
    FINISH = "finish"


class Sentiment(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    MIXED = "mixed"


def utc_now() -> datetime:
    """Timezone-aware ``datetime.now`` in UTC."""
    return datetime.now(tz=UTC)


def normalize_ticker(value: str) -> str:
    """Upper-case, strip a leading ``$`` and validate a ticker symbol.

    >>> normalize_ticker("$brk.b")
    'BRK.B'
    """
    symbol = value.strip().lstrip("$").upper()
    if not _TICKER_PATTERN.fullmatch(symbol):
        raise ValueError(f"'{value}' is not a valid ticker symbol")
    return symbol


def is_valid_ticker(value: str) -> bool:
    try:
        normalize_ticker(value)
    except ValueError:
        return False
    return True


Ticker = Annotated[str, AfterValidator(normalize_ticker)]
"""A ticker symbol, normalised to upper case on validation."""
