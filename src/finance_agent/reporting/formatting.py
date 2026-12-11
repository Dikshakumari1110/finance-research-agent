"""Number formatting shared by the report template and the LLM prompts."""

from __future__ import annotations

PLACEHOLDER = "—"


def fmt_number(value: float | None, digits: int = 2) -> str:
    return PLACEHOLDER if value is None else f"{value:,.{digits}f}"


def fmt_price(value: float | None, currency: str | None = None) -> str:
    if value is None:
        return PLACEHOLDER
    symbol = "$" if currency in (None, "USD") else ""
    suffix = f" {currency}" if currency and currency != "USD" else ""
    return f"{symbol}{value:,.2f}{suffix}"


def fmt_pct(value: float | None, digits: int = 1, *, signed: bool = True) -> str:
    """Format a value already expressed in percent (``12.3`` -> ``+12.3%``)."""
    if value is None:
        return PLACEHOLDER
    return f"{value:+.{digits}f}%" if signed else f"{value:.{digits}f}%"


def fmt_ratio_pct(value: float | None, digits: int = 1, *, signed: bool = False) -> str:
    """Format a fraction as a percentage (``0.123`` -> ``12.3%``)."""
    return PLACEHOLDER if value is None else fmt_pct(value * 100, digits, signed=signed)


def fmt_large(value: float | None, currency: str | None = "USD") -> str:
    """Human readable magnitudes: ``1.23T``, ``456.7B``, ``89.0M``."""
    if value is None:
        return PLACEHOLDER
    prefix = "$" if currency in (None, "USD") else ""
    magnitude = abs(value)
    for threshold, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if magnitude >= threshold:
            return f"{prefix}{value / threshold:,.2f}{unit}"
    return f"{prefix}{value:,.0f}"


def fmt_volume(value: float | None) -> str:
    return PLACEHOLDER if value is None else fmt_large(value, currency="")
