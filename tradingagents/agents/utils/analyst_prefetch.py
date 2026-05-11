"""Deterministic data prefetch for the analyst phase.

The analysts used to run a ReAct tool loop (LLM picks tools, tools fetch
data, LLM picks more tools, ... eventually summarises). Each round-trip is
an extra LLM call. The tool sets are static — Market always wants OHLCV +
indicators, Fundamentals always wants the four financial statements, etc.
So instead we fetch all needed data deterministically in this module, hand
it to the analyst as plain context, and let the analyst write the report
in a single LLM call.

Each prefetch function returns a Markdown-formatted string ready to drop
into a prompt. Tool failures are caught and surfaced as ``[label: error]``
markers so the LLM can still produce a useful partial report.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Tuple

from tradingagents.agents.utils.agent_utils import (
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_global_news,
    get_income_statement,
    get_indicators,
    get_insider_transactions,
    get_news,
    get_stock_data,
)


# Non-redundant indicator coverage:
# - 50 / 200 SMA: short and long trend
# - MACD: momentum (signal + histogram derive from this and add no fetches)
# - RSI: overbought / oversold
# - Bollinger upper + lower: volatility envelope
# - ATR: realised volatility for stop sizing
DEFAULT_INDICATORS = [
    "close_50_sma",
    "close_200_sma",
    "macd",
    "rsi",
    "boll_ub",
    "boll_lb",
    "atr",
]


def _safe_invoke(tool: Any, args: dict, label: str) -> str:
    """Invoke a LangChain ``@tool``; on any failure return a labelled marker
    instead of raising, so the analyst can still produce a partial report."""
    try:
        return str(tool.invoke(args))
    except Exception as e:  # pragma: no cover — exercised only on real fetch failure
        return f"[{label} fetch failed: {type(e).__name__}: {e}]"


def _date_window(curr_date: str, look_back_days: int) -> Tuple[str, str]:
    end = datetime.strptime(curr_date, "%Y-%m-%d").date()
    start = end - timedelta(days=look_back_days)
    return start.isoformat(), end.isoformat()


def prefetch_market(ticker: str, curr_date: str) -> str:
    start, end = _date_window(curr_date, 30)
    stock = _safe_invoke(
        get_stock_data,
        {"symbol": ticker, "start_date": start, "end_date": end},
        "stock data",
    )
    indicators = _safe_invoke(
        get_indicators,
        {
            "symbol": ticker,
            "indicator": ",".join(DEFAULT_INDICATORS),
            "curr_date": curr_date,
            "look_back_days": 30,
        },
        "indicators",
    )
    return (
        f"## OHLCV (last 30 days)\n{stock}\n\n"
        f"## Technical indicators ({', '.join(DEFAULT_INDICATORS)})\n{indicators}"
    )


def prefetch_social(ticker: str, curr_date: str) -> str:
    start, end = _date_window(curr_date, 7)
    news = _safe_invoke(
        get_news,
        {"ticker": ticker, "start_date": start, "end_date": end},
        "company news",
    )
    return f"## Company news + social discussion (past week)\n{news}"


def prefetch_news(ticker: str, curr_date: str) -> str:
    start, end = _date_window(curr_date, 7)
    company = _safe_invoke(
        get_news,
        {"ticker": ticker, "start_date": start, "end_date": end},
        "company news",
    )
    macro = _safe_invoke(
        get_global_news,
        {"curr_date": curr_date, "look_back_days": 7, "limit": 10},
        "global news",
    )
    insider = _safe_invoke(
        get_insider_transactions,
        {"ticker": ticker},
        "insider transactions",
    )
    return (
        f"## Company-specific news (past week)\n{company}\n\n"
        f"## Global / macroeconomic news\n{macro}\n\n"
        f"## Insider transactions\n{insider}"
    )


def prefetch_fundamentals(ticker: str, curr_date: str) -> str:
    overview = _safe_invoke(
        get_fundamentals,
        {"ticker": ticker, "curr_date": curr_date},
        "fundamentals",
    )
    bs = _safe_invoke(
        get_balance_sheet,
        {"ticker": ticker, "freq": "quarterly", "curr_date": curr_date},
        "balance sheet",
    )
    cf = _safe_invoke(
        get_cashflow,
        {"ticker": ticker, "freq": "quarterly", "curr_date": curr_date},
        "cash flow",
    )
    inc = _safe_invoke(
        get_income_statement,
        {"ticker": ticker, "freq": "quarterly", "curr_date": curr_date},
        "income statement",
    )
    return (
        f"## Company overview\n{overview}\n\n"
        f"## Balance sheet (quarterly)\n{bs}\n\n"
        f"## Cash flow statement (quarterly)\n{cf}\n\n"
        f"## Income statement (quarterly)\n{inc}"
    )


def extract_text(content: Any) -> str:
    """Best-effort string extraction from an LLM response.

    Anthropic returns structured content blocks; OpenAI returns a string.
    We unify both so analysts always store a plain-text report.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content) if content is not None else ""
