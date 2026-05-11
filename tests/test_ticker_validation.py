"""Tests for tradingagents.dataflows.ticker_validation."""

from __future__ import annotations

import pytest

from tradingagents.dataflows.ticker_validation import (
    TickerNotFoundError,
    normalize_ticker,
)


# ---------- normalize_ticker ----------

def test_normalize_sse_to_sh():
    assert normalize_ticker("601988.SSE") == "601988.SH"


def test_normalize_sha_to_sh():
    assert normalize_ticker("601988.SHA") == "601988.SH"


def test_normalize_she_to_sz():
    assert normalize_ticker("000001.SHE") == "000001.SZ"


def test_normalize_canonical_passes_through():
    assert normalize_ticker("601988.SH") == "601988.SH"
    assert normalize_ticker("700.HK") == "700.HK"
    assert normalize_ticker("AAPL") == "AAPL"


def test_normalize_uppercases_suffix():
    assert normalize_ticker("601988.sse") == "601988.SH"


def test_normalize_strips_whitespace():
    assert normalize_ticker(" 601988.SSE ") == "601988.SH"


# ---------- TickerNotFoundError str format ----------

def test_error_message_includes_requested_normalised_and_probes():
    err = TickerNotFoundError(
        requested="601986.SSE",
        normalised="601986.SH",
        probes=[("akshare A-share daily history", "0 rows"),
                ("yfinance Ticker.history(period='30d')", "0 rows")],
    )
    msg = str(err)
    assert "601986.SSE" in msg
    assert "601986.SH" in msg
    assert "akshare" in msg
    assert "yfinance" in msg
    assert "0 rows" in msg


# ---------- validate_ticker stub ----------

def test_validate_ticker_stub_raises_not_implemented():
    """Until Tasks 2-4 land the real probes, the stub explicitly signals
    'not yet implemented' rather than silently returning."""
    from tradingagents.dataflows.ticker_validation import validate_ticker

    with pytest.raises(NotImplementedError):
        validate_ticker("AAPL")
