"""Tests for tradingagents.dataflows.ticker_validation."""

from __future__ import annotations

import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from tradingagents.dataflows.ticker_validation import (
    TickerNotFoundError,
    normalize_ticker,
    validate_ticker,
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


# ---------- validate_ticker: yfinance path (default) ----------

def _make_yf_ticker(history_rows: int):
    """Build a MagicMock matching yfinance.Ticker(...).history(...) shape."""
    mock_ticker = MagicMock()
    if history_rows == 0:
        mock_ticker.history.return_value = pd.DataFrame()
    else:
        mock_ticker.history.return_value = pd.DataFrame(
            {"Close": [100.0] * history_rows},
        )
    return mock_ticker


def test_validate_us_ticker_passes_and_does_not_consult_akshare():
    """Suffix-dispatch contract: tickers without .SH/.SS/.SZ/.HK skip the
    akshare probe entirely and only consult yfinance."""
    with patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf, \
         patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak_a, \
         patch("tradingagents.dataflows.ticker_validation.ak.stock_hk_hist") as mk_ak_hk:
        mk_yf.return_value = _make_yf_ticker(history_rows=5)
        assert validate_ticker("AAPL") == "AAPL"
        mk_ak_a.assert_not_called()
        mk_ak_hk.assert_not_called()


def test_validate_us_ticker_blocks_when_yfinance_returns_empty():
    with patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk:
        mk.return_value = _make_yf_ticker(history_rows=0)
        with pytest.raises(TickerNotFoundError) as exc:
            validate_ticker("BOGUS")
        assert exc.value.requested == "BOGUS"


def test_validate_yfinance_connectionerror_does_not_block():
    """Inconclusive ≠ block. Network errors give the benefit of the doubt."""
    # _make_yf_ticker can't express .side_effect, so construct manually.
    mock_ticker = MagicMock()
    mock_ticker.history.side_effect = ConnectionError("transient")
    with patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk:
        mk.return_value = mock_ticker
        # Should NOT raise — probe was inconclusive, allow through.
        assert validate_ticker("AAPL") == "AAPL"


def test_validate_ticker_block_preserves_requested_and_normalised_separately():
    """When the requested ticker has a non-canonical suffix, the error
    should carry BOTH the original (`requested`) and the normalised form."""
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk:
        mk_ak.return_value = pd.DataFrame()
        mk.return_value = _make_yf_ticker(history_rows=0)
        with pytest.raises(TickerNotFoundError) as exc:
            validate_ticker("000001.SHE")
        assert exc.value.requested == "000001.SHE"
        assert exc.value.normalised == "000001.SZ"


# ---------- validate_ticker: akshare A-share path (.SH / .SS / .SZ) ----------

def _make_akshare_hist(rows: int):
    if rows == 0:
        return pd.DataFrame()
    return pd.DataFrame(
        {"日期": ["2026-05-08"] * rows, "收盘": [10.0] * rows},
    )


def test_validate_sh_passes_when_akshare_returns_rows():
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=20)
        mk_yf.return_value = _make_yf_ticker(history_rows=20)
        assert validate_ticker("601988.SH") == "601988.SH"
        # Bare 6-digit code passed to akshare:
        assert mk_ak.call_args.kwargs.get("symbol") == "601988"


def test_validate_invalid_sh_blocks_when_both_probes_empty():
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=0)
        mk_yf.return_value = _make_yf_ticker(history_rows=0)
        with pytest.raises(TickerNotFoundError) as exc:
            validate_ticker("601986.SH")
        # Both probes appear in the diagnostic:
        names = [name for name, _ in exc.value.probes]
        assert any("akshare" in n for n in names)
        assert any("yfinance" in n for n in names)


def test_validate_sh_passes_when_only_yfinance_returns_rows():
    """New IPO not yet in akshare history but in yfinance — pass."""
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=0)
        mk_yf.return_value = _make_yf_ticker(history_rows=20)
        assert validate_ticker("601988.SH") == "601988.SH"


def test_validate_sse_normalises_then_validates_via_akshare():
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=20)
        mk_yf.return_value = _make_yf_ticker(history_rows=20)
        # User typed .SSE; canonical is .SH and that's what's returned.
        assert validate_ticker("601988.SSE") == "601988.SH"


def test_validate_akshare_connectionerror_falls_back_to_yfinance_only():
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.side_effect = ConnectionResetError("akshare flaky")
        mk_yf.return_value = _make_yf_ticker(history_rows=20)
        # akshare inconclusive, yfinance has rows → pass.
        assert validate_ticker("601988.SH") == "601988.SH"


def test_validate_both_probes_inconclusive_passes_through():
    """When both akshare AND yfinance error out (e.g. an upstream outage),
    validate_ticker passes the ticker through rather than false-positive
    blocking. Captures the 'inconclusive ≠ block' contract end-to-end."""
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.side_effect = ConnectionResetError("akshare flaky")
        mock_yf_ticker = MagicMock()
        mock_yf_ticker.history.side_effect = ConnectionError("yfinance flaky")
        mk_yf.return_value = mock_yf_ticker
        # Both probes inconclusive → no raise, ticker passes through.
        assert validate_ticker("601988.SH") == "601988.SH"


def test_validate_sz_uses_akshare():
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=20)
        mk_yf.return_value = _make_yf_ticker(history_rows=20)
        assert validate_ticker("000001.SZ") == "000001.SZ"
        assert mk_ak.call_args.kwargs.get("symbol") == "000001"


def test_validate_ss_uses_akshare():
    """.SS is the alternate spelling of .SH (Shanghai). Same dispatch."""
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_zh_a_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=20)
        mk_yf.return_value = _make_yf_ticker(history_rows=20)
        assert validate_ticker("601988.SS") == "601988.SS"
        assert mk_ak.call_args.kwargs.get("symbol") == "601988"


# ---------- validate_ticker: akshare HK path ----------

def test_validate_hk_passes_and_zero_pads_to_5_digits():
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_hk_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=20)
        mk_yf.return_value = _make_yf_ticker(history_rows=20)
        assert validate_ticker("700.HK") == "700.HK"
        assert mk_ak.call_args.kwargs.get("symbol") == "00700"


def test_validate_invalid_hk_blocks_when_both_probes_empty():
    with patch("tradingagents.dataflows.ticker_validation.ak.stock_hk_hist") as mk_ak, \
         patch("tradingagents.dataflows.ticker_validation.yf.Ticker") as mk_yf:
        mk_ak.return_value = _make_akshare_hist(rows=0)
        mk_yf.return_value = _make_yf_ticker(history_rows=0)
        with pytest.raises(TickerNotFoundError):
            validate_ticker("99999.HK")
