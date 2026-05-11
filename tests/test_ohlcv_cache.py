"""Regression tests for the OHLCV cache in tradingagents.dataflows.stockstats_utils.

Previously the cache filename embedded today's date, so a fresh 5-year history was
re-downloaded every calendar day. These tests pin the new behavior: one CSV per
symbol, reused whenever it already covers ``curr_date``.
"""

import os
from unittest.mock import patch

import pandas as pd
import pytest

from tradingagents.dataflows import stockstats_utils
from tradingagents.dataflows.config import set_config


def _fake_yf_frame(start: str, end: str) -> pd.DataFrame:
    # Daily frequency keeps the cached max-date deterministic across the test
    # matrix; business-day frequency would exclude weekends and turn the
    # cache-hit check into a calendar puzzle.
    dates = pd.date_range(start=start, end=end, freq="D")
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.5,
            "Volume": 1_000_000,
        }
    ).set_index("Date")


@pytest.fixture()
def isolated_cache(tmp_path, monkeypatch):
    set_config({"data_cache_dir": str(tmp_path)})
    yield tmp_path


def test_cache_hit_reused_across_days(isolated_cache):
    """Same curr_date on two different wall-clock days reuses the cache file."""
    call_count = {"n": 0}

    def fake_download(symbol, start, end, **kwargs):
        call_count["n"] += 1
        return _fake_yf_frame(start, end).reset_index().set_index("Date")

    with patch("tradingagents.dataflows.stockstats_utils.yf.download", side_effect=fake_download):
        # First run on "today" = 2026-05-10
        with patch("pandas.Timestamp.today", return_value=pd.Timestamp("2026-05-10")):
            stockstats_utils.load_ohlcv("AAPL", "2026-05-10")

        # Second run a day later — must NOT trigger a new download.
        with patch("pandas.Timestamp.today", return_value=pd.Timestamp("2026-05-11")):
            stockstats_utils.load_ohlcv("AAPL", "2026-05-10")

    assert call_count["n"] == 1, "Cache should be reused; old code refetched daily."


def test_cache_filename_does_not_embed_today(isolated_cache):
    """Cache filename should be stable per symbol (no date in the name)."""
    def fake_download(symbol, start, end, **kwargs):
        return _fake_yf_frame(start, end).reset_index().set_index("Date")

    with patch("tradingagents.dataflows.stockstats_utils.yf.download", side_effect=fake_download):
        with patch("pandas.Timestamp.today", return_value=pd.Timestamp("2026-05-10")):
            stockstats_utils.load_ohlcv("AAPL", "2026-05-10")

    files = os.listdir(isolated_cache)
    assert files == ["AAPL-YFin-data.csv"], (
        f"Expected stable filename, got {files}"
    )


def test_cache_refetches_when_curr_date_exceeds_cached_range(isolated_cache):
    """If curr_date is past the cached max date, refetch."""
    call_count = {"n": 0}

    def fake_download(symbol, start, end, **kwargs):
        call_count["n"] += 1
        return _fake_yf_frame(start, end).reset_index().set_index("Date")

    with patch("tradingagents.dataflows.stockstats_utils.yf.download", side_effect=fake_download):
        # Initial fetch for an older date — cached data ends ~2024-01-15
        with patch("pandas.Timestamp.today", return_value=pd.Timestamp("2024-01-15")):
            stockstats_utils.load_ohlcv("AAPL", "2024-01-15")

        # Two years later — cache no longer covers curr_date, must refetch.
        with patch("pandas.Timestamp.today", return_value=pd.Timestamp("2026-05-10")):
            stockstats_utils.load_ohlcv("AAPL", "2026-05-10")

    assert call_count["n"] == 2


def test_filter_prevents_look_ahead(isolated_cache):
    """Look-ahead protection: rows after curr_date are dropped from the result."""
    def fake_download(symbol, start, end, **kwargs):
        return _fake_yf_frame(start, end).reset_index().set_index("Date")

    with patch("tradingagents.dataflows.stockstats_utils.yf.download", side_effect=fake_download):
        with patch("pandas.Timestamp.today", return_value=pd.Timestamp("2026-05-10")):
            df = stockstats_utils.load_ohlcv("AAPL", "2024-06-15")

    assert df["Date"].max() <= pd.Timestamp("2024-06-15")
