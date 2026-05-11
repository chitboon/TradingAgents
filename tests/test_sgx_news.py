"""Tests for the SGX news vendor + auto-router .SI dispatch.

Pins:
  1. .SI tickers are accepted; non-.SI tickers fail explicitly.
  2. Items are filtered to those mentioning the ticker code or company
     name; ticker-specific items are surfaced first.
  3. When ticker-specific coverage is empty, the report still includes
     general SG market context (graceful degradation, not silent empty).
  4. Date-window filtering excludes items outside the requested range.
  5. RSS fetch failure produces a labelled error rather than an
     uncaught exception.
  6. The auto-router routes ``.SI`` -> sgx and US tickers -> yfinance.
"""

from unittest.mock import patch

import pytest

from tradingagents.dataflows import interface as iface
from tradingagents.dataflows import sgx_news as sgx
from tradingagents.dataflows.config import set_config


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path):
    set_config({
        "data_cache_dir": str(tmp_path),
        "data_vendors": {"news_data": "auto"},
        "tool_vendors": {},
    })
    sgx._NAME_CACHE.clear()
    yield


def _build_rss(items):
    """Synthesize a minimal RSS 2.0 feed from a list of (title, desc, pubdate, link)."""
    item_xml = []
    for title, desc, pub, link in items:
        item_xml.append(
            f"<item><title>{title}</title>"
            f"<description>{desc}</description>"
            f"<pubDate>{pub}</pubDate>"
            f"<link>{link}</link></item>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0"><channel>'
        + "".join(item_xml)
        + "</channel></rss>"
    ).encode("utf-8")


def test_rejects_non_si_ticker():
    """Non-.SI tickers must produce the bracketed skip-marker so the
    multi-vendor merge filter drops them silently (same contract as the
    other non-yfinance news vendors)."""
    out = sgx.get_news_sgx("AAPL", "2026-04-01", "2026-05-10")
    assert out.startswith("[SGX skip")
    assert "AAPL" in out
    assert ".SI" in out


def test_filters_by_ticker_and_pads_with_general():
    """A .SI ticker should pull items mentioning the code/name first, then
    add general SG market items so the analyst always has context."""
    rss = _build_rss([
        ("DBS posts record Q1 profit", "DBS Group reported...", "Fri, 09 May 2026 03:00:00 +0000", "https://bt/1"),
        ("Singapore inflation eases", "STI hovered as inflation...", "Fri, 09 May 2026 04:00:00 +0000", "https://bt/2"),
        ("D05 buyback announcement", "D05 Group launches buyback...", "Thu, 08 May 2026 09:00:00 +0000", "https://bt/3"),
        ("Asia tech selloff", "Asian tech stocks slid...", "Wed, 07 May 2026 09:00:00 +0000", "https://bt/4"),
    ])

    with patch("tradingagents.dataflows.sgx_news._fetch_feed", return_value=rss), \
         patch("tradingagents.dataflows.sgx_news._resolve_brand_names", return_value=["DBS"]):
        out = sgx.get_news_sgx("D05.SI", "2026-05-01", "2026-05-15")

    # Ticker-specific items first
    dbs_pos = out.find("DBS posts record Q1 profit")
    asia_pos = out.find("Asia tech selloff")
    code_pos = out.find("D05 buyback announcement")
    assert dbs_pos != -1 and asia_pos != -1 and code_pos != -1
    assert dbs_pos < asia_pos, "ticker-specific items must come before general"
    assert code_pos < asia_pos, "ticker-code matches must come before general"


def test_returns_general_context_when_no_ticker_match():
    """If nothing matches the ticker, we still return general SG market items."""
    rss = _build_rss([
        ("Asia markets close lower", "Regional shares fell...", "Fri, 09 May 2026 03:00:00 +0000", "https://bt/1"),
    ])
    with patch("tradingagents.dataflows.sgx_news._fetch_feed", return_value=rss), \
         patch("tradingagents.dataflows.sgx_news._resolve_brand_names", return_value=[]):
        out = sgx.get_news_sgx("Z74.SI", "2026-05-01", "2026-05-15")  # Singtel
    assert "Asia markets close lower" in out
    assert "general sg market context" in out.lower()


def test_filters_by_date_window():
    rss = _build_rss([
        ("In window", "x", "Fri, 09 May 2026 03:00:00 +0000", "https://bt/1"),
        ("Way before", "y", "Mon, 01 Jan 2024 03:00:00 +0000", "https://bt/2"),
        ("Way after", "z", "Mon, 01 Jan 2027 03:00:00 +0000", "https://bt/3"),
    ])
    with patch("tradingagents.dataflows.sgx_news._fetch_feed", return_value=rss), \
         patch("tradingagents.dataflows.sgx_news._resolve_brand_names", return_value=[]):
        out = sgx.get_news_sgx("D05.SI", "2026-05-01", "2026-05-15")
    assert "In window" in out
    assert "Way before" not in out
    assert "Way after" not in out


def test_fetch_failure_produces_labelled_error():
    with patch("tradingagents.dataflows.sgx_news._fetch_feed", side_effect=RuntimeError("boom")), \
         patch("tradingagents.dataflows.sgx_news._resolve_brand_names", return_value=[]):
        out = sgx.get_news_sgx("D05.SI", "2026-05-01", "2026-05-15")
    assert "fetch failed" in out.lower()
    assert "RuntimeError" in out or "boom" in out


class _FakeTicker:
    """Stand-in for yfinance.Ticker that returns a fixed ``info`` dict.

    Mocking ``yfinance.Ticker`` (rather than the SGX module's higher-level
    helper) lets tests pin behaviour around the brand-acronym vs longName
    distinction at the same boundary the live code relies on.
    """

    def __init__(self, info_dict):
        self._info = info_dict

    def __call__(self, _symbol):
        return self

    @property
    def info(self):
        return self._info


def test_uob_matches_brand_acronym():
    """U11.SI must match BT articles mentioning 'UOB' (yfinance shortName) —
    BT prose uses the brand abbreviation, never the full longName 'United
    Overseas Bank'. The first-word-of-longName heuristic only adds 'United'
    which doesn't appear in any UOB article."""
    rss = _build_rss([
        ("UOB Q1 profit beats expectations", "UOB Group reported Q1 profit up 12 per cent",
         "Fri, 09 May 2026 03:00:00 +0000", "https://bt/1"),
        ("Asia tech selloff continues", "Asian tech stocks slid on rate fears",
         "Fri, 09 May 2026 04:00:00 +0000", "https://bt/2"),
    ])
    fake = _FakeTicker({"shortName": "UOB", "longName": "United Overseas Bank Limited"})
    sgx._NAME_CACHE.clear()
    with patch("tradingagents.dataflows.sgx_news._fetch_feed", return_value=rss), \
         patch("yfinance.Ticker", fake):
        out = sgx.get_news_sgx("U11.SI", "2026-05-01", "2026-05-15")

    uob_pos = out.find("UOB Q1 profit beats expectations")
    asia_pos = out.find("Asia tech selloff continues")
    assert uob_pos != -1, "UOB article must appear in output"
    assert asia_pos != -1, "general-context item must appear in output"
    assert uob_pos < asia_pos, (
        "UOB article must rank before the general Asia item — i.e. it must "
        "be in the ticker-specific section. yfinance shortName 'UOB' is the "
        "needle BT articles actually use; longName 'United Overseas Bank' "
        "and its first word 'United' do not appear in any UOB article."
    )


def test_sia_does_not_substring_match_asia_or_russia():
    """The 3-letter brand acronym ``SIA`` (Singapore Airlines, C6L.SI) must
    not substring-match articles about ``Asia`` or ``Russia``. BT's
    feed routinely surfaces Asia-Pacific market context — without word-
    boundary matching, every such item is falsely promoted to ticker-
    specific."""
    rss = _build_rss([
        ("Asia tech selloff continues", "Asian tech stocks slid on rate fears",
         "Fri, 09 May 2026 03:00:00 +0000", "https://bt/1"),
        ("Russia oil flows disrupted", "Russian crude exports fell sharply",
         "Fri, 09 May 2026 04:00:00 +0000", "https://bt/2"),
        ("SIA Q1 profit beats forecasts", "Singapore Airlines reported Q1 net profit up 15%",
         "Fri, 09 May 2026 02:00:00 +0000", "https://bt/3"),
    ])
    fake = _FakeTicker({"shortName": "SIA", "longName": "Singapore Airlines Limited"})
    sgx._NAME_CACHE.clear()
    with patch("tradingagents.dataflows.sgx_news._fetch_feed", return_value=rss), \
         patch("yfinance.Ticker", fake):
        out = sgx.get_news_sgx("C6L.SI", "2026-05-01", "2026-05-15")

    sia_pos = out.find("SIA Q1 profit beats forecasts")
    asia_pos = out.find("Asia tech selloff")
    russia_pos = out.find("Russia oil flows disrupted")
    assert sia_pos != -1
    assert asia_pos != -1
    assert russia_pos != -1
    assert sia_pos < asia_pos, (
        "SIA-specific article must rank before Asia general item — without "
        "word-boundary matching, 'SIA' substring-matches 'Asia' and falsely "
        "promotes every Asia-flavoured headline to ticker-specific"
    )
    assert sia_pos < russia_pos, (
        "SIA-specific article must rank before Russia general item — "
        "'SIA' substring-matches 'Russia' (...sia)"
    )


def test_singtel_does_not_overmatch_singapore():
    """Z74.SI's longName starts with 'Singapore' — that single word must not
    be used as a ticker-specific needle, otherwise nearly every BT article
    about Singapore inflation / STI / property gets falsely promoted to
    ticker-specific."""
    rss = _build_rss([
        ("Singapore inflation eases to 2%", "STI hovered as inflation eased to a 3-year low",
         "Fri, 09 May 2026 04:00:00 +0000", "https://bt/1"),
        ("Singtel reports Q1 results", "Singtel Group's Q1 net profit rose 8 per cent",
         "Fri, 09 May 2026 02:00:00 +0000", "https://bt/2"),
    ])
    fake = _FakeTicker({"shortName": "Singtel",
                        "longName": "Singapore Telecommunications Limited"})
    sgx._NAME_CACHE.clear()
    with patch("tradingagents.dataflows.sgx_news._fetch_feed", return_value=rss), \
         patch("yfinance.Ticker", fake):
        out = sgx.get_news_sgx("Z74.SI", "2026-05-01", "2026-05-15")

    singtel_pos = out.find("Singtel reports Q1 results")
    inflation_pos = out.find("Singapore inflation eases")
    assert singtel_pos != -1, "Singtel article must appear in output"
    assert inflation_pos != -1, "Singapore-inflation general item must also appear"
    assert singtel_pos < inflation_pos, (
        "Singtel-specific article must rank before the Singapore-inflation "
        "general item. Using the longName first word 'Singapore' as a needle "
        "would falsely promote every Singapore-flavoured headline to ticker-"
        "specific. yfinance shortName 'Singtel' is the only safe brand needle."
    )


def test_auto_routes_si_to_sgx():
    assert iface._resolve_auto_vendor("get_news", ("D05.SI", "2026-05-01", "2026-05-10")) == "sgx"
    assert iface._resolve_auto_vendor("get_news", ("Z74.SI", "2026-05-01", "2026-05-10")) == "sgx"


def test_auto_routes_unchanged_for_other_suffixes():
    """Adding SGX must not regress the existing HK / SH / SZ / US routing."""
    assert iface._resolve_auto_vendor("get_news", ("0700.HK", "2026-05-01", "2026-05-10")) == "eastmoney"
    assert iface._resolve_auto_vendor("get_news", ("600519.SS", "2026-05-01", "2026-05-10")) == "eastmoney"
    assert iface._resolve_auto_vendor("get_news", ("AAPL", "2026-05-01", "2026-05-10")) == "yfinance"


def test_route_to_vendor_with_auto_calls_sgx_for_si():
    """End-to-end: when news_data='auto' and ticker is .SI, the sgx vendor is invoked."""
    rss = _build_rss([
        ("SG news", "x", "Fri, 09 May 2026 03:00:00 +0000", "https://bt/1"),
    ])
    with patch("tradingagents.dataflows.sgx_news._fetch_feed", return_value=rss), \
         patch("tradingagents.dataflows.sgx_news._resolve_brand_names", return_value=[]):
        out = iface.route_to_vendor("get_news", "D05.SI", "2026-05-01", "2026-05-10")
    assert "SG news" in out
