"""SGX news data source for Singapore-listed counters (.SI suffix).

The default yfinance pipeline gives sparse SGX coverage outside the three
banks (DBS, OCBC, UOB) and the megacap telcos. SGX's own announcement
API at ``api.sgx.com/announcements`` is auth-walled (401), so we lean on
**Business Times** (Singapore Press Holdings) — their public RSS feed
``businesstimes.com.sg/rss/companies-markets`` is free, well-formatted
RSS 2.0, and covers SG-listed companies plus Asia-Pacific market context.

Strategy per ticker:
1. Fetch the BT companies-markets RSS feed.
2. Resolve the ticker to a company name via yfinance (one cached call).
3. Filter items by ticker code OR company-name mention.
4. If ticker-specific hits are thin, pad with the most recent broader
   companies-markets items so the analyst still sees Singapore market
   context.
5. Date-window filter, then format as Markdown.

Stdlib XML parser only — no new dependency for RSS handling.
"""

from __future__ import annotations

import logging
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import List, Optional

logger = logging.getLogger(__name__)


# Free, public RSS feeds covering SG-listed companies and Asia-Pacific markets.
# We pull from the companies-markets stream (most ticker-relevant) plus the
# broader top-stories feed so we have enough material to filter through.
_BT_FEEDS = [
    "https://www.businesstimes.com.sg/rss/companies-markets",
    "https://www.businesstimes.com.sg/rss/top-stories",
]

# Cache resolved (ticker -> brand-name list) within a single Python process.
# yfinance's Ticker.info is a network call; analysing the same ticker twice
# in one run shouldn't pay it twice. The cached value is a list because
# BT prose may use either a brand acronym (UOB, SIA, Singtel) or a formal
# name, and we want to match on either — yfinance exposes both via
# shortName + longName.
_NAME_CACHE: dict[str, List[str]] = {}


# Suffixes stripped iteratively so ``DBS Group Holdings Ltd`` becomes
# ``DBS`` (catches Singapore corporate naming patterns).
_CORPORATE_TAIL_SUFFIXES = (
    " Limited",
    " Ltd.",
    " Ltd",
    " Holdings",
    " Group",
    " Corporation",
    " Corp.",
    " Corp",
)


# Single-word names that, on their own, would over-match in BT prose
# (e.g. "Singapore" appears in nearly every SG-market headline). Names
# containing one of these as their entire content are dropped from the
# needle list. Multi-word phrases that include these tokens (e.g.
# "Singapore Airlines") are kept — those are specific enough.
_GENERIC_BRAND_TOKENS = frozenset({
    "singapore",
    "united",
    "asia",
    "asian",
    "bank",
    "group",
    "holdings",
    "limited",
    "ltd",
    "corp",
    "corporation",
})


def _strip_corporate_tails(name: str) -> str:
    """Iteratively strip ``Ltd``, ``Group``, ``Holdings`` etc. so layered
    suffixes (``DBS Group Holdings Ltd``) collapse to the brand stem
    (``DBS``)."""
    name = name.strip()
    changed = True
    while changed:
        changed = False
        for tail in _CORPORATE_TAIL_SUFFIXES:
            if name.endswith(tail):
                name = name[: -len(tail)].strip()
                changed = True
                break
    return name


def _resolve_brand_names(ticker: str) -> List[str]:
    """Best-effort ticker -> brand-name list for matching BT articles.

    Returns a list because yfinance exposes BOTH a media-friendly
    ``shortName`` (UOB, Singtel, SIA — what BT actually writes) and a
    formal ``longName`` (United Overseas Bank Limited — what regulatory
    filings use). We need to match either, so we keep both.

    Generic single-word names (``Singapore``, ``United``, ``Asia``)
    are filtered out — on their own they over-match nearly every BT
    headline. Multi-word phrases containing those tokens are kept.

    Lazy yfinance import; failures degrade silently to an empty list
    so the caller still has the ticker code to match on.
    """
    if ticker in _NAME_CACHE:
        return _NAME_CACHE[ticker]

    names: List[str] = []

    def _add(candidate: str) -> None:
        """Add a candidate brand needle if it's distinguishing enough."""
        candidate = candidate.strip(" ,.")
        if len(candidate) < 3:
            return  # too short — would over-match
        if " " not in candidate and candidate.lower() in _GENERIC_BRAND_TOKENS:
            return  # single generic word like "Singapore"
        if candidate not in names:
            names.append(candidate)

    try:
        from .stockstats_utils import normalize_ticker_for_yfinance
        import yfinance as yf  # noqa: WPS433 — local import is intentional
        info = yf.Ticker(normalize_ticker_for_yfinance(ticker)).info or {}
        for raw in (info.get("shortName"), info.get("longName")):
            if not isinstance(raw, str):
                continue
            cleaned = _strip_corporate_tails(raw)
            if not cleaned:
                continue
            _add(cleaned)
            # Also add the first word — catches the brand stem when the
            # full name carries a category suffix that BT doesn't always
            # repeat. ``OCBC Bank`` → ``OCBC``, ``Keppel DC Reit`` →
            # ``Keppel``. The generic-stopword filter inside ``_add``
            # rejects ``Singapore`` / ``United`` / ``Asia`` so we don't
            # over-match on those.
            first_word = cleaned.split()[0] if cleaned.split() else ""
            if first_word:
                _add(first_word)
    except Exception as e:  # pragma: no cover — only fires on yfinance failure
        logger.debug("yfinance brand lookup failed for %s: %s", ticker, e)

    _NAME_CACHE[ticker] = names
    return names


def _parse_pubdate(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        return parsedate_to_datetime(raw).replace(tzinfo=None)
    except (TypeError, ValueError):
        return None


def _parse_rss(xml_bytes: bytes) -> List[dict]:
    """Minimal RSS 2.0 parser using stdlib. Returns a list of item dicts."""
    items: List[dict] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        logger.warning("BT RSS parse failed: %s", e)
        return items

    # RSS 2.0: <rss><channel><item>...</item></channel></rss>
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        description = (item.findtext("description") or "").strip()
        pub_raw = item.findtext("pubDate")
        items.append({
            "title": title,
            "link": link,
            "description": description,
            "pub_date": _parse_pubdate(pub_raw),
        })
    return items


def _fetch_feed(url: str, timeout: float = 10.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (TradingAgents)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _matches_ticker(item: dict, needles: List[str]) -> bool:
    """Word-boundary match against the article title + description.

    Plain substring matching is unsafe for short brand acronyms: ``SIA``
    would substring-match ``Asia`` and ``Russia``; ``UOB`` would not
    happen to collide but a future 3-letter brand might. ``\\b…\\b``
    enforces token boundaries while still letting multi-word phrases
    (``Singapore Airlines``) match cleanly.
    """
    haystack = f"{item['title']} {item['description']}".lower()
    for n in needles:
        if not n:
            continue
        pattern = r"\b" + re.escape(n.lower()) + r"\b"
        if re.search(pattern, haystack):
            return True
    return False


def get_news_sgx(
    ticker: str,
    start_date: str,
    end_date: str,
) -> str:
    """Fetch SGX-relevant news for a Singapore ticker.

    Args mirror :func:`get_news_yfinance` so this is a drop-in replacement
    for the auto-router. Returns a Markdown-formatted summary with
    ticker-specific items first, then broader SG market context. On any
    error returns a labelled marker so the analyst sees the issue rather
    than a silent empty report.
    """
    if not ticker or not ticker.upper().endswith(".SI"):
        return f"[SGX skip — {ticker} has no .SI suffix]"

    code = ticker.split(".")[0].upper()  # e.g. "D05"
    brand_names = _resolve_brand_names(ticker)
    needles = [code, *brand_names]

    # Date window
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, second=59)
    except ValueError:
        start_dt = end_dt = None

    # Pull every feed; tolerate per-feed failures.
    all_items: List[dict] = []
    fetch_errors = []
    seen_links = set()
    for url in _BT_FEEDS:
        try:
            data = _fetch_feed(url)
        except Exception as e:
            fetch_errors.append(f"{url}: {type(e).__name__}: {e}")
            continue
        for item in _parse_rss(data):
            if item["link"] in seen_links or not item["title"]:
                continue
            seen_links.add(item["link"])
            all_items.append(item)

    if not all_items:
        msg = "[SGX/BusinessTimes fetch failed"
        if fetch_errors:
            msg += f": {fetch_errors[0]}"
        return msg + "]"

    # Date filter (keep items with no parseable date — they tend to be recent).
    if start_dt and end_dt:
        all_items = [
            i for i in all_items
            if i["pub_date"] is None or (start_dt <= i["pub_date"] <= end_dt)
        ]

    # Sort newest-first.
    all_items.sort(key=lambda i: i["pub_date"] or datetime.min, reverse=True)

    ticker_specific = [i for i in all_items if _matches_ticker(i, needles)]
    general = [i for i in all_items if not _matches_ticker(i, needles)]

    # Up to 10 ticker-specific; pad with general SG-market items to reach 12.
    selected = ticker_specific[:10]
    if len(selected) < 12:
        selected += general[: 12 - len(selected)]

    if not selected:
        return (
            f"No SGX/BusinessTimes news for {ticker} between "
            f"{start_date} and {end_date}."
        )

    name_for_header = brand_names[0] if brand_names else code
    header_lines = [
        f"## {ticker} — SGX news from Business Times, {start_date} to {end_date}",
        f"*Issuer: {name_for_header}. Source: businesstimes.com.sg "
        f"(SGX Net is auth-walled; BT covers SG-listed companies + Asia-Pacific markets).*",
    ]
    if ticker_specific:
        header_lines.append(
            f"*Ticker-specific items: {len(ticker_specific[:10])}; "
            f"plus general SG market context.*"
        )
    else:
        header_lines.append(
            f"*No ticker-specific BT coverage in window — showing general "
            f"SG market context only.*"
        )

    blocks = []
    for item in selected:
        block = f"### {item['title']}"
        if item["pub_date"]:
            block += f"  \n*Published: {item['pub_date'].strftime('%Y-%m-%d %H:%M')}*"
        if item["description"]:
            # BT descriptions are short plain-text blurbs; safe to inline.
            block += f"\n{item['description']}"
        if item["link"]:
            block += f"\nLink: {item['link']}"
        blocks.append(block)

    return "\n".join(header_lines) + "\n\n" + "\n\n".join(blocks)
