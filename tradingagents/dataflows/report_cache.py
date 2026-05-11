"""On-disk cache for finished analyst reports.

Avoids re-running an analyst's LLM tool loop when an identical
``(ticker, trade_date, report_key)`` triple has already produced a
report. The cache is opt-out via ``analyst_report_cache_enabled = False``
in config (or the ``--no-analyst-cache`` CLI flag).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from .utils import safe_ticker_component

logger = logging.getLogger(__name__)

# All four analyst report fields. Anything outside this set is rejected so
# we never accidentally cache a debate / risk / final-decision artifact —
# those depend on the analyst reports and must be regenerated.
CACHEABLE_REPORT_KEYS = frozenset({
    "market_report",
    "sentiment_report",
    "news_report",
    "fundamentals_report",
})


def _cache_path(cache_dir: str, ticker: str, trade_date: str, report_key: str) -> str:
    safe_ticker = safe_ticker_component(ticker)
    safe_date = str(trade_date).replace("/", "-").replace("\\", "-")
    return os.path.join(
        cache_dir, "analyst_reports", f"{safe_ticker}_{safe_date}_{report_key}.md"
    )


def get_cached_report(
    cache_dir: str, ticker: str, trade_date: str, report_key: str
) -> Optional[str]:
    if report_key not in CACHEABLE_REPORT_KEYS:
        return None
    path = _cache_path(cache_dir, ticker, trade_date, report_key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        return content if content.strip() else None
    except OSError as e:
        logger.warning("Could not read analyst cache %s: %s", path, e)
        return None


def set_cached_report(
    cache_dir: str, ticker: str, trade_date: str, report_key: str, content: str
) -> None:
    if report_key not in CACHEABLE_REPORT_KEYS:
        return
    if not content or not content.strip():
        return
    path = _cache_path(cache_dir, ticker, trade_date, report_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        logger.warning("Could not write analyst cache %s: %s", path, e)


def clear_analyst_cache(cache_dir: str, ticker: Optional[str] = None) -> int:
    """Delete cached analyst reports. Returns count removed.

    If ``ticker`` is None, removes everything under ``analyst_reports``;
    otherwise only files matching that ticker prefix.
    """
    base = os.path.join(cache_dir, "analyst_reports")
    if not os.path.isdir(base):
        return 0
    removed = 0
    prefix = (safe_ticker_component(ticker) + "_") if ticker else None
    for name in os.listdir(base):
        if prefix is not None and not name.startswith(prefix):
            continue
        try:
            os.remove(os.path.join(base, name))
            removed += 1
        except OSError:
            pass
    return removed
