"""Pre-flight ticker validation.

Aborts `trade_scout` / `trade_review` runs against non-existent or
mistyped tickers BEFORE the LLM graph executes. Without this, an
invalid ticker (e.g. ``601986.SS``) silently runs the full
analyst → debate → risk → portfolio cycle on empty data, burning ~2
minutes of LLM tokens to produce a "no data found" report.

Design: see ``docs/superpowers/specs/2026-05-11-ticker-preflight-
validation-design.md``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Tuple

import yfinance as yf

# Make `ak` importable at module level so test patches work even when
# the real call uses a lazy import inside the probe. akshare is
# optional at runtime — users who only analyse non-CN tickers don't
# need it installed.
try:  # pragma: no cover — test-time symbol availability
    import akshare as ak  # module-level so tests can patch ak.stock_zh_a_hist
except ImportError:
    ak = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


# Reasonable variants users paste from Bloomberg / Reuters / Yahoo.
# Maps non-canonical suffix -> canonical form used by the auto-router.
_SUFFIX_NORMALISATION = {
    "SSE": "SH",  # Shanghai (Bloomberg / Reuters style)
    "SHA": "SH",  # Shanghai (Yahoo Finance variant)
    "SHE": "SZ",  # Shenzhen (Reuters style)
}

@dataclass(frozen=True)
class _Verdict:
    """A probe's outcome. ``is_empty`` drives the blocking decision;
    ``label`` is the human-readable string that ends up in the error
    message. Keeping the two concerns separate avoids the trap where
    two probes happen to share the same label and the gate silently
    over- or under-blocks."""

    label: str
    is_empty: bool = False

    def __str__(self) -> str:
        return self.label


_EMPTY = _Verdict("0 rows", is_empty=True)
_INCONCLUSIVE = _Verdict("inconclusive (probe error)")

# yfinance probe window. Long enough to span a typical CN/HK
# trading-holiday cluster; short enough to be cheap.
_YF_PROBE_PERIOD = "30d"

# akshare daily-history window (in calendar days). Same rationale as
# the yfinance probe — long enough to clear holiday clusters, short
# enough to be cheap.
_AK_PROBE_DAYS = 30

# Exchange suffixes that map to A-share markets covered by akshare.
_AKSHARE_ASHARE_SUFFIXES = {"SH", "SS", "SZ"}


class TickerNotFoundError(ValueError):
    """Raised when a ticker doesn't resolve to any known data source.

    Carries structured diagnostic data so the CLI can format a useful
    message (which probes were tried, what each returned).
    """

    def __init__(
        self,
        requested: str,
        normalised: str,
        probes: List[Tuple[str, "_Verdict"]],
    ):
        self.requested = requested
        self.normalised = normalised
        self.probes = probes
        super().__init__(self._format())

    def _format(self) -> str:
        lines = [f"Ticker '{self.requested}' not found."]
        if self.normalised != self.requested:
            lines.append(f"  Normalised to: {self.normalised}")
        lines.append("  Probed:")
        for name, verdict in self.probes:
            lines.append(f"    {name} → {verdict}")
        lines.append(
            "  The ticker may be delisted, mistyped, or use an "
            "unrecognised suffix."
        )
        lines.append("  Aborting before LLM run.")
        return "\n".join(lines)


def normalize_ticker(ticker: str) -> str:
    """Apply suffix normalisation table; idempotent for canonical forms.

    ``"601988.SSE"`` → ``"601988.SH"``. Whitespace stripped, suffix
    upper-cased. Unknown suffixes pass through unchanged — the
    validation probe will catch them.
    """
    cleaned = (ticker or "").strip().upper()
    if "." not in cleaned:
        return cleaned
    code, suffix = cleaned.rsplit(".", 1)
    canonical = _SUFFIX_NORMALISATION.get(suffix, suffix)
    return f"{code}.{canonical}"


def _probe_yfinance(ticker: str) -> _Verdict:
    """Return ``_EMPTY`` if Yahoo recognises nothing, ``_INCONCLUSIVE``
    if the probe itself errored, else a descriptive non-empty verdict."""
    try:
        df = yf.Ticker(ticker).history(period=_YF_PROBE_PERIOD)
    except Exception as e:  # network, parse, anything
        # DEBUG, not WARNING: the inconclusive verdict already surfaces
        # in TickerNotFoundError._format() when validation actually
        # blocks. A loud warning here misleads users into thinking the
        # run failed when another probe carried validation.
        logger.debug("yfinance probe errored for %s: %s", ticker, e)
        return _INCONCLUSIVE
    if df is None or len(df) == 0:
        return _EMPTY
    return _Verdict(f"{len(df)} rows")


def _probe_akshare_ashare(code: str) -> _Verdict:
    """Probe ``ak.stock_zh_a_hist`` for an A-share daily history.

    ``code`` is the bare 6-digit symbol (no exchange suffix).
    """
    if ak is None:
        return _INCONCLUSIVE
    end = date.today()
    start = end - timedelta(days=_AK_PROBE_DAYS)
    try:
        df = ak.stock_zh_a_hist(
            symbol=code,
            period="daily",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            adjust="",
        )
    except Exception as e:
        logger.debug("akshare A-share probe errored for %s: %s", code, e)
        return _INCONCLUSIVE
    if df is None or len(df) == 0:
        return _EMPTY
    return _Verdict(f"{len(df)} rows")


def _probe_akshare_hk(code: str) -> _Verdict:
    """Probe ``ak.stock_hk_hist`` for an HK daily history.

    ``code`` should already be 5-digit zero-padded (HK akshare convention).
    """
    if ak is None:
        return _INCONCLUSIVE
    end = date.today()
    start = end - timedelta(days=_AK_PROBE_DAYS)
    try:
        df = ak.stock_hk_hist(
            symbol=code,
            period="daily",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            adjust="",
        )
    except Exception as e:
        logger.debug("akshare HK probe errored for %s: %s", code, e)
        return _INCONCLUSIVE
    if df is None or len(df) == 0:
        return _EMPTY
    return _Verdict(f"{len(df)} rows")


def validate_ticker(ticker: str) -> str:
    """Validate ``ticker`` exists in at least one data source.

    Returns the normalised ticker on success. Raises ``TickerNotFoundError``
    when *all* relevant probes report an authoritative empty result.
    Probe errors (network, schema drift) are treated as inconclusive
    and never block — the analysts will degrade gracefully if data
    later turns out to be missing.
    """
    requested = ticker
    normalised = normalize_ticker(ticker)
    probes: List[Tuple[str, _Verdict]] = []

    suffix = normalised.rsplit(".", 1)[1] if "." in normalised else ""

    # Per-market probes are layered first; yfinance always last as the
    # universal fallback. AND-logic across all probes — a single
    # non-empty (or inconclusive) verdict is enough to pass.
    if suffix in _AKSHARE_ASHARE_SUFFIXES:
        code = normalised.rsplit(".", 1)[0]
        probes.append(
            ("akshare A-share daily history", _probe_akshare_ashare(code))
        )
    elif suffix == "HK":
        code = normalised.rsplit(".", 1)[0].zfill(5)
        probes.append(
            ("akshare HK daily history", _probe_akshare_hk(code))
        )

    yf_verdict = _probe_yfinance(normalised)
    probes.append(
        (f"yfinance Ticker.history(period='{_YF_PROBE_PERIOD}')", yf_verdict)
    )

    if all(v.is_empty for _, v in probes):
        raise TickerNotFoundError(
            requested=requested,
            normalised=normalised,
            probes=probes,
        )
    return normalised
