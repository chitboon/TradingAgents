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
from typing import List, Tuple

import yfinance as yf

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
        logger.warning("yfinance probe errored for %s: %s", ticker, e)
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

    # Default path — yfinance for everything (US, no-suffix, unknown
    # suffix). Per-market akshare probes are layered on in subsequent
    # tasks for .SH/.SS/.SZ/.HK.
    yf_verdict = _probe_yfinance(normalised)
    probes.append(
        (f"yfinance Ticker.history(period='{_YF_PROBE_PERIOD}')", yf_verdict)
    )

    # Block only when every probe is authoritatively empty. Inconclusive
    # or non-empty verdicts pass.
    if all(v.is_empty for _, v in probes):
        raise TickerNotFoundError(
            requested=requested,
            normalised=normalised,
            probes=probes,
        )
    return normalised
