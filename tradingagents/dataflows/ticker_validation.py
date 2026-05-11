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
from typing import List, Tuple

logger = logging.getLogger(__name__)


# Reasonable variants users paste from Bloomberg / Reuters / Yahoo.
# Maps non-canonical suffix -> canonical form used by the auto-router.
_SUFFIX_NORMALISATION = {
    "SSE": "SH",  # Shanghai (Bloomberg / Reuters style)
    "SHA": "SH",  # Shanghai (Yahoo Finance variant)
    "SHE": "SZ",  # Shenzhen (Reuters style)
}


class TickerNotFoundError(ValueError):
    """Raised when a ticker doesn't resolve to any known data source.

    Carries structured diagnostic data so the CLI can format a useful
    message (which probes were tried, what each returned).
    """

    def __init__(
        self,
        requested: str,
        normalised: str,
        probes: List[Tuple[str, str]],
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


def validate_ticker(ticker: str) -> str:
    """Stub — implemented in Task 2+."""
    raise NotImplementedError("validate_ticker implemented in subsequent tasks")
