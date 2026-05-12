"""Helpers for the `trade_consult` multi-provider orchestrator.

This module is pure-Python (no LLM dependencies) so it can be imported and
unit-tested without touching any provider SDK.
"""

PROVIDER_PROFILES: dict[str, dict[str, str]] = {
    "mimo": {
        "llm_provider": "mimo",
        "shallow_thinker": "mimo-v2.5",
        "deep_thinker": "mimo-v2.5-pro",
    },
    "deepseek": {
        "llm_provider": "deepseek",
        "shallow_thinker": "deepseek-v4-flash",
        "deep_thinker": "deepseek-v4-pro",
    },
    "kimi": {
        "llm_provider": "kimi",
        "shallow_thinker": "kimi-k2.5",
        "deep_thinker": "kimi-k2-thinking",
    },
}


def provider_profile(name: str) -> dict[str, str]:
    """Return the {llm_provider, shallow_thinker, deep_thinker} triple for a provider name."""
    name = name.lower()
    if name not in PROVIDER_PROFILES:
        raise ValueError(f"unknown provider: {name!r} (known: {sorted(PROVIDER_PROFILES)})")
    return dict(PROVIDER_PROFILES[name])


import re
from dataclasses import dataclass


RATINGS_SCALE = {
    "BUY": 2,
    "OVERWEIGHT": 1,
    "HOLD": 0,
    "UNDERWEIGHT": -1,
    "SELL": -2,
}

_RATING_ALIASES = {
    "ACCUMULATE": "OVERWEIGHT",
    "ADD": "OVERWEIGHT",
    "REDUCE": "UNDERWEIGHT",
    "TRIM": "UNDERWEIGHT",
}

_RATING_PATTERN = re.compile(
    r"\*{0,2}(?:Rating|Recommendation|Action|Final\s+(?:Rating|Trading\s+Decision))\s*[:\-]\s*(?:\*{0,2}\s*)*"
    r"(BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL|REDUCE|TRIM|ACCUMULATE|ADD)(?:\s*\*{0,2})*",
    re.IGNORECASE,
)

_UNCONFIRMED_CATALYST_PATTERN = re.compile(
    r"\b(rumor(?:ed|s)?|unconfirmed|alleged(?:ly)?|reportedly)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Verdict:
    """Parsed rating from a Portfolio Manager decision document."""
    rating: str  # one of RATINGS_SCALE keys, or "UNKNOWN"
    score: int | None
    has_unconfirmed_catalyst: bool


def parse_verdict(text: str) -> Verdict:
    """Extract the binding rating from a 5_portfolio/decision.md body."""
    match = _RATING_PATTERN.search(text)
    if not match:
        return Verdict(rating="UNKNOWN", score=None, has_unconfirmed_catalyst=False)

    raw = match.group(1).upper()
    rating = _RATING_ALIASES.get(raw, raw)
    score = RATINGS_SCALE.get(rating)

    has_catalyst = bool(_UNCONFIRMED_CATALYST_PATTERN.search(text))
    return Verdict(rating=rating, score=score, has_unconfirmed_catalyst=has_catalyst)
