"""Helpers for the `trade_consult` multi-provider orchestrator.

This module is pure-Python (no LLM dependencies) so it can be imported and
unit-tested without touching any provider SDK.
"""

import re
from dataclasses import dataclass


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
    r"\*{0,2}(?:Rating|Recommendation|Action|Final\s+(?:Rating|Trading\s+Decision))\*{0,2}\s*[:\-]\s*(?:\*{0,2}\s*)*"
    r"(BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL|REDUCE|TRIM|ACCUMULATE|ADD)(?:\s*\*{0,2})*",
    re.IGNORECASE,
)

_RATING_PROSE_PATTERN = re.compile(
    r"\b(?:final\s+(?:trading\s+)?decision\s+is|recommendation\s+is)"
    r"\s+(?:a\s+|the\s+)?(?:clear\s+|firm\s+|strong\s+)?"
    r"\*{0,2}(BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL|REDUCE|TRIM|ACCUMULATE|ADD)\*{0,2}\b",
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
    # Word-presence signal only ("rumored", "unconfirmed", etc.). Does not
    # distinguish present-tense unconfirmed catalysts from prose discussing
    # historically-rumored events. Downstream consumers should treat this
    # as a flag to look closer, not as a definitive judgement.
    has_unconfirmed_catalyst: bool


def parse_verdict(text: str) -> Verdict:
    """Extract the binding rating from a 5_portfolio/decision.md body."""
    match = _RATING_PATTERN.search(text) or _RATING_PROSE_PATTERN.search(text)
    if not match:
        return Verdict(rating="UNKNOWN", score=None, has_unconfirmed_catalyst=False)

    raw = match.group(1).upper()
    rating = _RATING_ALIASES.get(raw, raw)
    score = RATINGS_SCALE.get(rating)

    has_catalyst = bool(_UNCONFIRMED_CATALYST_PATTERN.search(text))
    return Verdict(rating=rating, score=score, has_unconfirmed_catalyst=has_catalyst)


@dataclass(frozen=True)
class Disagreement:
    """Classification of the gap between two verdicts."""
    kind: str  # "AGREE" | "ADJACENT" | "INVERTED" | "UNKNOWN"
    distance: int | None  # absolute score diff, or None if either side unknown
    suggests_synthesis: bool


def classify_disagreement(primary: Verdict, secondary: Verdict) -> Disagreement:
    """Compare two Portfolio Manager verdicts and decide whether Claude synthesis is worth the user's time."""
    if primary.score is None or secondary.score is None:
        return Disagreement(kind="UNKNOWN", distance=None, suggests_synthesis=True)

    distance = abs(primary.score - secondary.score)
    if distance == 0:
        kind = "AGREE"
    elif distance == 1:
        kind = "ADJACENT"
    else:
        kind = "INVERTED"

    catalyst_flag = primary.has_unconfirmed_catalyst or secondary.has_unconfirmed_catalyst
    suggests_synthesis = (kind == "INVERTED") or catalyst_flag
    return Disagreement(kind=kind, distance=distance, suggests_synthesis=suggests_synthesis)


def decide_secondary(primary: Verdict, second_opinion: str) -> bool:
    """Conservation policy. Decides whether to fire the secondary provider.

    second_opinion is one of:
      - "no":   never run secondary
      - "yes":  always run secondary
      - "auto": run only when primary verdict is non-Hold (or unparseable)
    """
    if second_opinion == "no":
        return False
    if second_opinion == "yes":
        return True
    if second_opinion == "auto":
        return primary.rating != "HOLD"
    raise ValueError(f"second_opinion must be 'no'/'yes'/'auto', got {second_opinion!r}")


def format_summary(
    ticker: str,
    analysis_date: str,
    primary_provider: str,
    primary_verdict: Verdict,
    primary_dir: str,
    secondary_provider: str | None,
    secondary_verdict: Verdict | None,
    secondary_dir: str | None,
    disagreement: Disagreement | None,
    *,
    skipped_reason: str | None = None,
) -> str:
    """Markdown summary block printed at the end of a consult run."""
    lines = [
        f"# Consult summary: {ticker} ({analysis_date})",
        "",
        f"**{primary_provider}** verdict: **{primary_verdict.rating}**",
        f"  report: `{primary_dir}`",
    ]

    if secondary_verdict is None:
        reason = skipped_reason or "conservation policy"
        lines += [
            "",
            f"_second opinion skipped ({reason})_",
        ]
        return "\n".join(lines)

    lines += [
        "",
        f"**{secondary_provider}** verdict: **{secondary_verdict.rating}**",
        f"  report: `{secondary_dir}`",
        "",
        f"Disagreement: **{disagreement.kind}**"
        + (f" (distance={disagreement.distance})" if disagreement.distance is not None else ""),
    ]

    if disagreement.suggests_synthesis:
        lines += [
            "",
            "## Claude meta-synthesis recommended",
            "",
            "The two providers disagree in a way that averaging would obscure.",
            "Open the two `5_portfolio/decision.md` files in a Claude Code chat and ask:",
            "",
            f"> Compare these two trade_review verdicts on {ticker}. Identify the disagreement",
            "> class (time-horizon / signal-weighting / catalyst-dependence) and recommend",
            "> action, wait, or hedge — not a third forecast.",
        ]
    return "\n".join(lines)
