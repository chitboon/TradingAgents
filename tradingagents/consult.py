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
