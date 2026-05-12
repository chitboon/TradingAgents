"""Tests that --provider plumbs through _build_headless_selections without touching the LLM layer."""

import pytest

from cli.main import _build_headless_selections


def test_default_provider_is_mimo():
    sel = _build_headless_selections(
        ticker="AAPL",
        analysis_date="2026-05-12",
        output_language="English",
        debate_rounds=1,
        risk_rounds=1,
        deep_model_at_depth_1=False,
    )
    assert sel["llm_provider"] == "mimo"
    assert sel["shallow_thinker"] == "mimo-v2.5"
    assert sel["deep_thinker"] == "mimo-v2.5-pro"


def test_provider_deepseek_selects_v4_models():
    sel = _build_headless_selections(
        ticker="AAPL",
        analysis_date="2026-05-12",
        output_language="English",
        debate_rounds=3,
        risk_rounds=2,
        deep_model_at_depth_1=True,
        provider="deepseek",
    )
    assert sel["llm_provider"] == "deepseek"
    assert sel["shallow_thinker"] == "deepseek-v4-flash"
    assert sel["deep_thinker"] == "deepseek-v4-pro"


def test_provider_kimi_selects_k25_and_thinking():
    sel = _build_headless_selections(
        ticker="AAPL",
        analysis_date="2026-05-12",
        output_language="English",
        debate_rounds=3,
        risk_rounds=2,
        deep_model_at_depth_1=True,
        provider="kimi",
    )
    assert sel["llm_provider"] == "kimi"
    assert sel["shallow_thinker"] == "kimi-k2.5"
    assert sel["deep_thinker"] == "kimi-k2-thinking"


def test_provider_unknown_raises():
    with pytest.raises(ValueError, match="unknown provider"):
        _build_headless_selections(
            ticker="AAPL",
            analysis_date="2026-05-12",
            output_language="English",
            debate_rounds=1,
            risk_rounds=1,
            deep_model_at_depth_1=False,
            provider="anthropic",
        )
