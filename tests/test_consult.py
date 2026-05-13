# tests/test_consult.py
import pytest

from tradingagents.consult import (
    Disagreement,
    PROVIDER_PROFILES,
    RATINGS_SCALE,
    Verdict,
    classify_disagreement,
    decide_secondary,
    format_summary,
    parse_verdict,
    provider_profile,
)


def _verdict(rating, catalyst=False):
    return Verdict(
        rating=rating,
        score=RATINGS_SCALE.get(rating),
        has_unconfirmed_catalyst=catalyst,
    )


def test_provider_profiles_cover_three_providers():
    assert set(PROVIDER_PROFILES) == {"mimo", "deepseek", "kimi"}


def test_provider_profile_mimo_defaults_match_cli_main():
    p = provider_profile("mimo")
    assert p == {
        "llm_provider": "mimo",
        "shallow_thinker": "mimo-v2.5",
        "deep_thinker": "mimo-v2.5-pro",
    }


def test_provider_profile_deepseek_uses_v4_models():
    p = provider_profile("deepseek")
    assert p == {
        "llm_provider": "deepseek",
        "shallow_thinker": "deepseek-v4-flash",
        "deep_thinker": "deepseek-v4-pro",
    }


def test_provider_profile_kimi_uses_k25_and_thinking():
    p = provider_profile("kimi")
    assert p == {
        "llm_provider": "kimi",
        "shallow_thinker": "kimi-k2.5",
        "deep_thinker": "kimi-k2-thinking",
    }


def test_provider_profile_unknown_raises():
    with pytest.raises(ValueError, match="unknown provider"):
        provider_profile("anthropic")


def test_provider_profile_is_case_insensitive():
    assert provider_profile("DeepSeek") == provider_profile("deepseek")
    assert provider_profile("MIMO") == provider_profile("mimo")


def test_parse_verdict_handles_final_rating_hold():
    text = "**Portfolio Manager's Final Decision on 0981.HK**\n\n**Final Rating: Hold**\n\nrest of report..."
    v = parse_verdict(text)
    assert v.rating == "HOLD"
    assert v.score == 0


def test_parse_verdict_handles_bold_double_marker_buy():
    text = "**Ticker:** GOOGL\n**Rating:** **Buy**\n**Price Target:** $450"
    v = parse_verdict(text)
    assert v.rating == "BUY"
    assert v.score == 2


def test_parse_verdict_handles_underweight():
    text = "**Final Trading Decision: 0981.HK\nRating: Underweight**\n\nsell 50%..."
    v = parse_verdict(text)
    assert v.rating == "UNDERWEIGHT"
    assert v.score == -1


def test_parse_verdict_handles_overweight():
    text = "**Final Trading Decision for 1398.HK**\n\n**Rating: Overweight**\n"
    v = parse_verdict(text)
    assert v.rating == "OVERWEIGHT"
    assert v.score == 1


def test_parse_verdict_normalises_reduce_to_underweight():
    text = "Recommendation: REDUCE positions"
    v = parse_verdict(text)
    assert v.rating == "UNDERWEIGHT"


def test_parse_verdict_normalises_accumulate_to_overweight():
    text = "Recommendation: ACCUMULATE on dips"
    v = parse_verdict(text)
    assert v.rating == "OVERWEIGHT"


def test_parse_verdict_returns_unknown_when_no_match():
    text = "Some report with no clear rating line."
    v = parse_verdict(text)
    assert v.rating == "UNKNOWN"
    assert v.score is None


def test_parse_verdict_flags_unconfirmed_catalyst():
    text = "**Rating:** **Buy**\n\nThesis hinges on the rumored Anthropic deal."
    v = parse_verdict(text)
    assert v.has_unconfirmed_catalyst is True


def test_parse_verdict_no_catalyst_flag_when_absent():
    text = "**Rating:** **Hold**\n\nConfirmed Q1 earnings drive the thesis."
    v = parse_verdict(text)
    assert v.has_unconfirmed_catalyst is False


def test_parse_verdict_handles_bold_label_with_external_colon():
    # **Rating**: Hold (closing ** before the colon, mimo format)
    text = "**Rating**: Hold\n\nrationale follows..."
    v = parse_verdict(text)
    assert v.rating == "HOLD"


def test_parse_verdict_handles_bold_label_with_external_colon_overweight():
    text = "**Rating**: Overweight\n\nthesis..."
    v = parse_verdict(text)
    assert v.rating == "OVERWEIGHT"


def test_parse_verdict_prose_final_decision_is_hold():
    text = "After review, the final trading decision is a clear **Hold**.\n\nrationale..."
    v = parse_verdict(text)
    assert v.rating == "HOLD"


def test_parse_verdict_prose_recommendation_is_buy():
    text = "The recommendation is **Buy** based on confirmed catalysts."
    v = parse_verdict(text)
    assert v.rating == "BUY"


def test_parse_verdict_prose_does_not_match_inside_unrelated_text():
    # 'decision is a' without one of the rating words should not match.
    text = "The decision is a hard one. No clear answer here."
    v = parse_verdict(text)
    assert v.rating == "UNKNOWN"


def test_classify_same_rating_is_agree():
    d = classify_disagreement(_verdict("HOLD"), _verdict("HOLD"))
    assert d.kind == "AGREE"
    assert d.suggests_synthesis is False


def test_classify_one_step_apart_is_adjacent():
    d = classify_disagreement(_verdict("HOLD"), _verdict("OVERWEIGHT"))
    assert d.kind == "ADJACENT"
    assert d.suggests_synthesis is False


def test_classify_full_inversion_is_inverted():
    d = classify_disagreement(_verdict("OVERWEIGHT"), _verdict("UNDERWEIGHT"))
    assert d.kind == "INVERTED"
    assert d.suggests_synthesis is True


def test_classify_buy_vs_sell_is_inverted():
    d = classify_disagreement(_verdict("BUY"), _verdict("SELL"))
    assert d.kind == "INVERTED"
    assert d.suggests_synthesis is True


def test_classify_buy_vs_hold_with_catalyst_suggests_synthesis():
    d = classify_disagreement(
        _verdict("HOLD"),
        _verdict("BUY", catalyst=True),
    )
    assert d.kind == "INVERTED"  # buy is 2 steps from hold
    assert d.suggests_synthesis is True


def test_classify_hold_vs_overweight_with_catalyst_suggests_synthesis():
    # ADJACENT but catalyst flag forces synthesis.
    d = classify_disagreement(
        _verdict("HOLD"),
        _verdict("OVERWEIGHT", catalyst=True),
    )
    assert d.kind == "ADJACENT"
    assert d.suggests_synthesis is True


def test_classify_unknown_either_side_returns_unknown():
    d = classify_disagreement(_verdict("HOLD"), _verdict("UNKNOWN"))
    assert d.kind == "UNKNOWN"
    assert d.suggests_synthesis is True  # can't tell — surface to human


def test_classify_distance_3_is_inverted():
    d = classify_disagreement(_verdict("BUY"), _verdict("UNDERWEIGHT"))
    assert d.kind == "INVERTED"


def test_decide_secondary_no_setting_always_skips():
    assert decide_secondary(_verdict("BUY"), "no") is False
    assert decide_secondary(_verdict("HOLD"), "no") is False
    assert decide_secondary(_verdict("SELL"), "no") is False


def test_decide_secondary_yes_setting_always_runs():
    assert decide_secondary(_verdict("BUY"), "yes") is True
    assert decide_secondary(_verdict("HOLD"), "yes") is True


def test_decide_secondary_auto_skips_hold():
    assert decide_secondary(_verdict("HOLD"), "auto") is False


def test_decide_secondary_auto_runs_non_hold():
    assert decide_secondary(_verdict("BUY"), "auto") is True
    assert decide_secondary(_verdict("OVERWEIGHT"), "auto") is True
    assert decide_secondary(_verdict("UNDERWEIGHT"), "auto") is True
    assert decide_secondary(_verdict("SELL"), "auto") is True


def test_decide_secondary_auto_runs_unknown_to_get_a_parseable_second_view():
    assert decide_secondary(_verdict("UNKNOWN"), "auto") is True


def test_decide_secondary_unknown_setting_raises():
    with pytest.raises(ValueError):
        decide_secondary(_verdict("HOLD"), "maybe")


def test_format_summary_solo_when_no_secondary():
    primary = _verdict("HOLD")
    out = format_summary(
        ticker="AAPL",
        analysis_date="2026-05-12",
        primary_provider="mimo",
        primary_verdict=primary,
        primary_dir="/tmp/reports/AAPL_x",
        secondary_provider=None,
        secondary_verdict=None,
        secondary_dir=None,
        disagreement=None,
    )
    assert "AAPL" in out
    assert "mimo" in out.lower()
    assert "HOLD" in out
    assert "second opinion skipped" in out.lower()


def test_format_summary_solo_uses_provided_skipped_reason():
    out = format_summary(
        ticker="AAPL", analysis_date="2026-05-12",
        primary_provider="mimo", primary_verdict=_verdict("SELL"), primary_dir="/p",
        secondary_provider=None, secondary_verdict=None, secondary_dir=None,
        disagreement=None,
        skipped_reason="user passed --second-opinion=no",
    )
    assert "user passed --second-opinion=no" in out
    assert "Hold on primary" not in out


def test_format_summary_compare_with_agree_does_not_suggest_synthesis():
    primary = _verdict("HOLD")
    secondary = _verdict("HOLD")
    d = Disagreement(kind="AGREE", distance=0, suggests_synthesis=False)
    out = format_summary(
        ticker="AAPL",
        analysis_date="2026-05-12",
        primary_provider="mimo",
        primary_verdict=primary,
        primary_dir="/p",
        secondary_provider="deepseek",
        secondary_verdict=secondary,
        secondary_dir="/s",
        disagreement=d,
    )
    assert "AGREE" in out
    # No synthesis recommendation block when suggests_synthesis is False
    assert "Claude meta-synthesis recommended" not in out


def test_format_summary_compare_with_inverted_suggests_synthesis():
    primary = _verdict("OVERWEIGHT")
    secondary = _verdict("UNDERWEIGHT")
    d = Disagreement(kind="INVERTED", distance=2, suggests_synthesis=True)
    out = format_summary(
        ticker="1398.HK",
        analysis_date="2026-05-12",
        primary_provider="mimo",
        primary_verdict=primary,
        primary_dir="/p",
        secondary_provider="deepseek",
        secondary_verdict=secondary,
        secondary_dir="/s",
        disagreement=d,
    )
    assert "INVERTED" in out
    assert "Claude" in out
    assert "1398.HK" in out


def test_format_summary_references_both_report_paths():
    d = Disagreement(kind="ADJACENT", distance=1, suggests_synthesis=False)
    out = format_summary(
        ticker="GOOGL",
        analysis_date="2026-05-12",
        primary_provider="mimo",
        primary_verdict=_verdict("HOLD"),
        primary_dir="/path/to/mimo-report",
        secondary_provider="deepseek",
        secondary_verdict=_verdict("BUY"),
        secondary_dir="/path/to/deepseek-report",
        disagreement=d,
    )
    assert "/path/to/mimo-report" in out
    assert "/path/to/deepseek-report" in out
