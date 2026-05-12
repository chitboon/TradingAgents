# tests/test_consult.py
import pytest

from tradingagents.consult import PROVIDER_PROFILES, provider_profile, Verdict, parse_verdict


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
