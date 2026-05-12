# tests/test_consult.py
import pytest

from tradingagents.consult import PROVIDER_PROFILES, provider_profile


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
