"""Tests for the deterministic analyst prefetch.

We replaced the per-analyst ReAct tool loop with a single LLM call that
sees pre-fetched data inline. These tests pin:
  1. The prefetch builds a single string covering every required source.
  2. Tool fetch failures degrade gracefully (labelled marker, no raise).
  3. The single-shot analyst node returns a report and an AIMessage with
     NO tool_calls — so the conditional edge routes straight to END / Msg
     Clear instead of into the (now-dead) tool node.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage

from tradingagents.agents.utils import analyst_prefetch as ap


@pytest.fixture()
def fake_tools(monkeypatch):
    """Replace each LangChain @tool with a MagicMock supporting .invoke()."""
    tools = {}
    for name in (
        "get_stock_data",
        "get_indicators",
        "get_news",
        "get_global_news",
        "get_insider_transactions",
        "get_fundamentals",
        "get_balance_sheet",
        "get_cashflow",
        "get_income_statement",
    ):
        m = MagicMock()
        m.invoke = MagicMock(return_value=f"<{name}-payload>")
        monkeypatch.setattr(ap, name, m)
        tools[name] = m
    return tools


def test_prefetch_market_calls_two_tools(fake_tools):
    out = ap.prefetch_market("AAPL", "2026-05-08")
    assert "<get_stock_data-payload>" in out
    assert "<get_indicators-payload>" in out
    fake_tools["get_stock_data"].invoke.assert_called_once()
    fake_tools["get_indicators"].invoke.assert_called_once()
    # Indicator request batches all 7 names in one call.
    args = fake_tools["get_indicators"].invoke.call_args[0][0]
    for ind in ap.DEFAULT_INDICATORS:
        assert ind in args["indicator"]


def test_prefetch_news_covers_company_global_and_insider(fake_tools):
    out = ap.prefetch_news("AAPL", "2026-05-08")
    assert "<get_news-payload>" in out
    assert "<get_global_news-payload>" in out
    assert "<get_insider_transactions-payload>" in out


def test_prefetch_fundamentals_covers_all_statements(fake_tools):
    out = ap.prefetch_fundamentals("AAPL", "2026-05-08")
    for name in (
        "get_fundamentals",
        "get_balance_sheet",
        "get_cashflow",
        "get_income_statement",
    ):
        fake_tools[name].invoke.assert_called_once()
        assert f"<{name}-payload>" in out


def test_safe_invoke_swallows_errors(fake_tools):
    fake_tools["get_stock_data"].invoke.side_effect = RuntimeError("boom")
    out = ap.prefetch_market("AAPL", "2026-05-08")
    assert "[stock data fetch failed:" in out
    # Other fetch still happened.
    assert "<get_indicators-payload>" in out


def test_extract_text_handles_str_and_blocks():
    assert ap.extract_text("hello") == "hello"
    assert ap.extract_text([{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]) == "hi there"
    assert ap.extract_text(None) == ""


def test_market_analyst_is_single_shot(fake_tools):
    """The analyst node must produce a report in ONE LLM call, no tool_calls."""
    from langchain_core.runnables import RunnableLambda

    from tradingagents.agents.analysts.market_analyst import create_market_analyst

    calls = []

    def fake_llm(prompt_value):
        calls.append(prompt_value)
        return AIMessage(content="market report body", tool_calls=[])

    node = create_market_analyst(RunnableLambda(fake_llm))
    result = node({
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-08",
        "messages": [],
    })

    assert len(calls) == 1, "Single-shot analyst must invoke the LLM exactly once"
    assert result["market_report"] == "market report body"
    # No tool_calls on the returned AIMessage — graph must not enter a tool loop.
    assert not getattr(result["messages"][0], "tool_calls", None)
