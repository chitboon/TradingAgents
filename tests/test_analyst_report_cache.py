"""Tests for the analyst report cache wrapper.

Pins three behaviors:
  1. On a fresh run, the wrapped node executes the underlying analyst and
     writes the produced report to disk.
  2. On a re-run with the cache populated, the wrapped node returns the
     cached report WITHOUT invoking the underlying analyst.
  3. The wrapper does not short-circuit during a tool-call iteration —
     i.e. mid-loop calls always reach the real analyst.
"""

import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tradingagents.dataflows import report_cache
from tradingagents.dataflows.config import set_config
from tradingagents.graph.setup import _wrap_with_report_cache


@pytest.fixture()
def cache_dir(tmp_path):
    set_config({"data_cache_dir": str(tmp_path)})
    return str(tmp_path)


def _state(messages=None, report=""):
    return {
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-10",
        "messages": messages or [HumanMessage(content="AAPL")],
        "market_report": report,
    }


def test_first_run_invokes_analyst_and_writes_cache(cache_dir):
    call_count = {"n": 0}

    def fake_analyst(state):
        call_count["n"] += 1
        # Final iteration: no tool_calls, populated report.
        final_msg = AIMessage(content="market analysis result", tool_calls=[])
        return {"messages": [final_msg], "market_report": "market analysis result"}

    wrapped = _wrap_with_report_cache(fake_analyst, "market_report", cache_dir)
    out = wrapped(_state())

    assert call_count["n"] == 1
    assert out["market_report"] == "market analysis result"
    assert report_cache.get_cached_report(cache_dir, "AAPL", "2026-05-10", "market_report") == (
        "market analysis result"
    )


def test_second_run_short_circuits_cache_hit(cache_dir):
    report_cache.set_cached_report(
        cache_dir, "AAPL", "2026-05-10", "market_report", "cached content"
    )

    call_count = {"n": 0}

    def fake_analyst(state):
        call_count["n"] += 1
        return {"messages": [], "market_report": ""}

    wrapped = _wrap_with_report_cache(fake_analyst, "market_report", cache_dir)
    out = wrapped(_state())

    assert call_count["n"] == 0, "Cached run must not invoke the analyst"
    assert out["market_report"] == "cached content"
    # The placeholder routes the conditional edge straight to Msg Clear.
    assert isinstance(out["messages"][0], HumanMessage)
    assert out["messages"][0].content == "Continue"


def test_mid_tool_loop_does_not_short_circuit(cache_dir):
    """When messages contain tool history (mid-loop), don't peek at the cache."""
    report_cache.set_cached_report(
        cache_dir, "AAPL", "2026-05-10", "market_report", "stale cache"
    )

    real_run = {"n": 0}

    def fake_analyst(state):
        real_run["n"] += 1
        # Pretend the LLM is still tool-calling — empty report.
        return {"messages": [AIMessage(content="", tool_calls=[])], "market_report": ""}

    # Simulate a tool-loop iteration: messages has [seed, AI tool_call, ToolMessage]
    mid_loop_state = _state(
        messages=[
            HumanMessage(content="AAPL"),
            AIMessage(content="thinking", tool_calls=[{"name": "x", "args": {}, "id": "1"}]),
            ToolMessage(content="data", tool_call_id="1"),
        ],
    )

    wrapped = _wrap_with_report_cache(fake_analyst, "market_report", cache_dir)
    out = wrapped(mid_loop_state)

    assert real_run["n"] == 1, "Mid-loop must reach the real analyst, not the cache"
    assert out["market_report"] == ""


def test_no_cache_write_when_report_empty(cache_dir):
    """Don't pollute the cache with empty intermediate results."""
    def fake_analyst(state):
        return {"messages": [AIMessage(content="", tool_calls=[])], "market_report": ""}

    wrapped = _wrap_with_report_cache(fake_analyst, "market_report", cache_dir)
    wrapped(_state())

    cache_path = os.path.join(cache_dir, "analyst_reports", "AAPL_2026-05-10_market_report.md")
    assert not os.path.exists(cache_path)


def test_non_cacheable_report_key_skipped(cache_dir):
    """Debate / final-decision keys must never be cached, even if passed in."""
    report_cache.set_cached_report(
        cache_dir, "AAPL", "2026-05-10", "investment_plan", "should not write"
    )
    assert (
        report_cache.get_cached_report(cache_dir, "AAPL", "2026-05-10", "investment_plan")
        is None
    )
    cache_path = os.path.join(cache_dir, "analyst_reports", "AAPL_2026-05-10_investment_plan.md")
    assert not os.path.exists(cache_path)


def test_clear_analyst_cache_by_ticker(cache_dir):
    report_cache.set_cached_report(cache_dir, "AAPL", "2026-05-10", "market_report", "a")
    report_cache.set_cached_report(cache_dir, "MSFT", "2026-05-10", "market_report", "b")

    removed = report_cache.clear_analyst_cache(cache_dir, ticker="AAPL")
    assert removed == 1
    assert report_cache.get_cached_report(cache_dir, "AAPL", "2026-05-10", "market_report") is None
    assert report_cache.get_cached_report(cache_dir, "MSFT", "2026-05-10", "market_report") == "b"
