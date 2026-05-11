"""Tests for the parallel analyst swarm in tradingagents.graph.setup.

Pins three properties:
  1. The swarm node merges every selected analyst's report into one state update.
  2. Analysts run concurrently — wall-clock time is dominated by the SLOWEST
     analyst, not the sum of all analysts.
  3. Each analyst sees an isolated message stack (no cross-contamination from
     other analysts' tool calls).
"""

import threading
import time
from typing import Dict
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import ToolNode

from tradingagents.graph.setup import (
    ANALYST_REPORT_KEYS,
    _build_analyst_subgraph,
    _make_swarm_node,
)


def _make_analyst(report_key: str, content: str, sleep: float = 0.0, observe=None):
    """Returns an analyst node that records seen messages then returns a final report."""
    def node(state):
        if observe is not None:
            observe.setdefault(report_key, []).append(list(state["messages"]))
        if sleep:
            time.sleep(sleep)
        return {
            "messages": [AIMessage(content=content, tool_calls=[])],
            report_key: content,
        }
    return node


def _empty_tool_node():
    # A real ToolNode wants tool functions; the swarm tests never trigger
    # tool_calls so an empty list is fine.
    return ToolNode([])


def _build_subgraphs(analyst_specs: Dict[str, dict]):
    """analyst_specs: {slug: {"content": str, "sleep": float, "observe": dict}}"""
    subgraphs = {}
    for slug, spec in analyst_specs.items():
        node = _make_analyst(
            ANALYST_REPORT_KEYS[slug],
            spec["content"],
            sleep=spec.get("sleep", 0.0),
            observe=spec.get("observe"),
        )
        subgraphs[slug] = _build_analyst_subgraph(node, _empty_tool_node())
    return subgraphs


def test_swarm_merges_all_analyst_reports():
    subgraphs = _build_subgraphs({
        "market": {"content": "M-report"},
        "social": {"content": "S-report"},
        "news": {"content": "N-report"},
        "fundamentals": {"content": "F-report"},
    })
    swarm = _make_swarm_node(subgraphs, ["market", "social", "news", "fundamentals"])

    state = {
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-10",
        "messages": [HumanMessage(content="AAPL")],
    }
    result = swarm(state)

    assert result["market_report"] == "M-report"
    assert result["sentiment_report"] == "S-report"
    assert result["news_report"] == "N-report"
    assert result["fundamentals_report"] == "F-report"
    # Placeholder for downstream researcher phase.
    assert isinstance(result["messages"][0], HumanMessage)


def test_swarm_runs_analysts_concurrently():
    """Wall-clock time should be ~max(per-analyst sleep), not sum."""
    SLEEP = 0.4  # 4 analysts * 0.4s = 1.6s sequential, ~0.4s parallel
    subgraphs = _build_subgraphs({
        "market": {"content": "m", "sleep": SLEEP},
        "social": {"content": "s", "sleep": SLEEP},
        "news": {"content": "n", "sleep": SLEEP},
        "fundamentals": {"content": "f", "sleep": SLEEP},
    })
    swarm = _make_swarm_node(subgraphs, ["market", "social", "news", "fundamentals"])

    state = {
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-10",
        "messages": [HumanMessage(content="AAPL")],
    }

    t0 = time.perf_counter()
    swarm(state)
    elapsed = time.perf_counter() - t0

    # Generous bound: parallel should finish in well under 2x of one analyst.
    # Sequential would take ~1.6s.
    assert elapsed < SLEEP * 2, (
        f"Expected parallel execution (<{SLEEP*2}s), got {elapsed:.2f}s — "
        "analysts may be running sequentially."
    )


def test_each_analyst_gets_isolated_message_stack():
    """Each subgraph's analyst should see ONLY its own seed message,
    not messages produced by sibling analysts."""
    observed: Dict[str, list] = {}
    subgraphs = _build_subgraphs({
        "market": {"content": "m", "observe": observed},
        "social": {"content": "s", "observe": observed},
        "news": {"content": "n", "observe": observed},
        "fundamentals": {"content": "f", "observe": observed},
    })
    swarm = _make_swarm_node(subgraphs, ["market", "social", "news", "fundamentals"])

    state = {
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-10",
        "messages": [HumanMessage(content="AAPL")],
    }
    swarm(state)

    for report_key, calls in observed.items():
        assert len(calls) == 1, f"{report_key} called more than once"
        seen = calls[0]
        # Should only see the seed: HumanMessage("AAPL"). Crucially, none of
        # the analyst response strings (m/s/n/f) leaked into siblings.
        contents = [getattr(m, "content", None) for m in seen]
        assert "AAPL" in contents, f"{report_key} missing seed message"
        for sibling_content in ("m", "s", "n", "f"):
            assert sibling_content not in contents, (
                f"{report_key} saw sibling output {sibling_content!r}; "
                "message stacks are not isolated"
            )


def test_swarm_only_runs_selected_analysts():
    """Unselected analysts must not be invoked even if their subgraph is built."""
    subgraphs = _build_subgraphs({
        "market": {"content": "m"},
        "news": {"content": "n"},
    })
    swarm = _make_swarm_node(subgraphs, ["market", "news"])

    state = {
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-10",
        "messages": [HumanMessage(content="AAPL")],
    }
    result = swarm(state)

    assert "market_report" in result
    assert "news_report" in result
    assert "sentiment_report" not in result
    assert "fundamentals_report" not in result
