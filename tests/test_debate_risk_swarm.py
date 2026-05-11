"""Tests for the depth=1 debate / risk swarm helpers in graph/setup.py.

Pins:
  1. The investment debate swarm runs Bull and Bear concurrently and merges
     their independent state writes back into a single ``investment_debate_state``.
  2. The risk swarm runs all three risk analysts concurrently and merges
     into a single ``risk_debate_state``.
  3. The merged ``count`` reflects every contribution.
"""

import time

from tradingagents.graph.setup import (
    _make_investment_debate_swarm,
    _make_risk_swarm,
)


def _bull(state):
    time.sleep(0.3)
    prev = state["investment_debate_state"]
    return {
        "investment_debate_state": {
            **prev,
            "history": prev["history"] + "\nBull Analyst: bull arg",
            "bull_history": prev["bull_history"] + "\nBull Analyst: bull arg",
            "current_response": "Bull Analyst: bull arg",
            "count": prev["count"] + 1,
        }
    }


def _bear(state):
    time.sleep(0.3)
    prev = state["investment_debate_state"]
    return {
        "investment_debate_state": {
            **prev,
            "history": prev["history"] + "\nBear Analyst: bear arg",
            "bear_history": prev["bear_history"] + "\nBear Analyst: bear arg",
            "current_response": "Bear Analyst: bear arg",
            "count": prev["count"] + 1,
        }
    }


def _initial_debate_state():
    return {
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-08",
        "investment_debate_state": {
            "history": "",
            "bull_history": "",
            "bear_history": "",
            "current_response": "",
            "judge_decision": "",
            "count": 0,
        },
    }


def test_investment_debate_swarm_runs_concurrently_and_merges():
    swarm = _make_investment_debate_swarm(_bull, _bear)

    t0 = time.perf_counter()
    out = swarm(_initial_debate_state())
    elapsed = time.perf_counter() - t0

    # Sequential would take 0.6s; parallel ~0.3s. Generous bound.
    assert elapsed < 0.5, f"Debate swarm not parallel: {elapsed:.2f}s"

    debate = out["investment_debate_state"]
    assert "Bull Analyst: bull arg" in debate["history"]
    assert "Bear Analyst: bear arg" in debate["history"]
    assert debate["bull_history"] == "\nBull Analyst: bull arg"
    assert debate["bear_history"] == "\nBear Analyst: bear arg"
    assert debate["count"] == 2
    # "current_response" should reflect Bear (downstream Manager treats this
    # as the most recent speaker); the precise convention is documented in
    # the swarm implementation.
    assert debate["current_response"] == "Bear Analyst: bear arg"


def _risk_node(label, key):
    """Factory for a fake risk debater that bumps its own history field."""
    def node(state):
        time.sleep(0.3)
        prev = state["risk_debate_state"]
        new = dict(prev)
        new[f"{key}_history"] = prev[f"{key}_history"] + f"\n{label}: arg"
        new[f"current_{key}_response"] = f"{label}: arg"
        new["latest_speaker"] = label
        new["count"] = prev["count"] + 1
        return {"risk_debate_state": new}
    return node


def _initial_risk_state():
    return {
        "company_of_interest": "AAPL",
        "trade_date": "2026-05-08",
        "risk_debate_state": {
            "history": "",
            "aggressive_history": "",
            "conservative_history": "",
            "neutral_history": "",
            "latest_speaker": "",
            "current_aggressive_response": "",
            "current_conservative_response": "",
            "current_neutral_response": "",
            "judge_decision": "",
            "count": 0,
        },
    }


def test_risk_swarm_runs_three_concurrently_and_merges():
    swarm = _make_risk_swarm(
        _risk_node("Aggressive Analyst", "aggressive"),
        _risk_node("Conservative Analyst", "conservative"),
        _risk_node("Neutral Analyst", "neutral"),
    )

    t0 = time.perf_counter()
    out = swarm(_initial_risk_state())
    elapsed = time.perf_counter() - t0

    # Sequential = 0.9s; parallel ~0.3s.
    assert elapsed < 0.6, f"Risk swarm not parallel: {elapsed:.2f}s"

    risk = out["risk_debate_state"]
    assert risk["count"] == 3
    assert risk["aggressive_history"].endswith("Aggressive Analyst: arg")
    assert risk["conservative_history"].endswith("Conservative Analyst: arg")
    assert risk["neutral_history"].endswith("Neutral Analyst: arg")
    assert risk["current_aggressive_response"] == "Aggressive Analyst: arg"
    assert risk["current_conservative_response"] == "Conservative Analyst: arg"
    assert risk["current_neutral_response"] == "Neutral Analyst: arg"
