"""Integration test: TradingAgentsGraph.propagate aborts on invalid ticker
without invoking the LLM graph."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tradingagents.dataflows.ticker_validation import TickerNotFoundError


@pytest.mark.unit
def test_propagate_aborts_on_invalid_ticker_before_llm_call():
    """The expensive ``_run_graph`` step (which actually invokes LLMs) MUST
    NOT be reached when the pre-flight ticker validation fails."""
    with patch(
        "tradingagents.graph.trading_graph.validate_ticker",
        side_effect=TickerNotFoundError(
            requested="601986.SH",
            normalised="601986.SH",
            probes=[],
        ),
    ):
        # Lazy import — TradingAgentsGraph.__init__ has heavy deps.
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        # Plain MagicMock (no spec=) so we can attach ad-hoc attrs without
        # spec-validation rejecting instance-only attributes.
        graph = MagicMock()
        # Bind the REAL propagate so it executes our validate_ticker patch
        # and the early-return logic; everything downstream stays mocked.
        graph.propagate = TradingAgentsGraph.propagate.__get__(graph)
        graph.config = {}  # checkpoint_enabled falsy → skip the checkpoint branch
        graph._checkpointer_ctx = None
        graph._run_graph = MagicMock(side_effect=AssertionError(
            "_run_graph must NOT be called when ticker is invalid"
        ))

        with pytest.raises(TickerNotFoundError) as exc:
            graph.propagate("601986.SH", "2026-05-11")

        assert exc.value.requested == "601986.SH"
        graph._run_graph.assert_not_called()
