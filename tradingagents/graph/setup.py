# TradingAgents/graph/setup.py

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents import *
from tradingagents.agents.utils.agent_states import AgentState
from tradingagents.dataflows.report_cache import (
    get_cached_report,
    set_cached_report,
)

from .conditional_logic import ConditionalLogic

logger = logging.getLogger(__name__)


# Map analyst slug -> AgentState field its report lives in. Used by the
# caching wrapper so it can read/write the right field.
ANALYST_REPORT_KEYS = {
    "market": "market_report",
    "social": "sentiment_report",
    "news": "news_report",
    "fundamentals": "fundamentals_report",
}


def _wrap_with_report_cache(
    node: Callable, report_key: str, cache_dir: str
) -> Callable:
    """Short-circuit an analyst node when its report is already cached.

    The cache check only fires on the analyst's first call (detected by an
    empty messages stack — the next call would have tool messages from the
    ReAct loop). On final completion (LLM returned text instead of a tool
    call) the produced report is written to the cache.
    """
    def cached_node(state):
        messages = state.get("messages") or []
        first_call = len(messages) <= 1

        if first_call:
            cached = get_cached_report(
                cache_dir, state["company_of_interest"], state["trade_date"], report_key
            )
            if cached is not None:
                # Return a placeholder message so the conditional edge routes
                # to "Msg Clear" (no tool_calls) instead of into the tool loop.
                return {
                    report_key: cached,
                    "messages": [HumanMessage(content="Continue")],
                }

        result = node(state)
        produced = result.get(report_key)
        if produced and isinstance(produced, str) and produced.strip():
            set_cached_report(
                cache_dir,
                state["company_of_interest"],
                state["trade_date"],
                report_key,
                produced,
            )
        return result

    return cached_node


def _build_analyst_subgraph(analyst_node: Callable, tool_node: ToolNode):
    """Compile a tiny isolated subgraph for one analyst's ReAct tool loop.

    Each subgraph owns its own ``messages`` channel, so multiple analyst
    subgraphs can run concurrently without their tool calls/responses
    interleaving in a shared state.
    """
    def _should_continue(state):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    sg = StateGraph(AgentState)
    sg.add_node("analyst", analyst_node)
    sg.add_node("tools", tool_node)
    sg.add_edge(START, "analyst")
    sg.add_conditional_edges("analyst", _should_continue, {"tools": "tools", END: END})
    sg.add_edge("tools", "analyst")
    return sg.compile()


def _make_swarm_node(
    subgraphs: Dict[str, Any], selected_analysts: List[str]
):
    """Run all selected analyst subgraphs concurrently in worker threads.

    LLM HTTP clients and tool fetches release the GIL, so threads give a
    real wall-clock speedup. The parent state is unchanged except for the
    merged report fields and a fresh ``Continue`` placeholder for the
    downstream researcher phase.
    """
    def swarm(state, config: RunnableConfig = None):
        def _run(slug):
            subgraph = subgraphs[slug]
            init = {
                "company_of_interest": state["company_of_interest"],
                "trade_date": state["trade_date"],
                "messages": [HumanMessage(content=state["company_of_interest"])],
            }
            return slug, subgraph.invoke(init, config=config)

        merged = {"messages": [HumanMessage(content="Continue")]}
        with ThreadPoolExecutor(max_workers=len(selected_analysts)) as pool:
            for slug, sub_state in pool.map(_run, selected_analysts):
                report_key = ANALYST_REPORT_KEYS[slug]
                value = sub_state.get(report_key)
                if value:
                    merged[report_key] = value
                else:
                    logger.warning(
                        "Analyst %s produced an empty %s; downstream agents will see no report.",
                        slug, report_key,
                    )
        return merged

    return swarm


def _make_investment_debate_swarm(bull_node: Callable, bear_node: Callable) -> Callable:
    """Run Bull and Bear concurrently for the depth=1 investment debate.

    At depth=1 there is only one round and Bear seeing Bull's same-round
    argument adds little — both feed into the Research Manager anyway.
    Concurrency saves one LLM call's worth of wall time.
    """
    def swarm(state, config: RunnableConfig = None):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_bull = pool.submit(bull_node, state)
            f_bear = pool.submit(bear_node, state)
            bull = f_bull.result()["investment_debate_state"]
            bear = f_bear.result()["investment_debate_state"]

        prev = state.get("investment_debate_state", {})
        bull_arg = bull.get("current_response", "")
        bear_arg = bear.get("current_response", "")
        # Each debater incremented count from prev["count"] to prev["count"]+1
        # in isolation; the swarm should reflect both contributions.
        return {
            "investment_debate_state": {
                "history": (prev.get("history", "") + "\n" + bull_arg + "\n" + bear_arg).strip(),
                "bull_history": bull.get("bull_history", ""),
                "bear_history": bear.get("bear_history", ""),
                "current_response": bear_arg,  # downstream PM expects "last speaker" semantics
                "count": prev.get("count", 0) + 2,
                "judge_decision": prev.get("judge_decision", ""),
            }
        }
    return swarm


def _make_risk_swarm(
    aggressive_node: Callable,
    conservative_node: Callable,
    neutral_node: Callable,
) -> Callable:
    """Run Aggressive / Conservative / Neutral concurrently for depth=1 risk."""
    def swarm(state, config: RunnableConfig = None):
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_a = pool.submit(aggressive_node, state)
            f_c = pool.submit(conservative_node, state)
            f_n = pool.submit(neutral_node, state)
            agg = f_a.result()["risk_debate_state"]
            con = f_c.result()["risk_debate_state"]
            neu = f_n.result()["risk_debate_state"]

        prev = state.get("risk_debate_state", {})
        agg_arg = agg.get("current_aggressive_response", "")
        con_arg = con.get("current_conservative_response", "")
        neu_arg = neu.get("current_neutral_response", "")
        return {
            "risk_debate_state": {
                "history": (
                    prev.get("history", "") + "\n" + agg_arg + "\n" + con_arg + "\n" + neu_arg
                ).strip(),
                "aggressive_history": agg.get("aggressive_history", ""),
                "conservative_history": con.get("conservative_history", ""),
                "neutral_history": neu.get("neutral_history", ""),
                "latest_speaker": "Neutral",
                "current_aggressive_response": agg_arg,
                "current_conservative_response": con_arg,
                "current_neutral_response": neu_arg,
                "count": prev.get("count", 0) + 3,
                "judge_decision": prev.get("judge_decision", ""),
            }
        }
    return swarm


class GraphSetup:
    """Handles the setup and configuration of the agent graph."""

    def __init__(
        self,
        quick_thinking_llm: Any,
        deep_thinking_llm: Any,
        tool_nodes: Dict[str, ToolNode],
        conditional_logic: ConditionalLogic,
        report_cache_dir: Optional[str] = None,
        parallel_analysts: bool = True,
        deep_model_at_depth_1: bool = False,
        concise_analyst_prompts: bool = False,
    ):
        """Initialize with required components.

        Args:
            report_cache_dir: When set, wrap each analyst node with a disk
                cache so re-runs of the same (ticker, trade_date) skip the
                analyst's LLM tool loop. Pass None to disable caching.
            parallel_analysts: When True, run all selected analysts
                concurrently in a single swarm node. When False, fall back
                to the legacy sequential chain (slower but emits each
                analyst's intermediate messages to the parent stream).
            deep_model_at_depth_1: When True, keep using the deep model for
                Research Manager / Portfolio Manager even at depth=1. When
                False (default), at depth=1 those managers fall back to the
                quick model — at one debate round they only summarise a
                short conversation and the deep model adds little value.
        """
        self.quick_thinking_llm = quick_thinking_llm
        self.deep_thinking_llm = deep_thinking_llm
        self.tool_nodes = tool_nodes
        self.conditional_logic = conditional_logic
        self.report_cache_dir = report_cache_dir
        self.parallel_analysts = parallel_analysts
        self.deep_model_at_depth_1 = deep_model_at_depth_1
        self.concise_analyst_prompts = concise_analyst_prompts

    def setup_graph(
        self, selected_analysts=["market", "social", "news", "fundamentals"]
    ):
        """Set up and compile the agent workflow graph.

        Args:
            selected_analysts (list): List of analyst types to include. Options are:
                - "market": Market analyst
                - "social": Social media analyst
                - "news": News analyst
                - "fundamentals": Fundamentals analyst
        """
        if len(selected_analysts) == 0:
            raise ValueError("Trading Agents Graph Setup Error: no analysts selected!")

        # Create analyst nodes
        analyst_nodes = {}
        delete_nodes = {}
        tool_nodes = {}

        analyst_factories = {
            "market": create_market_analyst,
            "social": create_social_media_analyst,
            "news": create_news_analyst,
            "fundamentals": create_fundamentals_analyst,
        }
        for slug in selected_analysts:
            factory = analyst_factories.get(slug)
            if factory is None:
                continue
            node = factory(self.quick_thinking_llm, concise=self.concise_analyst_prompts)
            if self.report_cache_dir is not None:
                node = _wrap_with_report_cache(
                    node, ANALYST_REPORT_KEYS[slug], self.report_cache_dir
                )
            analyst_nodes[slug] = node
            delete_nodes[slug] = create_msg_delete()
            tool_nodes[slug] = self.tool_nodes[slug]

        # Manager LLM selection: at depth=1 the manager is just summarising a
        # short conversation, so the quick model is enough. The deep model is
        # only worth its latency / cost when there are multiple debate rounds.
        debate_depth = self.conditional_logic.max_debate_rounds
        risk_depth = self.conditional_logic.max_risk_discuss_rounds
        research_mgr_llm = (
            self.deep_thinking_llm
            if (debate_depth >= 2 or self.deep_model_at_depth_1)
            else self.quick_thinking_llm
        )
        portfolio_mgr_llm = (
            self.deep_thinking_llm
            if (risk_depth >= 2 or self.deep_model_at_depth_1)
            else self.quick_thinking_llm
        )

        # Create researcher and manager nodes
        bull_researcher_node = create_bull_researcher(self.quick_thinking_llm)
        bear_researcher_node = create_bear_researcher(self.quick_thinking_llm)
        research_manager_node = create_research_manager(research_mgr_llm)
        trader_node = create_trader(self.quick_thinking_llm)

        # Create risk analysis nodes
        aggressive_analyst = create_aggressive_debator(self.quick_thinking_llm)
        neutral_analyst = create_neutral_debator(self.quick_thinking_llm)
        conservative_analyst = create_conservative_debator(self.quick_thinking_llm)
        portfolio_manager_node = create_portfolio_manager(portfolio_mgr_llm)

        # Create workflow
        workflow = StateGraph(AgentState)

        # Compute the entry point of the debate phase up front so the analyst
        # phase wiring below can target the right node (depth=1 collapses
        # Bull/Bear into a single swarm node).
        debate_entry = "Investment Debate Swarm" if debate_depth == 1 else "Bull Researcher"

        if self.parallel_analysts:
            # Single fan-out node runs every analyst's tool loop concurrently
            # in its own subgraph (isolated message stack). One node, one
            # state write, no shared-channel interleaving.
            subgraphs = {
                slug: _build_analyst_subgraph(node, tool_nodes[slug])
                for slug, node in analyst_nodes.items()
            }
            swarm_node = _make_swarm_node(subgraphs, list(analyst_nodes.keys()))
            workflow.add_node("Analyst Swarm", swarm_node)
            workflow.add_edge(START, "Analyst Swarm")
            workflow.add_edge("Analyst Swarm", debate_entry)
        else:
            # Legacy sequential path. Kept so users who want per-analyst
            # streaming visibility (or who hit a thread-safety bug we did
            # not anticipate) can fall back via --no-parallel-analysts.
            for analyst_type, node in analyst_nodes.items():
                workflow.add_node(f"{analyst_type.capitalize()} Analyst", node)
                workflow.add_node(
                    f"Msg Clear {analyst_type.capitalize()}", delete_nodes[analyst_type]
                )
                workflow.add_node(f"tools_{analyst_type}", tool_nodes[analyst_type])

            first_analyst = selected_analysts[0]
            workflow.add_edge(START, f"{first_analyst.capitalize()} Analyst")

            for i, analyst_type in enumerate(selected_analysts):
                current_analyst = f"{analyst_type.capitalize()} Analyst"
                current_tools = f"tools_{analyst_type}"
                current_clear = f"Msg Clear {analyst_type.capitalize()}"

                workflow.add_conditional_edges(
                    current_analyst,
                    getattr(self.conditional_logic, f"should_continue_{analyst_type}"),
                    [current_tools, current_clear],
                )
                workflow.add_edge(current_tools, current_analyst)

                if i < len(selected_analysts) - 1:
                    next_analyst = f"{selected_analysts[i+1].capitalize()} Analyst"
                    workflow.add_edge(current_clear, next_analyst)
                else:
                    workflow.add_edge(current_clear, debate_entry)

        # Manager / trader nodes — used by both depth=1 and depth>=2 paths.
        workflow.add_node("Research Manager", research_manager_node)
        workflow.add_node("Trader", trader_node)
        workflow.add_node("Portfolio Manager", portfolio_manager_node)

        # ----- Investment debate (Bull / Bear) -----
        if debate_depth == 1:
            # Run Bull and Bear concurrently, then go to the manager.
            debate_swarm = _make_investment_debate_swarm(
                bull_researcher_node, bear_researcher_node
            )
            workflow.add_node("Investment Debate Swarm", debate_swarm)
            workflow.add_edge("Investment Debate Swarm", "Research Manager")
        else:
            workflow.add_node("Bull Researcher", bull_researcher_node)
            workflow.add_node("Bear Researcher", bear_researcher_node)
            workflow.add_conditional_edges(
                "Bull Researcher",
                self.conditional_logic.should_continue_debate,
                {
                    "Bear Researcher": "Bear Researcher",
                    "Research Manager": "Research Manager",
                },
            )
            workflow.add_conditional_edges(
                "Bear Researcher",
                self.conditional_logic.should_continue_debate,
                {
                    "Bull Researcher": "Bull Researcher",
                    "Research Manager": "Research Manager",
                },
            )

        workflow.add_edge("Research Manager", "Trader")

        # ----- Risk debate (Aggressive / Conservative / Neutral) -----
        if risk_depth == 1:
            risk_swarm = _make_risk_swarm(
                aggressive_analyst, conservative_analyst, neutral_analyst
            )
            workflow.add_node("Risk Swarm", risk_swarm)
            workflow.add_edge("Trader", "Risk Swarm")
            workflow.add_edge("Risk Swarm", "Portfolio Manager")
        else:
            workflow.add_node("Aggressive Analyst", aggressive_analyst)
            workflow.add_node("Neutral Analyst", neutral_analyst)
            workflow.add_node("Conservative Analyst", conservative_analyst)
            workflow.add_edge("Trader", "Aggressive Analyst")
            workflow.add_conditional_edges(
                "Aggressive Analyst",
                self.conditional_logic.should_continue_risk_analysis,
                {
                    "Conservative Analyst": "Conservative Analyst",
                    "Portfolio Manager": "Portfolio Manager",
                },
            )
            workflow.add_conditional_edges(
                "Conservative Analyst",
                self.conditional_logic.should_continue_risk_analysis,
                {
                    "Neutral Analyst": "Neutral Analyst",
                    "Portfolio Manager": "Portfolio Manager",
                },
            )
            workflow.add_conditional_edges(
                "Neutral Analyst",
                self.conditional_logic.should_continue_risk_analysis,
                {
                    "Aggressive Analyst": "Aggressive Analyst",
                    "Portfolio Manager": "Portfolio Manager",
                },
            )

        workflow.add_edge("Portfolio Manager", END)

        return workflow
