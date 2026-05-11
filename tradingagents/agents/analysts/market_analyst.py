from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.analyst_prefetch import (
    DEFAULT_INDICATORS,
    extract_text,
    prefetch_market,
)


_BASELINE_SYSTEM = (
    "You are a market technician. The OHLCV history and a fixed set of "
    "technical indicators have already been fetched for you below — do "
    "not request more tools. Indicators chosen for non-redundant signal "
    "coverage: {indicators}.\n\n"
    "Write a detailed and nuanced analysis of the trends you observe. "
    "Provide specific, actionable insights with supporting evidence to "
    "help traders make informed decisions. Append a Markdown table at "
    "the end summarising the key points."
)

_CONCISE_SYSTEM = (
    "You are a market technician. The OHLCV history and indicator set "
    "have already been fetched for you below — do not request more "
    "tools. Indicators: {indicators}.\n\n"
    "Write a concise analysis covering only the most material signals. "
    "Focus on what could change a trading decision; skip what's normal. "
    "End with a 3-row Markdown table: action / evidence / risk."
)


def create_market_analyst(llm, concise: bool = False):
    """Single-shot Market Analyst.

    Data (OHLCV + a fixed indicator set) is prefetched deterministically and
    injected into the prompt; the LLM is then asked to produce the report in
    one call. Replaces the previous multi-round ReAct tool loop.

    Args:
        concise: When True, use the trimmed system prompt that emits an
            action / evidence / risk 3-row table. ~75% shorter visible
            output, comparable signal density. Use for Scout-mode runs
            where downstream input cost compounds across the manager
            calls. Defaults to False (Review-mode detailed prompt).
    """

    def market_analyst_node(state):
        ticker = state["company_of_interest"]
        current_date = state["trade_date"]
        instrument_context = build_instrument_context(ticker)
        data = prefetch_market(ticker, current_date)

        base = _CONCISE_SYSTEM if concise else _BASELINE_SYSTEM
        system_message = (
            base.format(indicators=", ".join(DEFAULT_INDICATORS))
            + get_language_instruction()
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a financial analyst on a multi-agent team.\n"
                "{system_message}\n"
                "Current date: {current_date}. {instrument_context}",
            ),
            (
                "human",
                "Pre-fetched market data for {ticker}:\n\n{data}\n\n"
                "Write the market analysis report.",
            ),
        ])
        prompt = prompt.partial(
            system_message=system_message,
            current_date=current_date,
            instrument_context=instrument_context,
            ticker=ticker,
            data=data,
        )

        result = (prompt | llm).invoke({})
        report = extract_text(result.content).strip()

        # Carry the AIMessage forward without tool_calls so the conditional
        # edge in setup.py routes to "Msg Clear" / END instead of a tool node.
        ai_msg = AIMessage(content=report) if not isinstance(result, AIMessage) else result

        return {
            "messages": [ai_msg],
            "market_report": report,
        }

    return market_analyst_node
