from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.analyst_prefetch import (
    extract_text,
    prefetch_fundamentals,
)


_BASELINE_SYSTEM = (
    "You are a fundamentals researcher. The company overview and "
    "the three core quarterly financial statements have already "
    "been fetched below — do not request more tools.\n\n"
    "Write a comprehensive report covering the company's "
    "financial documents, profile, basic financials, and "
    "financial history to inform traders. Provide specific, "
    "actionable insights with supporting evidence. Append a "
    "Markdown table at the end summarising key points."
)

_CONCISE_SYSTEM = (
    "You are a fundamentals researcher. The company overview and "
    "three quarterly financial statements have already been fetched "
    "below — do not request more tools.\n\n"
    "Write a concise report covering only the material fundamental "
    "signals: changes from prior period, leverage shifts, cash-flow "
    "quality, and red flags. Skip steady-state metrics. End with a "
    "3-row Markdown table: action / evidence / risk."
)


def create_fundamentals_analyst(llm, concise: bool = False):
    """Single-shot Fundamentals Analyst.

    Company overview + the three financial statements (balance sheet, cash
    flow, income) are prefetched in one go; the LLM produces the report in
    a single call.

    Args:
        concise: When True, use the action/evidence/risk-formatted prompt.
    """

    def fundamentals_analyst_node(state):
        ticker = state["company_of_interest"]
        current_date = state["trade_date"]
        instrument_context = build_instrument_context(ticker)
        data = prefetch_fundamentals(ticker, current_date)

        base = _CONCISE_SYSTEM if concise else _BASELINE_SYSTEM
        system_message = base + get_language_instruction()

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a fundamentals researcher on a multi-agent trading team.\n"
                "{system_message}\n"
                "Current date: {current_date}. {instrument_context}",
            ),
            (
                "human",
                "Pre-fetched fundamentals data for {ticker}:\n\n{data}\n\n"
                "Write the fundamentals report.",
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
        ai_msg = AIMessage(content=report) if not isinstance(result, AIMessage) else result

        return {
            "messages": [ai_msg],
            "fundamentals_report": report,
        }

    return fundamentals_analyst_node
