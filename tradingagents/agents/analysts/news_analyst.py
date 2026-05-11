from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.analyst_prefetch import (
    extract_text,
    prefetch_news,
)


_BASELINE_SYSTEM = (
    "You are a news researcher covering company-specific events, "
    "macro / world affairs, and insider activity for trading "
    "context. The past week of news plus current insider data has "
    "already been fetched below — do not request more tools.\n\n"
    "Write a comprehensive report on the current state of the world "
    "relevant to trading and macroeconomics, with specific, "
    "actionable insights and supporting evidence. Append a "
    "Markdown table at the end summarising key points."
)

_CONCISE_SYSTEM = (
    "You are a news researcher covering company-specific events, "
    "macro/world affairs, and insider activity. The past week of "
    "news plus insider data has already been fetched below — do not "
    "request more tools.\n\n"
    "Write a concise report covering only the material events that "
    "could move the stock or sector. Skip routine coverage. End with "
    "a 3-row Markdown table: action / evidence / risk."
)


def create_news_analyst(llm, concise: bool = False):
    """Single-shot News Analyst.

    Company-specific news, global macro news, and insider transactions are
    prefetched together; the LLM writes the report in one call.

    Args:
        concise: When True, use the action/evidence/risk-formatted prompt.
    """

    def news_analyst_node(state):
        ticker = state["company_of_interest"]
        current_date = state["trade_date"]
        instrument_context = build_instrument_context(ticker)
        data = prefetch_news(ticker, current_date)

        base = _CONCISE_SYSTEM if concise else _BASELINE_SYSTEM
        system_message = base + get_language_instruction()

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a news researcher on a multi-agent trading team.\n"
                "{system_message}\n"
                "Current date: {current_date}. {instrument_context}",
            ),
            (
                "human",
                "Pre-fetched news data for {ticker}:\n\n{data}\n\n"
                "Write the news + macro report.",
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
            "news_report": report,
        }

    return news_analyst_node
