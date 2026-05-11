from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.analyst_prefetch import (
    extract_text,
    prefetch_social,
)


_BASELINE_SYSTEM = (
    "You are a social-sentiment analyst. The past week of company "
    "news and discussion has already been fetched below — do not "
    "request more tools.\n\n"
    "Write a comprehensive sentiment report: themes traders care "
    "about, day-by-day mood shifts where evident, narrative "
    "drivers, and implications for short-term price action. "
    "Append a Markdown table at the end summarising key points."
)

_CONCISE_SYSTEM = (
    "You are a social-sentiment analyst. The past week of company "
    "news and discussion has already been fetched below — do not "
    "request more tools.\n\n"
    "Write a concise sentiment report covering only the material "
    "narrative shifts and trader-relevant themes. Skip routine "
    "coverage. End with a 3-row Markdown table: action / evidence / risk."
)


def create_social_media_analyst(llm, concise: bool = False):
    """Single-shot Social Media / Sentiment Analyst.

    The past week of company-specific news (which yfinance treats as the
    social/sentiment proxy) is prefetched and handed to the LLM; the
    analyst produces the report in one call.

    Args:
        concise: When True, emit a compact action/evidence/risk-formatted
            report. Use for Scout-mode runs.
    """

    def social_media_analyst_node(state):
        ticker = state["company_of_interest"]
        current_date = state["trade_date"]
        instrument_context = build_instrument_context(ticker)
        data = prefetch_social(ticker, current_date)

        base = _CONCISE_SYSTEM if concise else _BASELINE_SYSTEM
        system_message = base + get_language_instruction()

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a sentiment analyst on a multi-agent trading team.\n"
                "{system_message}\n"
                "Current date: {current_date}. {instrument_context}",
            ),
            (
                "human",
                "Pre-fetched sentiment data for {ticker}:\n\n{data}\n\n"
                "Write the sentiment report.",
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
            "sentiment_report": report,
        }

    return social_media_analyst_node
