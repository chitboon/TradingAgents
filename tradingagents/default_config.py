import os

_TRADINGAGENTS_HOME = os.path.join(os.path.expanduser("~"), ".tradingagents")

DEFAULT_CONFIG = {
    "project_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", os.path.join(_TRADINGAGENTS_HOME, "logs")),
    "data_cache_dir": os.getenv("TRADINGAGENTS_CACHE_DIR", os.path.join(_TRADINGAGENTS_HOME, "cache")),
    "memory_log_path": os.getenv("TRADINGAGENTS_MEMORY_LOG_PATH", os.path.join(_TRADINGAGENTS_HOME, "memory", "trading_memory.md")),
    # Optional cap on the number of resolved memory log entries. When set,
    # the oldest resolved entries are pruned once this limit is exceeded.
    # Pending entries are never pruned. None disables rotation entirely.
    "memory_log_max_entries": None,
    # LLM settings
    "llm_provider": "openai",
    "deep_think_llm": "gpt-5.4",
    "quick_think_llm": "gpt-5.4-mini",
    # When None, each provider's client falls back to its own default endpoint
    # (api.openai.com for OpenAI, generativelanguage.googleapis.com for Gemini, ...).
    # The CLI overrides this per provider when the user picks one. Keeping a
    # provider-specific URL here would leak (e.g. OpenAI's /v1 was previously
    # being forwarded to Gemini, producing malformed request URLs).
    "backend_url": None,
    # Provider-specific thinking configuration
    "google_thinking_level": None,      # "high", "minimal", etc.
    "openai_reasoning_effort": None,    # "medium", "high", "low"
    "anthropic_effort": None,           # "high", "medium", "low"
    # Checkpoint/resume: when True, LangGraph saves state after each node
    # so a crashed run can resume from the last successful step.
    "checkpoint_enabled": False,
    # When True, finished analyst reports (market/sentiment/news/fundamentals)
    # are cached on disk per (ticker, trade_date) and reused on subsequent
    # runs, skipping the analyst's LLM tool loop entirely. Debate/risk/final-
    # decision artifacts are never cached.
    "analyst_report_cache_enabled": True,
    # When True, the four analysts run concurrently in a single swarm node
    # (each on an isolated message stack) instead of one-after-another.
    # ~4x wall-clock speedup for the analyst phase. Disable to recover the
    # legacy per-analyst streaming visibility.
    "parallel_analysts": True,
    # When False (default), at debate/risk depth=1 the Research Manager and
    # Portfolio Manager fall back to ``quick_think_llm`` — at one round
    # they only summarise a short conversation and the deep model adds
    # little value. Set True to keep the deep model regardless of depth.
    "deep_model_at_depth_1": False,
    # When True, all four analysts use the concise system prompt (action /
    # evidence / risk 3-row table). ~75% shorter visible report, comparable
    # signal density. Cuts downstream input cost since every manager call
    # reads the analyst reports as input. ``scout`` enables this; ``review``
    # leaves it off so the manager prompts get richer narrative context.
    "concise_analyst_prompts": False,
    # Ordered list of provider names to try when the primary LLM fails
    # mid-run (rate-limit / 5xx / auth). Set to ``None`` to use the
    # built-in chain in trading_graph.py (mimo → kimi → deepseek when
    # primary is MiMo, etc.). Set to ``[]`` to disable fallback entirely.
    "llm_fallback_providers": None,
    # Output language for analyst reports and final decision
    # Internal agent debate stays in English for reasoning quality
    "output_language": "English",
    # Debate and discussion settings
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,
    # Data vendor configuration
    # Category-level configuration (default for all tools in category)
    "data_vendors": {
        "core_stock_apis": "yfinance",       # Options: alpha_vantage, yfinance
        "technical_indicators": "yfinance",  # Options: alpha_vantage, yfinance
        "fundamental_data": "yfinance",      # Options: alpha_vantage, yfinance
        # ``auto``: dispatches news by ticker suffix — Eastmoney for HK / SS /
        # SZ counters (Chinese-language source), yfinance otherwise. Set to
        # ``yfinance`` or ``alpha_vantage`` to force a single vendor.
        "news_data": "auto",
    },
    # Tool-level configuration (takes precedence over category-level)
    "tool_vendors": {
        # Example: "get_stock_data": "alpha_vantage",  # Override category default
    },
}
