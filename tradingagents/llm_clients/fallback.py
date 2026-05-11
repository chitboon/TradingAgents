"""LLM with provider fallback.

Wraps a primary LangChain chat model with an ordered list of fallback
chat models. Any error from ``invoke`` on the primary triggers the next
provider in the chain. Useful when the trading-agents pipeline runs on a
provider with quota limits and we want it to keep going on a transient
rate-limit / 5xx instead of aborting the whole analysis.

This wrapper preserves the two BaseChatModel methods the pipeline
actually uses — ``bind_tools`` and ``with_structured_output`` — by
applying the transformation to every underlying LLM and re-wrapping.
``langchain_core.runnables.RunnableWithFallbacks`` would also retry on
exception, but it does not proxy those two methods so chains that call
``bind_tools(...)`` would lose the fallback behaviour.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from langchain_core.runnables import Runnable, RunnableConfig

logger = logging.getLogger(__name__)


# Substrings that mark a structured-output incompatibility on a thinking
# model. When any of these appears in the exception text, every provider
# in the fallback chain is likely to share the limitation (the failure
# is fundamental to forcing ``tool_choice`` on a reasoning model), so we
# re-raise immediately and let ``invoke_structured_or_freetext`` switch
# to free text on the current provider rather than burning two more
# round-trips. ``with_structured_output`` already filters known thinking
# models out of the chain at build time; this is the runtime safety net
# for new models we haven't catalogued yet.
_STRUCTURED_INCOMPAT_FINGERPRINTS = (
    "does not support this tool_choice",   # DeepSeek server
    "does not support tool_choice",         # our own NotImplementedError text
    "incompatible with thinking",            # Kimi server
    "thinking is enabled",                   # Kimi variant
    "tool_choice is not supported",          # generic
)


def _is_structured_incompatibility(exc: BaseException) -> bool:
    """True when ``exc`` looks like a structured-output incompatibility error.

    Covers two shapes:
      * Server errors mentioning ``tool_choice`` or ``thinking`` (DeepSeek, Kimi).
      * Pydantic ``ValidationError`` where the model serialised a literal
        ``'None'`` string into a numeric field (MiMo thinking-mode bug).
    """
    msg = str(exc)
    if any(fp in msg for fp in _STRUCTURED_INCOMPAT_FINGERPRINTS):
        return True
    # MiMo thinking-mode emits the literal string "None" into Optional[float]
    # fields. Pydantic raises ValidationError with text like:
    #   "Input should be a valid number ... input_value='None', input_type=str"
    if exc.__class__.__name__ == "ValidationError" and "input_value='None'" in msg:
        return True
    return False


def _label(llm: Any) -> str:
    return getattr(llm, "model_name", None) or getattr(llm, "model", None) or type(llm).__name__


class LLMWithFallbacks(Runnable):
    """Drop-in chat-model wrapper that retries the same call on fallbacks.

    Order of attempts: primary, then each fallback in the order given.
    The exception from the *last* attempt is re-raised on total failure.
    """

    def __init__(self, primary: Any, fallbacks: List[Any]):
        self.primary = primary
        self.fallbacks = list(fallbacks)

    @property
    def _all_llms(self) -> List[Any]:
        return [self.primary, *self.fallbacks]

    # --- Runnable interface --------------------------------------------------

    def invoke(self, input: Any, config: Optional[RunnableConfig] = None, **kwargs: Any) -> Any:
        last_exc: Optional[BaseException] = None
        all_llms = self._all_llms
        for i, llm in enumerate(all_llms):
            try:
                return llm.invoke(input, config=config, **kwargs)
            except Exception as e:
                last_exc = e
                remaining = len(all_llms) - i - 1
                if _is_structured_incompatibility(e):
                    # Every provider in the chain shares this limitation —
                    # the caller (``invoke_structured_or_freetext``) will
                    # catch and retry as free text on the same primary,
                    # which is faster and preserves the chosen provider.
                    logger.warning(
                        "LLM[%s] structured-output incompatibility (%s: %s); "
                        "skipping %d remaining fallback(s) so caller can retry as free text",
                        _label(llm), type(e).__name__, e, remaining,
                    )
                    raise
                if remaining > 0:
                    logger.warning(
                        "LLM[%s] failed (%s: %s); falling back to next provider (%d remaining)",
                        _label(llm), type(e).__name__, e, remaining,
                    )
                else:
                    logger.error(
                        "LLM[%s] failed (%s: %s); no fallbacks remaining",
                        _label(llm), type(e).__name__, e,
                    )
        assert last_exc is not None  # we always loop at least once
        raise last_exc

    # --- Chat-model methods used by the pipeline ----------------------------

    def bind_tools(self, tools: Any, **kwargs: Any) -> "LLMWithFallbacks":
        return LLMWithFallbacks(
            self.primary.bind_tools(tools, **kwargs),
            [fb.bind_tools(tools, **kwargs) for fb in self.fallbacks],
        )

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LLMWithFallbacks":
        wrapped_primary = self.primary.with_structured_output(schema, **kwargs)
        wrapped_fallbacks: List[Any] = []
        for fb in self.fallbacks:
            try:
                wrapped_fallbacks.append(fb.with_structured_output(schema, **kwargs))
            except (NotImplementedError, AttributeError) as e:
                # e.g. deepseek-reasoner does not support tool_choice. Skip
                # silently rather than tearing down the whole fallback chain.
                logger.info(
                    "Fallback %s skipped for structured output: %s",
                    _label(fb), e,
                )
        return LLMWithFallbacks(wrapped_primary, wrapped_fallbacks)
