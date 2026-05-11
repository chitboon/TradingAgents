"""Tests for LLMWithFallbacks.

Pins:
  1. Primary success returns directly (no fallback called).
  2. Primary error tries each fallback in order and returns the first
     successful result.
  3. All-fail raises the last exception.
  4. ``bind_tools`` and ``with_structured_output`` propagate to every
     underlying LLM, preserving fallback behaviour.
  5. Fallbacks that don't support structured output are silently skipped
     rather than tearing down the whole chain.
"""

from unittest.mock import MagicMock

import pytest

from tradingagents.llm_clients.fallback import LLMWithFallbacks


def _llm(name, *, raise_on_invoke=None, raise_on_structured=None):
    """Build a fake LLM whose invoke can either succeed or raise."""
    m = MagicMock(name=name)
    m.model_name = name

    if raise_on_invoke is not None:
        m.invoke.side_effect = raise_on_invoke
    else:
        m.invoke.return_value = f"<{name} result>"

    # bind_tools returns a copy with the same behaviour
    bound = MagicMock(name=f"{name}-bound")
    bound.model_name = name
    if raise_on_invoke is not None:
        bound.invoke.side_effect = raise_on_invoke
    else:
        bound.invoke.return_value = f"<{name} bound result>"
    m.bind_tools.return_value = bound

    if raise_on_structured is not None:
        m.with_structured_output.side_effect = raise_on_structured
    else:
        structured = MagicMock(name=f"{name}-structured")
        structured.model_name = name
        if raise_on_invoke is not None:
            structured.invoke.side_effect = raise_on_invoke
        else:
            structured.invoke.return_value = f"<{name} structured result>"
        m.with_structured_output.return_value = structured
    return m


def test_primary_success_skips_fallbacks():
    p = _llm("primary")
    f1 = _llm("fb1")
    f2 = _llm("fb2")

    out = LLMWithFallbacks(p, [f1, f2]).invoke("hello")

    assert out == "<primary result>"
    assert p.invoke.call_count == 1
    assert f1.invoke.call_count == 0
    assert f2.invoke.call_count == 0


def test_primary_failure_falls_through_to_first_working():
    p = _llm("primary", raise_on_invoke=RuntimeError("rate limit"))
    f1 = _llm("fb1")
    f2 = _llm("fb2")

    out = LLMWithFallbacks(p, [f1, f2]).invoke("hello")

    assert out == "<fb1 result>"
    assert p.invoke.call_count == 1
    assert f1.invoke.call_count == 1
    assert f2.invoke.call_count == 0


def test_two_failures_then_third_succeeds():
    p = _llm("primary", raise_on_invoke=RuntimeError("boom1"))
    f1 = _llm("fb1", raise_on_invoke=RuntimeError("boom2"))
    f2 = _llm("fb2")

    out = LLMWithFallbacks(p, [f1, f2]).invoke("hello")

    assert out == "<fb2 result>"


def test_all_fail_raises_last_exception():
    p = _llm("primary", raise_on_invoke=RuntimeError("first"))
    f1 = _llm("fb1", raise_on_invoke=RuntimeError("second"))
    f2 = _llm("fb2", raise_on_invoke=RuntimeError("LAST"))

    with pytest.raises(RuntimeError, match="LAST"):
        LLMWithFallbacks(p, [f1, f2]).invoke("hello")


def test_bind_tools_propagates_to_all_llms():
    p = _llm("primary")
    f1 = _llm("fb1")

    wrapped = LLMWithFallbacks(p, [f1])
    bound = wrapped.bind_tools(tools=["t1"])

    assert isinstance(bound, LLMWithFallbacks)
    p.bind_tools.assert_called_once_with(["t1"])
    f1.bind_tools.assert_called_once_with(["t1"])

    # The bound result still falls back: simulate primary failure on the bound copy.
    p.bind_tools.return_value.invoke.side_effect = RuntimeError("primary down")
    out = bound.invoke("hi")
    assert out == "<fb1 bound result>"


def test_with_structured_output_skips_unsupported_fallback():
    p = _llm("primary")
    # Fallback does NOT support structured output (e.g. deepseek-reasoner).
    f1 = _llm("fb1", raise_on_structured=NotImplementedError("no tool_choice"))
    f2 = _llm("fb2")  # supports it

    wrapped = LLMWithFallbacks(p, [f1, f2])
    structured = wrapped.with_structured_output(schema={"type": "object"})

    # Primary's wrapper plus only f2 (f1 was skipped silently).
    assert isinstance(structured, LLMWithFallbacks)
    assert len(structured.fallbacks) == 1

    # Primary fails -> f2 should still answer (f1 was dropped).
    p.with_structured_output.return_value.invoke.side_effect = RuntimeError("primary down")
    out = structured.invoke("x")
    assert out == "<fb2 structured result>"


# ---------------------------------------------------------------------------
# Structured-output incompatibility short-circuit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("Error code: 400 - deepseek-reasoner does not support this tool_choice"),
        RuntimeError("tool_choice 'specified' is incompatible with thinking enabled"),
    ],
    ids=["deepseek_tool_choice", "kimi_thinking"],
)
def test_invoke_short_circuits_on_structured_incompatibility(exc):
    """Structured-output errors are fundamental — every provider shares them.

    Re-raise immediately so the caller (``invoke_structured_or_freetext``)
    can switch to free text on the current primary instead of burning
    additional round-trips on fallbacks that will fail the same way.
    """
    p = _llm("primary", raise_on_invoke=exc)
    f1 = _llm("fb1")
    f2 = _llm("fb2")

    with pytest.raises(type(exc)):
        LLMWithFallbacks(p, [f1, f2]).invoke("x")

    assert p.invoke.call_count == 1
    # Critical: fallbacks are NOT tried.
    assert f1.invoke.call_count == 0
    assert f2.invoke.call_count == 0


def test_invoke_short_circuits_on_pydantic_none_string():
    """MiMo thinking-mode emits literal 'None' strings into Optional[float] fields."""
    # Build a fake ValidationError-shaped exception via class-name + message.
    # We don't depend on Pydantic here so the test stays cheap.
    class ValidationError(Exception):
        pass

    exc = ValidationError(
        "1 validation error for TraderProposal\nentry_price\n"
        "  Input should be a valid number, unable to parse string as a number "
        "[type=float_parsing, input_value='None', input_type=str]"
    )
    p = _llm("primary", raise_on_invoke=exc)
    f1 = _llm("fb1")

    with pytest.raises(ValidationError):
        LLMWithFallbacks(p, [f1]).invoke("x")

    assert p.invoke.call_count == 1
    assert f1.invoke.call_count == 0


def test_invoke_still_falls_through_on_unrelated_errors():
    """Generic transient errors must still hit the fallback chain."""
    p = _llm("primary", raise_on_invoke=RuntimeError("502 bad gateway"))
    f1 = _llm("fb1")

    out = LLMWithFallbacks(p, [f1]).invoke("x")
    assert out == "<fb1 result>"
    assert f1.invoke.call_count == 1
