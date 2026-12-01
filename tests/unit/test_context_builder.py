"""Unit tests for ContextBuilder."""

from syntax_aware_rag.context import ContextBuilder
from syntax_aware_rag.context.context_builder import ContextConfig


def result(text: str, score: float = 0.9, **extra) -> dict:
    return {"text": text, "score": score, **extra}


def test_empty_results_give_empty_context():
    assert ContextBuilder().build_context([]) == ""


def test_passages_are_numbered_with_scores():
    context = ContextBuilder().build_context([result("first", 0.912), result("second", 0.5)])

    assert "[Passage 1] (score: 0.912)\nfirst" in context
    assert "[Passage 2] (score: 0.500)\nsecond" in context


def test_results_below_the_score_threshold_are_dropped():
    builder = ContextBuilder(ContextConfig(min_score_threshold=0.5))

    context = builder.build_context([result("keep", 0.8), result("drop", 0.1)])

    assert "keep" in context
    assert "drop" not in context


def test_token_budget_stops_adding_passages():
    builder = ContextBuilder(ContextConfig(max_tokens=60))
    long_text = "x" * 120  # about 30 estimated tokens plus the header

    context = builder.build_context([result(long_text), result(long_text), result(long_text)])

    assert builder.count_tokens(context) <= 60
    assert context.count("[Passage") < 3


def test_parent_context_is_included_when_available():
    context = ContextBuilder().build_context([result("child", parent_text="the parent paragraph")])

    assert "[Context] the parent paragraph" in context


def test_parent_context_can_be_disabled():
    builder = ContextBuilder(ContextConfig(include_parent=False))

    context = builder.build_context([result("child", parent_text="the parent paragraph")])

    assert "parent paragraph" not in context


def test_diversity_skips_identical_short_passages():
    # Regression: overlap was divided by a fixed 100, so identical passages shorter
    # than 100 characters scored at most 0.3 and were never treated as duplicates.
    results = [result("Paris is the capital of France."), result("Paris is the capital of France.")]

    context = ContextBuilder().build_context_with_diversity(results)

    assert context.count("[Passage") == 1


def test_diversity_keeps_different_passages():
    results = [result("Paris is the capital of France."), result("Mount Everest is in Nepal.")]

    context = ContextBuilder().build_context_with_diversity(results)

    assert context.count("[Passage") == 2
