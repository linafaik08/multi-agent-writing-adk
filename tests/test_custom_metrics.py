"""The custom metrics, tested directly. Free, instant, no model.

A metric is the instrument you judge everything else with, so it is worth
pinning on its own rather than only exercising it through live evals. All three
are pure functions over `Invocation` objects, which makes this cheap.
"""

from __future__ import annotations

import pytest
from google.adk.evaluation.eval_case import IntermediateData, Invocation
from google.adk.evaluation.eval_metrics import EvalMetric
from google.genai import types

from evals.metrics.style import style_guardrail_v1
from evals.metrics.tool_names import tool_name_trajectory_v1
from evals.metrics.verdict import verdict_parseable_v1


def _invocation(tool_names=(), response_text=""):
    return Invocation(
        user_content=types.Content(role="user", parts=[types.Part(text="Begin.")]),
        final_response=types.Content(role="model", parts=[types.Part(text=response_text)]),
        intermediate_data=IntermediateData(
            tool_uses=[types.FunctionCall(name=n, args={}) for n in tool_names]
        ),
    )


def _metric(name, **criterion):
    criterion.setdefault("threshold", 1.0)
    return EvalMetric.model_validate(
        {"metric_name": name, "threshold": 1.0, "criterion": criterion}
    )


def _score(metric_fn, metric, actual, expected):
    return metric_fn(metric, [actual], [expected], None).overall_score


# --- tool_name_trajectory_v1 ------------------------------------------------


@pytest.mark.parametrize(
    "actual, expected, match_type, score",
    [
        # The whole reason this metric exists: names match, arguments are
        # ignored entirely (both sides are built with args={} here, but the
        # metric never looks at them either way).
        (["start_new_piece"], ["start_new_piece"], "IN_ORDER", 1.0),
        # IN_ORDER: expected must be a subsequence -- extra calls are fine...
        (["a", "b", "c"], ["a", "c"], "IN_ORDER", 1.0),
        # ...but order still matters.
        (["a", "b", "c"], ["c", "a"], "IN_ORDER", 0.0),
        # EXACT: no extras, no reordering.
        (["a", "b"], ["a", "b"], "EXACT", 1.0),
        (["a", "b", "c"], ["a", "b"], "EXACT", 0.0),
        # ANY_ORDER: presence only.
        (["c", "a", "b"], ["a", "c"], "ANY_ORDER", 1.0),
        (["a"], ["a", "b"], "ANY_ORDER", 0.0),
        # Multiplicity is respected -- two expected calls need two actual ones.
        (["a"], ["a", "a"], "ANY_ORDER", 0.0),
        (["a", "a"], ["a", "a"], "ANY_ORDER", 1.0),
        # An empty expectation is satisfied by anything.
        (["a", "b"], [], "IN_ORDER", 1.0),
        # A missing call fails.
        ([], ["a"], "IN_ORDER", 0.0),
    ],
)
def test_tool_name_matching(actual, expected, match_type, score):
    assert (
        _score(
            tool_name_trajectory_v1,
            _metric("tool_name_trajectory_v1", matchType=match_type),
            _invocation(actual),
            _invocation(expected),
        )
        == score
    )


def test_bang_prefix_forbids_a_call():
    """The negative assertion no built-in metric can express."""
    metric = _metric("tool_name_trajectory_v1", matchType="IN_ORDER")
    expected = _invocation(["start_from_theme", "!start_new_piece"])

    # Required call present, forbidden call absent -> pass.
    assert _score(tool_name_trajectory_v1, metric, _invocation(["start_from_theme"]), expected) == 1.0
    # Forbidden call present -> fail, even though the required one is there too.
    assert (
        _score(
            tool_name_trajectory_v1,
            metric,
            _invocation(["start_from_theme", "start_new_piece"]),
            expected,
        )
        == 0.0
    )


def test_forbidden_only_expectation():
    """A case may forbid without requiring anything."""
    metric = _metric("tool_name_trajectory_v1")
    expected = _invocation(["!adjust_current_draft"])

    assert _score(tool_name_trajectory_v1, metric, _invocation([]), expected) == 1.0
    assert _score(tool_name_trajectory_v1, metric, _invocation(["start_from_theme"]), expected) == 1.0
    assert _score(tool_name_trajectory_v1, metric, _invocation(["adjust_current_draft"]), expected) == 0.0


def test_ignore_tools_drops_calls_before_comparing():
    metric = _metric("tool_name_trajectory_v1", ignoreTools=["adk_request_confirmation"])
    actual = _invocation(["start_from_theme", "adk_request_confirmation"])
    assert _score(tool_name_trajectory_v1, metric, actual, _invocation(["start_from_theme"])) == 1.0


def test_criterion_accepts_snake_case_too():
    """ADK writes snake_case, the docs use camelCase -- accept both rather than
    making the reader guess."""
    actual, expected = _invocation(["a", "b"]), _invocation(["a", "b"])
    for key in ("matchType", "match_type"):
        assert _score(tool_name_trajectory_v1, _metric("m", **{key: "EXACT"}), actual, expected) == 1.0


def test_default_match_type_is_in_order():
    """No matchType configured must not silently mean EXACT (which is what a
    bare float means for the *built-in* metric)."""
    metric = _metric("tool_name_trajectory_v1")
    assert _score(tool_name_trajectory_v1, metric, _invocation(["a", "x", "b"]), _invocation(["a", "b"])) == 1.0


# --- verdict_parseable_v1 ---------------------------------------------------


@pytest.mark.parametrize(
    "text, score",
    [
        ("VERDICT: approve", 1.0),
        ("VERDICT: revise\nCATEGORY: factual\nFIXES:\n1. x", 1.0),
        ("verdict: APPROVE", 1.0),
        # The failure that matters: parse_verdict returns revise/stylistic for
        # this, so the loop keeps working and nothing looks broken.
        ("The draft looks good to me!", 0.0),
        ("", 0.0),
        ("VERDICT: maybe", 0.0),
    ],
)
def test_verdict_parseable(text, score):
    metric = _metric("verdict_parseable_v1")
    assert _score(verdict_parseable_v1, metric, _invocation(response_text=text), _invocation()) == score


@pytest.mark.parametrize(
    "text, expect, score",
    [
        ("VERDICT: revise\nCATEGORY: factual", "factual", 1.0),
        ("VERDICT: revise\nCATEGORY: stylistic", "factual", 0.0),
        # An approval carries no category and cannot match one.
        ("VERDICT: approve", "factual", 0.0),
        # An unknown category defaults to stylistic in the production parser,
        # so requiring 'factual' must reject it rather than accept the default.
        ("VERDICT: revise\nCATEGORY: vibes", "factual", 0.0),
    ],
)
def test_verdict_expect_category(text, expect, score):
    metric = _metric("verdict_parseable_v1", expectCategory=expect)
    assert _score(verdict_parseable_v1, metric, _invocation(response_text=text), _invocation()) == score


# --- style_guardrail_v1 -----------------------------------------------------


def _draft(word_count, sentence_len=10):
    words = ["word"] * word_count
    return " ".join(
        " ".join(words[i : i + sentence_len]) + "."
        for i in range(0, word_count, sentence_len)
    )


def test_style_guardrail_passes_a_compliant_draft():
    metric = _metric("style_guardrail_v1")
    assert _score(style_guardrail_v1, metric, _invocation(response_text=_draft(200)), _invocation()) == 1.0


def test_style_guardrail_scores_partial_credit():
    """Half the checks pass -> 0.5, so a near miss reads differently from a
    disaster."""
    metric = _metric("style_guardrail_v1")
    too_short_but_clean = _draft(60)
    assert _score(style_guardrail_v1, metric, _invocation(response_text=too_short_but_clean), _invocation()) == 0.5


def test_style_guardrail_empty_response_scores_zero():
    metric = _metric("style_guardrail_v1")
    assert _score(style_guardrail_v1, metric, _invocation(response_text=""), _invocation()) == 0.0


def test_style_guardrail_rejects_an_unknown_check():
    """Fail loudly on a typo'd config rather than silently scoring on fewer
    checks than the author intended."""
    metric = _metric("style_guardrail_v1", checks=["length", "vibes"])
    with pytest.raises(ValueError, match="unknown check"):
        _score(style_guardrail_v1, metric, _invocation(response_text=_draft(200)), _invocation())


def test_style_guardrail_honours_a_check_subset():
    metric = _metric("style_guardrail_v1", checks=["sentence_length"])
    short_draft = _draft(60)  # fails length, passes sentence_length
    assert _score(style_guardrail_v1, metric, _invocation(response_text=short_draft), _invocation()) == 1.0
