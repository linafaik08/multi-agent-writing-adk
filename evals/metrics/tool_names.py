"""``tool_name_trajectory_v1`` -- trajectory matching that ignores arguments.

Why this exists
---------------
ADK's built-in ``tool_trajectory_avg_score`` compares each tool call's **name
and its arguments** for exact equality. All three match types (EXACT, IN_ORDER,
ANY_ORDER) do this; they differ only in how tolerant they are of *extra* or
*reordered* calls, never of *different arguments*.

That is fine for a tool called with an id or an enum. It is unusable for this
pipeline, where the coordinator's arguments are LLM-authored prose::

    expected: start_new_piece(question="How are foundation models changing time series forecasting?")
    actual:   start_new_piece(question="How foundation models are changing time-series forecasting")
    score:    0.0

The paraphrase is not a routing bug. Scoring it as one means the eval fails for
a reason that has nothing to do with the behaviour under test.

So this metric compares **names only**, and adds the thing the built-in cannot
express at all: a **negative** expectation.

Negative expectations
---------------------
"Route 3 must *not* fire when there is no draft" is the assertion that catches
the coordinator over-reaching, and no built-in metric can state it.

It is expressed in the **eval case**, not the config, by prefixing an expected
tool name with ``!``::

    "tool_uses": [
      {"name": "start_from_theme", "args": {}},
      {"name": "!start_new_piece", "args": {}}
    ]

meaning "``start_from_theme`` must appear; ``start_new_piece`` must not".

Putting it in the case rather than the config is deliberate: what a case
forbids is part of *that scenario's* definition of correctness, and differs
case by case. A config is global, so a config-level ``forbiddenTools`` would
force one file per negative case -- and would separate the expectation from the
scenario it belongs to.

Configuration
-------------
The remaining options are read off the criterion. ``BaseCriterion`` sets
``extra="allow"``, so they ride along beside ``threshold`` with no framework
change::

    {
      "criteria": {
        "tool_name_trajectory_v1": {
          "threshold": 1.0,
          "matchType": "IN_ORDER",          // IN_ORDER | EXACT | ANY_ORDER
          "ignoreTools": ["adk_request_confirmation"]
        }
      },
      "customMetrics": {
        "tool_name_trajectory_v1": {
          "codeConfig": {"name": "evals.metrics.tool_names.tool_name_trajectory_v1"}
        }
      }
    }
"""

from __future__ import annotations

from typing import Optional

from google.adk.evaluation.eval_case import ConversationScenario, Invocation, get_all_tool_calls
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.evaluator import EvalStatus, EvaluationResult, PerInvocationResult

# Applied when the criterion does not say otherwise. IN_ORDER is the useful
# default: it pins the sequence that matters while tolerating extra calls the
# model may legitimately make.
_DEFAULT_MATCH_TYPE = "IN_ORDER"


def _criterion_option(eval_metric: EvalMetric, *names, default=None):
    """Read an option off the criterion, accepting camelCase or snake_case.

    ADK's own configs are inconsistent about this (files written by `adk web`
    are snake_case; the docs use camelCase), so accept both rather than making
    the reader guess.
    """
    criterion = eval_metric.criterion
    if criterion is None:
        return default
    for name in names:
        value = getattr(criterion, name, None)
        if value is not None:
            return value
    return default


def _tool_names(invocation: Optional[Invocation], ignore: set[str]) -> list[str]:
    """The flat list of tool names in one invocation, minus the ignored ones."""
    if invocation is None:
        return []
    calls = get_all_tool_calls(invocation.intermediate_data)
    return [c.name for c in calls if c.name not in ignore]


def _matches(actual: list[str], expected: list[str], match_type: str) -> bool:
    """Compare two name lists under the requested tolerance."""
    if match_type == "EXACT":
        return actual == expected
    if match_type == "ANY_ORDER":
        # Every expected call must appear, as often as expected. Extra calls
        # are allowed; order is not checked.
        remaining = list(actual)
        for name in expected:
            if name not in remaining:
                return False
            remaining.remove(name)
        return True
    # IN_ORDER (default): expected must appear as a subsequence of actual.
    it = iter(actual)
    return all(name in it for name in expected)


def _split_expectations(names: list[str]) -> tuple[list[str], set[str]]:
    """Split expected names into (must appear, must not appear).

    A leading ``!`` marks a prohibition -- see the module docstring.
    """
    required, forbidden = [], set()
    for name in names:
        if name.startswith("!"):
            forbidden.add(name[1:])
        else:
            required.append(name)
    return required, forbidden


def tool_name_trajectory_v1(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: Optional[list[Invocation]],
    conversation_scenario: Optional[ConversationScenario] = None,
) -> EvaluationResult:
    """Score each invocation 1.0 or 0.0 on its tool-call *names*.

    An invocation fails if the required names are not present under the
    configured match type, or if any ``!``-prefixed name was called.
    """
    match_type = str(
        _criterion_option(eval_metric, "matchType", "match_type", default=_DEFAULT_MATCH_TYPE)
    ).upper()
    ignore = set(_criterion_option(eval_metric, "ignoreTools", "ignore_tools", default=[]))

    expected_invocations = expected_invocations or []
    per_invocation: list[PerInvocationResult] = []

    for index, actual in enumerate(actual_invocations):
        expected = expected_invocations[index] if index < len(expected_invocations) else None

        actual_names = _tool_names(actual, ignore)
        required, forbidden = _split_expectations(_tool_names(expected, ignore))

        called_forbidden = sorted(forbidden.intersection(actual_names))
        ok = _matches(actual_names, required, match_type) and not called_forbidden

        per_invocation.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=expected,
                score=1.0 if ok else 0.0,
                eval_status=EvalStatus.PASSED if ok else EvalStatus.FAILED,
            )
        )

    if not per_invocation:
        return EvaluationResult(
            overall_score=None, overall_eval_status=EvalStatus.NOT_EVALUATED
        )

    overall = sum(r.score for r in per_invocation) / len(per_invocation)
    threshold = eval_metric.threshold if eval_metric.threshold is not None else 1.0

    return EvaluationResult(
        overall_score=overall,
        overall_eval_status=(
            EvalStatus.PASSED if overall >= threshold else EvalStatus.FAILED
        ),
        per_invocation_results=per_invocation,
    )
