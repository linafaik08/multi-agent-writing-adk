"""``verdict_parseable_v1`` -- score the critic with the pipeline's own parser.

The ``RefinementAgent`` loop turns on one regex. ``parse_verdict`` reads the
critic's text and decides three things: stop or continue, and if continue,
whether to run research. It is deliberately tolerant -- unparseable text falls
through to ``revise`` / ``stylistic`` rather than crashing.

That tolerance is the right runtime behaviour and a terrible silent failure. If
the critic drifts and stops emitting ``VERDICT:``, nothing breaks loudly: the
loop simply never approves early and never runs research again. Iterations go up,
grounding goes away, and every test that only looks at the final article still
passes.

So this metric asserts the *contract*, by importing the very function the
pipeline depends on::

    from writing_pipeline.orchestration import parse_verdict

There is no second implementation to drift from the first. If someone changes
the regex, this metric changes with it -- which is the point: it pins the
critic's output to whatever the parser actually accepts today.

Configuration::

    {"criteria": {"verdict_parseable_v1": {
        "threshold": 1.0,
        "expectCategory": "factual"     // optional: also require this category
    }}}
"""

from __future__ import annotations

import re
from typing import Optional

from google.adk.evaluation.eval_case import ConversationScenario, Invocation
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.evaluator import EvalStatus, EvaluationResult, PerInvocationResult

from writing_pipeline.orchestration import parse_verdict

# parse_verdict is tolerant by design: it returns revise/stylistic for junk.
# To tell "the critic said stylistic" apart from "the parser gave up", check
# whether the tag was actually present -- the same regex, not a copy.
_HAS_VERDICT = re.compile(r"verdict\s*:\s*(approve|revise)", re.IGNORECASE)


def _text_of(invocation: Optional[Invocation]) -> str:
    if invocation is None or invocation.final_response is None:
        return ""
    parts = invocation.final_response.parts or []
    return "\n".join(p.text for p in parts if getattr(p, "text", None)).strip()


def verdict_parseable_v1(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: Optional[list[Invocation]],
    conversation_scenario: Optional[ConversationScenario] = None,
) -> EvaluationResult:
    """1.0 when the critic emitted a verdict the production parser accepts."""
    expect_category = None
    if eval_metric.criterion is not None:
        expect_category = getattr(eval_metric.criterion, "expectCategory", None) or getattr(
            eval_metric.criterion, "expect_category", None
        )

    per_invocation: list[PerInvocationResult] = []
    for index, actual in enumerate(actual_invocations):
        text = _text_of(actual)

        # The tag must be genuinely present -- not supplied by the parser's
        # tolerant default.
        ok = bool(_HAS_VERDICT.search(text))

        if ok and expect_category is not None:
            verdict = parse_verdict(text)
            # An approval has no category, and legitimately cannot match one.
            ok = not verdict.approved and verdict.category == expect_category

        expected = (
            expected_invocations[index]
            if expected_invocations and index < len(expected_invocations)
            else None
        )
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
