"""``style_guardrail_v1`` -- score the draft with the pipeline's own guardrail.

The pipeline already measures every draft: ``style_detector`` runs as the
writer's ``after_model_callback`` and writes a ``style_report`` into session
state. Length, long sentences, em dashes, passive-voice candidates -- all of it
is computed on every pass, deterministically and for free.

None of it is visible to an eval metric. Metrics see invocations (user content,
final response, tool calls); they do not see session state, and
``EvalCase.final_session_state`` is declared in the schema but read by nothing
in ADK 2.3.0.

The workaround is to re-run the measurements on the final response, using the
same function the callback uses::

    from writing_pipeline.guardrails import measure_style

Same code, same thresholds from ``config.py``, so the metric cannot disagree
with the guardrail. What is lost is *when*: the callback sees every draft, this
sees only the last one. That is the honest trade, and it is why
``test_pipeline_state.py`` still asserts ``style_report`` directly.

Scoring is the fraction of checks passed, so a near miss reads differently from
a disaster::

    {"criteria": {"style_guardrail_v1": {
        "threshold": 1.0,
        "checks": ["length", "sentence_length"]   // optional subset
    }}}
"""

from __future__ import annotations

from typing import Optional

from google.adk.evaluation.eval_case import ConversationScenario, Invocation
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.evaluator import EvalStatus, EvaluationResult, PerInvocationResult

from writing_pipeline.guardrails import measure_style

# Every check this metric knows how to run, as name -> (report -> bool).
# `em_dashes` and `passive_voice` are available but off by default: they are
# signals for the critic to weigh, not pass/fail rules.
_CHECKS = {
    "length": lambda r: r["length_ok"],
    "sentence_length": lambda r: not r["long_sentences"],
    "em_dashes": lambda r: r["em_dash_count"] == 0,
    "passive_voice": lambda r: not r["passive_voice_candidates"],
}
_DEFAULT_CHECKS = ["length", "sentence_length"]


def _text_of(invocation: Optional[Invocation]) -> str:
    if invocation is None or invocation.final_response is None:
        return ""
    parts = invocation.final_response.parts or []
    return "\n".join(p.text for p in parts if getattr(p, "text", None)).strip()


def style_guardrail_v1(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: Optional[list[Invocation]],
    conversation_scenario: Optional[ConversationScenario] = None,
) -> EvaluationResult:
    """Fraction of style checks the final response passes."""
    requested = _DEFAULT_CHECKS
    if eval_metric.criterion is not None:
        configured = getattr(eval_metric.criterion, "checks", None)
        if configured:
            requested = list(configured)

    unknown = [c for c in requested if c not in _CHECKS]
    if unknown:
        raise ValueError(
            f"style_guardrail_v1: unknown check(s) {unknown}; "
            f"available: {sorted(_CHECKS)}"
        )

    per_invocation: list[PerInvocationResult] = []
    for index, actual in enumerate(actual_invocations):
        text = _text_of(actual)
        if not text:
            score = 0.0
        else:
            report = measure_style(text)
            passed = sum(1 for c in requested if _CHECKS[c](report))
            score = passed / len(requested)

        expected = (
            expected_invocations[index]
            if expected_invocations and index < len(expected_invocations)
            else None
        )
        per_invocation.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=expected,
                score=score,
                eval_status=EvalStatus.PASSED if score >= 1.0 else EvalStatus.FAILED,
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
