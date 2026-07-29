"""Tier-3 evals: judge the article, don't compare it.

Marked ``judge`` because every case here costs money. The multiplier is worth
stating explicitly, since it is easy to be surprised by:

    cost  ~  rubrics  x  numSamples  x  invocations  x  num_runs

Five rubrics at ``numSamples: 3`` is fifteen judge calls per invocation per run,
before the pipeline's own tokens. ``numSamples`` defaults to **5** in ADK; the
config pins it to 3 on purpose.

Not used here, deliberately: ``response_match_score``. It is ROUGE-1 overlap
against a reference answer, and there is no such thing as *the* correct article.
A rewrite that shares almost no wording with a saved reference can be better
than it. Reference-based scoring is the right instrument for short factual
answers and the wrong one for prose -- so routing gets tier 1, the article gets
tier 3, and nothing in this repo gets tier 2.

Run:
    uv run pytest tests/test_quality_eval.py -m judge
    uv run pytest tests/test_quality_eval.py -m judge --num-runs=3
"""

from __future__ import annotations

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

from evals.loading import load_eval_set, only

AGENT_MODULE = "writing_pipeline"

QUALITY_CASES = {
    "article_quality_specific_question": "a fresh article satisfies every editorial rubric",
    "article_quality_after_adjustment": "a revision must satisfy them too, not just the first draft",
}


@pytest.mark.judge
@pytest.mark.xfail(
    strict=False,
    reason=(
        "MEASURED GAP, not a harness bug. The article currently scores ~0.6 "
        "against the 0.75 rubric threshold: it reads as generic AI prose -- "
        "'remarkable accuracy', 'dramatically reducing', 'democratizes advanced "
        "forecasting' -- with superlatives left unhedged and nothing attributed. "
        "hallucinations_v1 passes; the editorial rubrics are what it misses.\n\n"
        "The threshold stays at 0.75 on purpose. Lowering it to green would "
        "delete the only signal saying the writer prompt needs work. This tier "
        "is a dashboard, not a gate -- it is excluded from CI by the `judge` "
        "marker, and flips to XPASS the moment WRITER_INSTRUCTION improves."
    ),
)
@pytest.mark.parametrize("eval_id", list(QUALITY_CASES), ids=list(QUALITY_CASES))
async def test_article_quality(eval_id, quality_config, num_runs):
    await AgentEvaluator.evaluate_eval_set(
        agent_module=AGENT_MODULE,
        eval_set=only(load_eval_set("quality"), eval_id),
        eval_config=quality_config,
        num_runs=num_runs,
        print_detailed_results=True,
    )
