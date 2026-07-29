"""Routing evals: does the coordinator pick the right door?

One pytest node per eval case, so a failure names the branch that broke rather
than reporting "routing failed". This is the first of the three things the
``adk eval`` CLI cannot do -- see ``test_refinement_eval.py`` for the other two.

Scored by ``tool_name_trajectory_v1``, not the built-in
``tool_trajectory_avg_score``. The built-in compares tool *arguments* for exact
equality, and every argument here is LLM-authored prose:

    expected: start_new_piece(question="How are foundation models changing time series forecasting?")
    actual:   start_new_piece(question="How foundation models are changing time-series forecasting")

That is a paraphrase, not a routing bug.
"""

from __future__ import annotations

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

from evals.loading import load_eval_set, only

AGENT_MODULE = "writing_pipeline"

# What each case pins down. Kept beside the ids so a reader of the test file
# does not have to open the JSON to know what broke.
ROUTING_CASES = {
    "route_specific_question": "a specific question goes straight to refinement (route 2)",
    "route_broad_theme": "a broad theme reaches the human-in-the-loop pause (route 1)",
    "route_adjustment": "an instruction with a draft in state revises it (route 3)",
    "route_adjustment_without_draft": "route 3 must NOT fire when there is no draft",
    "route_theme_not_mistaken_for_question": "a sentence-shaped theme is still a theme",
}


# Recovering from a refused route is the model's choice, and it is genuinely
# ambiguous: "make it shorter" with no draft could reasonably become a theme or
# a specific question. The trajectory assertion is therefore unstable, while the
# thing that actually matters -- that adjust_current_draft refuses, seeds no
# critique, and does not transfer -- is pinned deterministically and for free in
# test_routing_guard.py. Kept as a non-strict xfail because the case still earns
# its place: it is what caught the bug in the first place.
_UNSTABLE = {"route_adjustment_without_draft"}


@pytest.mark.parametrize(
    "eval_id",
    [
        pytest.param(
            eval_id,
            marks=(
                pytest.mark.xfail(
                    strict=False,
                    reason="recovery route is the model's choice; the guard itself is pinned in test_routing_guard.py",
                )
                if eval_id in _UNSTABLE
                else ()
            ),
        )
        for eval_id in ROUTING_CASES
    ],
    ids=list(ROUTING_CASES),
)
async def test_routing(eval_id, fast_config, num_runs):
    """Run one routing case and assert its trajectory."""
    await AgentEvaluator.evaluate_eval_set(
        agent_module=AGENT_MODULE,
        eval_set=only(load_eval_set("routing"), eval_id),
        eval_config=fast_config,
        num_runs=num_runs,
        print_detailed_results=True,
    )
