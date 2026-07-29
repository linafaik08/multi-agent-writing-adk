"""The one eval that nobody scripted.

Every other eval set in this repo replays a fixed conversation. This one hands
the user's side to a model: ``conversation_scenario`` gives it a starting
prompt, a plan and a persona, and it generates each next turn from the plan and
the history so far.

That buys the thing fixed cases cannot cover. The plan's fourth step changes the
audience mid-conversation, and the correct behaviour on that turn depends on
what was said two turns earlier -- there is no trajectory to record, because the
trajectory is different every run.

Two metrics, deliberately:

* ``multi_turn_task_success_v1`` scores the **agent**.
* ``per_turn_user_simulator_quality_v1`` scores the **simulator**. The simulator
  is another model, and an eval you cannot trust the user side of is not an
  eval. This is what turns "its behaviour must be inspected" from advice into a
  number.

**A simulated user cannot answer a confirmation dialog.** This is worth knowing
before writing a scenario, because the failure is a deadlock rather than an
error. The first version of this scenario opened with "Write something about
quantum computing" -- a broad theme, so the coordinator routed to the theme
agent, which proposed three questions and paused for a human. The simulator
replies in *text*; resuming a tool confirmation needs a ``FunctionResponse``
carrying an id generated at runtime. Neither side could move, and the run burned
six turns of "I'm waiting for the article" against "here are three questions".

So the same limitation that stops a static eval case from expressing the HITL
*resume* also stops a simulated one. The scenario now opens with a specific
question, which routes straight to refinement and never reaches the pause. The
pause itself is covered by ``route_broad_theme``; the resume is covered by
``test_pipeline_state.py``.

The most expensive thing in the repo: turns x rubrics x numSamples, plus the
pipeline's own tokens for every turn. Marked both `judge` and `live`.
"""

from __future__ import annotations

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

from evals.loading import load_eval_config, load_eval_set


@pytest.mark.judge
@pytest.mark.live
@pytest.mark.xfail(
    strict=False,
    reason=(
        "Non-strict because the judge tier is a measurement, not a gate.\n\n"
        "Worth knowing what this case taught: with maxAllowedInvocations at 6 "
        "against a 5-step plan, per_turn_user_simulator_quality_v1 scored 0.333 "
        "and 0.667 on different runs while the *agent* metric passed cleanly. "
        "The simulator was being cut off mid-plan, and the metric correctly "
        "scored that as the simulator failing to follow its own plan. Raising "
        "the limit to 8 makes it pass.\n\n"
        "So the stop condition and the simulator-quality metric interact, and a "
        "low limit looks exactly like a bad simulator. Note also which metric "
        "moved: the one scoring the *simulator*, not the agent -- the user side "
        "of a simulated eval is itself a model, which is precisely why it is "
        "worth scoring separately.\n\n"
        "Left non-strict: judge scores still vary run to run. Raise --num-runs "
        "to average rather than gambling on one sample."
    ),
)
async def test_audience_switch_mid_conversation():
    await AgentEvaluator.evaluate_eval_set(
        agent_module="writing_pipeline",
        eval_set=load_eval_set("simulation"),
        eval_config=load_eval_config("simulation"),
        num_runs=1,
        print_detailed_results=True,
    )


def test_scenario_and_conversation_are_mutually_exclusive():
    """Free, and it pins the schema rule 2.1 introduces.

    An EvalCase carries a recorded ``conversation`` or a
    ``conversation_scenario``, never both -- ADK validates this. Worth a test
    because it is the structural difference between a replayed case and a
    simulated one.
    """
    import pydantic
    from google.adk.evaluation.eval_case import EvalCase

    simulated = load_eval_set("simulation").eval_cases[0]
    assert simulated.conversation is None
    assert simulated.conversation_scenario is not None

    recorded = load_eval_set("routing").eval_cases[0]
    assert recorded.conversation is not None
    assert recorded.conversation_scenario is None

    with pytest.raises(pydantic.ValidationError):
        EvalCase.model_validate(
            {
                "eval_id": "both_at_once",
                "conversation": recorded.conversation[0].model_dump(),
                "conversation_scenario": simulated.conversation_scenario.model_dump(),
            }
        )
