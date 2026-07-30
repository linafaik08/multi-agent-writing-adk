"""Sub-agent evals: the research gate and the critic's verdict contract.

This file is the argument for the programmatic path. Every test here uses
``agent_name=`` to run one sub-agent in isolation, and **``adk eval`` has no
equivalent flag** -- there is no way to target a sub-agent from the CLI.

That matters because the critic-gated research branch is the pipeline's central
claim, and it is invisible from the top. Run through the coordinator, a research
call depends on what the critic happened to say that pass; the behaviour is real
but not reproducible. Seed ``research_directive`` and run the writer alone, and
it becomes a two-line assertion:

    directive set   -> research_agent MUST be called
    directive unset -> research_agent must NOT be called

Note also what cannot be reached this way: ``research_agent`` itself is wrapped
in an ``AgentTool``, not registered as a sub-agent, so ``find_agent`` does not
see it. The agent-as-tool boundary hides it from targeting exactly as it hides
``web_search`` from trajectories.

The second thing the CLI cannot do shows up here too: each case needs a
*different* config, because "did it call the right tool" and "did it emit a
parseable verdict" are different questions. One ``--config_file_path`` per run
cannot express that; a dict in Python can.
"""

from __future__ import annotations

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

from evals.loading import load_eval_config, load_eval_set, only

AGENT_MODULE = "writing_pipeline"

# eval_id -> (agent to run in isolation, config that scores it, what it pins down)
REFINEMENT_CASES = {
    "writer_grounds_when_directive_set": (
        "writer_agent",
        "fast",
        "the research gate, positive half: a directive in state must produce a research call",
    ),
    "writer_skips_research_when_no_directive": (
        "writer_agent",
        "fast",
        "the research gate, negative half: no directive means no research, and no wasted tokens",
    ),
    "critic_emits_parseable_verdict": (
        "critic_agent",
        "critic",
        "the regex contract the whole loop turns on",
    ),
    "critic_flags_factual_gap": (
        "critic_agent",
        "critic_factual",
        "the branch selector: an unsourced number must read as 'factual', not 'stylistic'",
    ),
}


@pytest.mark.parametrize(
    "eval_id, agent_name, config_name",
    [(k, v[0], v[1]) for k, v in REFINEMENT_CASES.items()],
    ids=list(REFINEMENT_CASES),
)
async def test_refinement(eval_id, agent_name, config_name, num_runs):
    await AgentEvaluator.evaluate_eval_set(
        agent_module=AGENT_MODULE,
        eval_set=only(load_eval_set("refinement"), eval_id),
        eval_config=load_eval_config(config_name),
        agent_name=agent_name,
        num_runs=num_runs,
        print_detailed_results=True,
    )


def test_research_agent_is_not_targetable():
    """Pin the observability boundary itself, so it cannot regress silently.

    ``research_agent`` is exposed to the writer through an ``AgentTool``. That
    buys isolation -- it runs in its own Runner with its own session -- and the
    price is that it is neither a sub-agent (so ``agent_name=`` cannot reach it)
    nor visible in the parent's tool trajectory (so only the wrapper's name,
    ``research_agent``, is ever recorded).

    If someone later promotes it to a real sub-agent, this test fails and the
    documented observability boundary needs updating with it.
    """
    from writing_pipeline.agent import root_agent

    assert root_agent.find_agent("writer_agent") is not None
    assert root_agent.find_agent("critic_agent") is not None
    assert root_agent.find_agent("research_agent") is None
