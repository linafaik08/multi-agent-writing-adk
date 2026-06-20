"""The pipeline itself: three agents, one loop, one sequence.

This is the whole system the article describes. It maps directly onto ADK
primitives:

    theme_agent              -> runs once, picks a topic
    refinement_loop          -> LoopAgent holding writer + critic
        writer_agent         -> drafts / rewrites from topic (+ critique)
        critic_agent         -> reviews; calls exit_loop when good enough
    root_agent               -> SequentialAgent: theme_agent, then the loop

State flows through ``output_key``: each agent writes its result into shared
session state under that key, and the next agent reads it via instruction
templating ({topic}, {draft}, {critique?}). See prompts.py.
"""

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.tools.tool_context import ToolContext

from . import prompts
from .config import MAX_ITERATIONS, MODEL


def exit_loop(tool_context: ToolContext) -> dict:
    """Call this when the draft is good enough to publish.

    Setting ``escalate`` breaks out of the enclosing LoopAgent. Setting
    ``skip_summarization`` stops ADK from spending one more model call turning
    the (empty) tool result into prose -- the critic has nothing left to say
    once it decides to stop.
    """
    tool_context.actions.escalate = True
    tool_context.actions.skip_summarization = True
    return {}


theme_agent = LlmAgent(
    name="theme_agent",
    model=MODEL,
    instruction=prompts.THEME_INSTRUCTION,
    output_key="topic",
)

writer_agent = LlmAgent(
    name="writer_agent",
    model=MODEL,
    instruction=prompts.WRITER_INSTRUCTION,
    output_key="draft",
)

critic_agent = LlmAgent(
    name="critic_agent",
    model=MODEL,
    instruction=prompts.CRITIC_INSTRUCTION,
    tools=[exit_loop],
    output_key="critique",
)

# The loop holds the writer and critic. It runs them in order, round after
# round, until the critic calls exit_loop or MAX_ITERATIONS is reached --
# whichever comes first.
refinement_loop = LoopAgent(
    name="refinement_loop",
    sub_agents=[writer_agent, critic_agent],
    max_iterations=MAX_ITERATIONS,
)

# The sequence runs the theme agent once, then hands off to the loop.
root_agent = SequentialAgent(
    name="writing_pipeline",
    sub_agents=[theme_agent, refinement_loop],
)
