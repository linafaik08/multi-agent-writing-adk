"""The pipeline: a front-door coordinator over a custom refinement loop.

This extends the original three-agent pipeline (theme -> writer <-> critic) with six advanced ADK concepts, while keeping the three core agents and the model swap intact. Each concept lives in its own module; this file wires them together.

    coordinator (LlmAgent, root)            -- dynamic delegation (LLM routing)
      routes by transfer_to_agent to one of:
        theme_agent          -- human-in-the-loop question selection
        refinement_agent     -- custom BaseAgent orchestration
            writer_agent     -- holds the research agent as a tool,
                                 measured by a style callback
            critic_agent     -- emits a structured verdict + category
    App(root_agent, plugins=[MetricsPlugin])  -- plugin-collected metrics

Two top-level objects are exported:
  * ``root_agent`` -- the coordinator, what ``adk web`` discovers (no plugins).
  * ``app``        -- the App with the metrics plugin, what the CLI/runner drive.

State flows through ``output_key`` and explicit ``state_delta`` events. Routing boundaries live in the agents' ``description`` fields (read by the coordinator's LLM), not in their instructions.
"""

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.tools import request_input
from google.adk.tools.tool_context import ToolContext

from . import prompts
from .config import MAX_ITERATIONS, MODEL
from .guardrails import style_detector
from .orchestration import RefinementAgent
from .plugins import MetricsPlugin
from .research import research_tool


# --- Coordinator routing tools ----------------------------------------------
# Each tool records intent in state and sets the transfer target on its actions,
# so one call both seeds state and hands off control. Transfer means control
# does NOT return here -- the deliberate contrast with the research AgentTool.

def start_from_theme(theme: str, tool_context: ToolContext) -> dict:
    """Route a broad/vague theme to the theme agent for question selection.

    Args:
      theme: The broad theme or field the user named (e.g. 'volcanoes').
    """
    tool_context.state["theme"] = theme
    tool_context.actions.transfer_to_agent = "theme_agent"
    tool_context.actions.skip_summarization = True
    return {"route": "theme_selection", "theme": theme}


def start_new_piece(question: str, tool_context: ToolContext) -> dict:
    """Route an already-specific question straight into refinement (new piece).

    Args:
      question: The specific, concrete question the article should answer.
    """
    tool_context.state["selected_question"] = question
    tool_context.actions.transfer_to_agent = "refinement_agent"
    tool_context.actions.skip_summarization = True
    return {"route": "new_piece", "selected_question": question}


def adjust_current_draft(instruction: str, tool_context: ToolContext) -> dict:
    """Route an adjustment of the existing draft into refinement.

    Seeds the user's instruction as the critic's initial feedback so the writer revises the current draft instead of starting over. Only valid when a draft already exists.

    Args:
      instruction: The user's adjustment, verbatim (e.g. 'make it shorter').
    """
    # Guard the precondition in code, not only in the instruction.
    #
    # COORDINATOR_INSTRUCTION already says "if there is no draft, never choose
    # route 3" -- and the routing eval caught the model doing it anyway on
    # "make it shorter" with empty state. A prompt is a request; this is a
    # guarantee. Refusing without setting `transfer_to_agent` leaves the
    # coordinator in control, so it can pick a valid route instead.
    if not (tool_context.state.get("draft") or "").strip():
        return {
            "error": "no_draft",
            "message": (
                "There is no draft to adjust. Use `start_from_theme` for a broad "
                "theme, or `start_new_piece` for a specific question."
            ),
        }

    # Seed as critic feedback. Tag it stylistic so the first revision does not
    # fire a research call unless a later critic pass asks for one.
    tool_context.state["critique"] = (
        f"VERDICT: revise\nCATEGORY: stylistic\nFIXES:\n1. {instruction}"
    )
    tool_context.actions.transfer_to_agent = "refinement_agent"
    tool_context.actions.skip_summarization = True
    return {"route": "adjustment", "instruction": instruction}


# --- Human-in-the-loop question selection -----------------------------------
#
# Two tools plus one of ADK's own, in sequence:
#
#   propose_questions(questions)  -- record the candidates in state
#   adk_request_input(...)        -- ADK's long-running tool: pause, ask, resume
#   select_question(choice)       -- resolve the answer, seed state, hand off
#
# The middle step used to be ``request_confirmation``, and that was a design
# error worth recording. ``request_confirmation`` is a *yes/no* primitive: its
# reply is ``{"confirmed": bool}``, so the UI can only offer Confirm and
# Reject. Asked to "pick one of three", a human running ``adk web`` had no way
# to say "the second one" -- confirming silently accepted the first. The
# feature read as working in every test and was unusable in the browser.
#
# ``request_input`` takes a ``response_schema``, which is what gives the client
# something to render a real choice with, and what makes "or write your own"
# expressible at all.


def propose_questions(questions: list[str], tool_context: ToolContext) -> dict:
    """Record the candidate questions so a human can choose between them.

    Deliberately does not pause. It stores the candidates in state so
    ``select_question`` can resolve an answer like "1" back to the exact text,
    without trusting the model to copy it faithfully.

    Args:
      questions: The three candidate questions to offer the human.
    """
    candidates = [q.strip() for q in questions if q and q.strip()]
    tool_context.state["candidates"] = candidates
    return {
        "candidates": candidates,
        "next_step": (
            "Call adk_request_input to ask the human which one to write about, "
            "then call select_question with their answer."
        ),
    }


def select_question(choice: str, tool_context: ToolContext) -> dict:
    """Resolve the human's answer to a question, then hand off to refinement.

    ``choice`` is whatever the human said. Two forms are accepted, and the
    resolution is done here in Python rather than by the model:

      * an index -- "0", "2", or 1-based "1", "3" -- resolved against the
        candidates recorded by ``propose_questions``
      * anything else -- treated as the question the human wrote themselves

    Args:
      choice: The human's answer, verbatim.
    """
    candidates = tool_context.state.get("candidates") or []
    answer = (choice or "").strip()

    chosen, how = None, "edited"
    if answer.isdigit() and candidates:
        index = int(answer)
        if 0 <= index < len(candidates):
            chosen, how = candidates[index], "index"
        elif 1 <= index <= len(candidates):
            # Humans reading a numbered list often count from 1.
            chosen, how = candidates[index - 1], "index"
    if chosen is None:
        chosen = answer

    if not chosen:
        # Never invent a question, and never silently default to the first one
        # -- that was the old bug. Ask again instead.
        return {
            "error": "no_choice",
            "message": "No question was chosen. Ask the human again with adk_request_input.",
        }

    tool_context.state["selected_question"] = chosen
    tool_context.actions.transfer_to_agent = "refinement_agent"
    tool_context.actions.skip_summarization = True
    return {"selected_question": chosen, "resolved_by": how}


# --- The agents ------------------------------------------------------------

theme_agent = LlmAgent(
    name="theme_agent",
    model=MODEL,
    description=(
        "Turns a broad, vague theme into one specific article question by "
        "proposing three candidates and letting a human pick or edit one. The "
        "destination for a broad field, not an already-specific question."
    ),
    instruction=prompts.THEME_INSTRUCTION,
    # request_input is ADK's own long-running tool: calling it suspends the run
    # until a client answers. Unlike request_confirmation it carries a
    # response_schema, so the human can pick an option rather than only
    # approving one.
    tools=[propose_questions, request_input, select_question],
)

writer_agent = LlmAgent(
    name="writer_agent",
    model=MODEL,
    description="Drafts and rewrites the article from the question and critique.",
    instruction=prompts.WRITER_INSTRUCTION,
    tools=[research_tool],  # research available, gated by the orchestrator
    after_model_callback=style_detector,  # deterministic style report
    output_key="draft",
)

critic_agent = LlmAgent(
    name="critic_agent",
    model=MODEL,
    description="Reviews the draft and emits a structured approve/revise verdict.",
    instruction=prompts.CRITIC_INSTRUCTION,
    output_key="critique",
)

# Custom orchestration replaces a plain LoopAgent.
refinement_agent = RefinementAgent(
    name="refinement_agent",
    writer=writer_agent,
    critic=critic_agent,
    max_iterations=MAX_ITERATIONS,
)

# The front door. Owns no writing logic; only routes.
coordinator = LlmAgent(
    name="coordinator",
    model=MODEL,
    description="Front-door router for the writing pipeline.",
    instruction=prompts.COORDINATOR_INSTRUCTION,
    tools=[start_from_theme, start_new_piece, adjust_current_draft],
    sub_agents=[theme_agent, refinement_agent],
)

# Discovered by ``adk web`` (no plugins run there -- see README caveat).
root_agent = coordinator

# The App holds the root agent and the metrics plugin. The CLI and
# the project runner drive this, so the plugin is active for them.
app = App(
    name="writing_pipeline",
    root_agent=coordinator,
    plugins=[MetricsPlugin()],
)
