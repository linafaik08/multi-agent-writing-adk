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
    # Seed as critic feedback. Tag it stylistic so the first revision does not
    # fire a research call unless a later critic pass asks for one.
    tool_context.state["critique"] = (
        f"VERDICT: revise\nCATEGORY: stylistic\nFIXES:\n1. {instruction}"
    )
    tool_context.actions.transfer_to_agent = "refinement_agent"
    tool_context.actions.skip_summarization = True
    return {"route": "adjustment", "instruction": instruction}


# --- Human-in-the-loop question selection -----------------------------------

def propose_questions(questions: list[str], tool_context: ToolContext) -> dict:
    """Pause for a human to choose (or edit) one of three candidate questions.

    Advanced tool confirmation: the first call requests confirmation with the candidates as the payload and suspends the run (rendered as a dialog in ``adk web``). On resume, the human's selection/edit arrives on
    ``tool_context.tool_confirmation`` and we write the chosen question to state, then hand off to refinement.

    Args:
      questions: The three candidate questions to offer the human.
    """
    confirmation = tool_context.tool_confirmation
    if confirmation is None:
        tool_context.request_confirmation(
            hint=(
                "Choose one of these questions, or edit/replace it, to write "
                "about. Reply with a payload like "
                '{"selected_index": 0} or {"edited": "your question"}.'
            ),
            payload={"candidates": list(questions), "selected_index": 0},
        )
        return {"status": "awaiting_human_selection", "candidates": list(questions)}

    # Resumed with the human's response.
    payload = confirmation.payload or {}
    chosen = None
    if isinstance(payload, dict):
        if payload.get("edited"):
            chosen = str(payload["edited"]).strip()
        elif payload.get("selected_question"):
            chosen = str(payload["selected_question"]).strip()
        elif payload.get("selected") and isinstance(payload["selected"], str):
            chosen = payload["selected"].strip()
        elif isinstance(payload.get("selected_index"), int):
            idx = payload["selected_index"]
            if 0 <= idx < len(questions):
                chosen = questions[idx]
    if not chosen:
        chosen = questions[0] if questions else ""

    tool_context.state["selected_question"] = chosen
    tool_context.actions.transfer_to_agent = "refinement_agent"
    tool_context.actions.skip_summarization = True
    return {"selected_question": chosen}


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
    tools=[propose_questions],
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
