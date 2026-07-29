"""A custom ``RefinementAgent`` that replaces the LoopAgent.

A LoopAgent runs its sub-agents in a fixed order until something escalates. That
cannot express the branch we want: *after* the critic speaks, do a research pass
only when the dominant weakness is factual. RefinementAgent subclasses
``BaseAgent`` and writes that orchestration by hand:

    writer  (first pass: no research)
    critic  -> structured verdict (approve | revise + category)
    if approve: stop
    if factual:   set research_directive, writer grounds + rewrites
    if stylistic: writer rewrites directly
    ... until the critic approves or MAX_ITERATIONS is hit.

Research is *gated here*, not by the writer. The tool lives on the writer,
but only this orchestrator decides when a research-driven rewrite happens -- by
setting ``research_directive`` in state. The writer's instruction keys off that
directive. This wires the research tool and the orchestration together.

The verdict is parsed from tagged text rather than an ``output_schema`` so it
works identically on Gemini and Claude (the model-agnostic constraint).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.genai import types


@dataclass
class Verdict:
    approved: bool
    category: str  # "factual" | "stylistic"
    feedback: str


_VERDICT_RE = re.compile(r"verdict\s*:\s*(approve|revise)", re.IGNORECASE)
_CATEGORY_RE = re.compile(r"category\s*:\s*(factual|stylistic)", re.IGNORECASE)


def parse_verdict(critique: str | None) -> Verdict:
    """Tolerantly parse the critic's tagged response.

    Defaults to ``revise`` / ``stylistic`` when the text is missing or
    unparseable -- the safe failure mode, since it never auto-approves on
    garbage and never triggers a research call without a clear factual signal.
    """
    text = critique or ""
    verdict_match = _VERDICT_RE.search(text)
    approved = bool(verdict_match) and verdict_match.group(1).lower() == "approve"
    if approved:
        return Verdict(approved=True, category="", feedback="")

    category_match = _CATEGORY_RE.search(text)
    category = category_match.group(1).lower() if category_match else "stylistic"
    return Verdict(approved=False, category=category, feedback=text.strip())


class RefinementAgent(BaseAgent):
    """Writer/critic loop with a conditional, critic-gated research branch."""

    writer: LlmAgent
    critic: LlmAgent
    max_iterations: int

    def __init__(
        self,
        name: str,
        writer: LlmAgent,
        critic: LlmAgent,
        max_iterations: int,
    ) -> None:
        super().__init__(
            name=name,
            description=(
                "Drafts and refines the article through writer/critic rounds, "
                "running research only when the critic flags a factual gap. The "
                "destination for a specific question or an adjustment to an "
                "existing draft."
            ),
            writer=writer,
            critic=critic,
            max_iterations=max_iterations,
            sub_agents=[writer, critic],
        )

    def _state_event(self, **delta) -> Event:
        """Emit a state change so sub-agents (and the metrics plugin) see it.

        Mutating state through an event keeps the change durable and visible in
        ``state_delta``, rather than only living on the in-memory session.
        """
        return Event(
            author=self.name,
            actions=EventActions(state_delta=delta),
        )

    async def _run_async_impl(self, ctx: InvocationContext):
        converged = False
        iterations = 0

        # Start clean: no research on the first pass.
        yield self._state_event(research_directive="")

        for _ in range(self.max_iterations):
            # --- writer pass (grounds via research only if directive is set) ---
            async for event in self.writer.run_async(ctx):
                yield event

            # --- critic pass: structured verdict into state["critique"] -------
            async for event in self.critic.run_async(ctx):
                yield event

            iterations += 1
            verdict = parse_verdict(ctx.session.state.get("critique"))

            if verdict.approved:
                converged = True
                break

            # Branch on the dominant weakness for the *next* writer pass.
            if verdict.category == "factual":
                # Hand the writer a directive; its instruction will call the
                # research tool to ground the flagged claim, then rewrite.
                yield self._state_event(research_directive=verdict.feedback)
            else:
                # Stylistic: rewrite directly, no research.
                yield self._state_event(research_directive="")

        # Record convergence for the report, and clear the directive.
        yield self._state_event(
            research_directive="",
            iterations=iterations,
            converged_early=converged,
        )

        # Finish on the article, not on the critique.
        #
        # The loop's last sub-agent is the critic, so without this the
        # invocation's final response is the verdict text -- "VERDICT: approve".
        # That is wrong twice over: a user in `adk web` sees a review instead of
        # their article, and every final-response metric (rubrics,
        # hallucinations, response_match) scores the verdict rather than the
        # prose. The quality eval set found this by scoring 0.0 on a perfectly
        # good article.
        draft = ctx.session.state.get("draft")
        if draft:
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=draft)]),
            )
