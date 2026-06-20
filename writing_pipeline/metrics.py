"""Collect the numbers the article asks for from a real run.

ADK streams ``Event`` objects as the pipeline runs. This module watches that
stream and aggregates:

  * tokens      -- summed from ``event.usage_metadata`` across every model call
  * iterations  -- how many drafts the writer produced inside the loop
  * convergence -- whether the critic called exit_loop (vs hitting the cap)
  * drafts      -- captured from ``event.actions.state_delta["draft"]`` in order,
                   so drafts[0] is the first pass and drafts[-1] is the final one
  * cost        -- prompt/output tokens * per-model rates (PRICING below)

None of this lives in the article's snippets -- it's the layer you need to turn
a run into the four blanks in §3.2.
"""

from dataclasses import dataclass, field

# USD per 1,000,000 tokens (input, output). Pricing drifts -- treat these as a
# snapshot and edit them to match current rates before quoting a cost.
#   Gemini 2.5 Flash:  https://ai.google.dev/gemini-api/docs/pricing
#   Claude Sonnet 4.6: https://www.anthropic.com/pricing  ($3 in / $15 out)
PRICING = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "anthropic/claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
}


def _word_count(text: str | None) -> int:
    return len(text.split()) if text else 0


@dataclass
class RunMetrics:
    """Accumulates token/draft/convergence data as events arrive."""

    model_name: str
    max_iterations: int

    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    drafts: list[str] = field(default_factory=list)
    critiques: list[str] = field(default_factory=list)
    topic: str | None = None
    converged_early: bool = False

    def observe(self, event) -> None:
        """Feed one ADK event in. Safe to call on every event of a run."""
        # Token usage rides on the events that carry a model response.
        usage = getattr(event, "usage_metadata", None)
        if usage:
            self.prompt_tokens += usage.prompt_token_count or 0
            self.output_tokens += usage.candidates_token_count or 0
            self.total_tokens += usage.total_token_count or 0

        # output_key writes show up as state deltas.
        actions = getattr(event, "actions", None)
        delta = getattr(actions, "state_delta", None) if actions else None
        if delta:
            if delta.get("topic"):
                self.topic = delta["topic"]
            if "draft" in delta:
                self.drafts.append(delta["draft"])
            if delta.get("critique"):
                self.critiques.append(delta["critique"])

        # A call to exit_loop means the critic decided the draft was good enough.
        for call in event.get_function_calls():
            if call.name == "exit_loop":
                self.converged_early = True

    # --- derived figures -------------------------------------------------

    @property
    def iterations(self) -> int:
        """Number of writer->critic rounds (== drafts produced in the loop)."""
        return len(self.drafts)

    @property
    def cost_usd(self) -> float | None:
        rates = PRICING.get(self.model_name)
        if not rates:
            return None
        return (
            self.prompt_tokens / 1e6 * rates["input"]
            + self.output_tokens / 1e6 * rates["output"]
        )

    @property
    def first_draft_words(self) -> int:
        return _word_count(self.drafts[0]) if self.drafts else 0

    @property
    def final_draft_words(self) -> int:
        return _word_count(self.drafts[-1]) if self.drafts else 0

    # --- reporting -------------------------------------------------------

    def report(self) -> str:
        """A markdown block whose lines mirror the article's blanks."""
        cost = (
            f"${self.cost_usd:.4f}"
            if self.cost_usd is not None
            else "n/a (no pricing for this model -- add it to PRICING)"
        )
        stop = (
            "critic called exit_loop"
            if self.converged_early
            else f"hit max_iterations ({self.max_iterations})"
        )
        return (
            f"# Run report\n\n"
            f"- Model: `{self.model_name}`\n"
            f"- Topic: {self.topic or '(none)'}\n"
            f"- Iterations to convergence: {self.iterations} ({stop})\n"
            f"- Total tokens: {self.total_tokens:,} "
            f"(prompt {self.prompt_tokens:,} / output {self.output_tokens:,})\n"
            f"- Cost: {cost}\n"
            f"- Draft length, first pass vs final: "
            f"{self.first_draft_words} -> {self.final_draft_words} words\n"
        )
