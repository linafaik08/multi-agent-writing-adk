"""Collect the numbers the article asks for from a real run.

This module is the *accumulator*. In the extended pipeline it is fed by
``MetricsPlugin`` rather than by a hand-rolled loop in the runner:

  * tokens      -- added from each model call's ``usage_metadata`` (plugin's
                   ``after_model_callback``), so every agent and every model
                   call is counted globally.
  * drafts      -- captured from ``state_delta["draft"]`` in order, so drafts[0]
                   is the first pass and drafts[-1] is the final one.
  * iterations  -- the RefinementAgent emits an ``iterations`` marker; we fall
                   back to ``len(drafts)`` if it is absent.
  * convergence -- the RefinementAgent emits ``converged_early`` (True when the
                   critic approved, vs hitting the cap). This replaces the old
                   exit_loop signal.
  * cost        -- prompt/output tokens * per-model rates (PRICING below).

The split of ``add_usage`` (tokens) from ``observe_event`` (state) keeps token
counting on the model-call hook and avoids double counting events.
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
    """Accumulates token/draft/convergence data as a run streams."""

    model_name: str
    max_iterations: int

    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    drafts: list[str] = field(default_factory=list)
    critiques: list[str] = field(default_factory=list)
    topic: str | None = None
    converged_early: bool = False
    _iterations_marker: int | None = None

    # --- ingestion (called by MetricsPlugin) -----------------------------

    def add_usage(self, usage) -> None:
        """Add one model call's token usage. Safe to call on every call."""
        if not usage:
            return
        self.prompt_tokens += usage.prompt_token_count or 0
        self.output_tokens += usage.candidates_token_count or 0
        self.total_tokens += usage.total_token_count or 0

    def observe_event(self, event) -> None:
        """Capture state writes (drafts, critiques, topic, convergence markers).

        Token usage is intentionally NOT read here -- it comes from add_usage on
        the model-call hook, so events never double-count tokens.
        """
        actions = getattr(event, "actions", None)
        delta = getattr(actions, "state_delta", None) if actions else None
        if not delta:
            return
        # The chosen question (or the legacy topic) is what the article was about.
        if delta.get("selected_question"):
            self.topic = delta["selected_question"]
        elif delta.get("topic"):
            self.topic = delta["topic"]
        if "draft" in delta:
            self.drafts.append(delta["draft"])
        if delta.get("critique"):
            self.critiques.append(delta["critique"])
        if "converged_early" in delta:
            self.converged_early = bool(delta["converged_early"])
        if "iterations" in delta:
            self._iterations_marker = delta["iterations"]

    # --- derived figures -------------------------------------------------

    @property
    def iterations(self) -> int:
        """Writer->critic rounds. Prefers the orchestrator's marker; falls back
        to the number of drafts produced."""
        if self._iterations_marker is not None:
            return self._iterations_marker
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
            "critic approved"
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
