"""A deterministic style detector wired as the writer's ``after_model_callback``.

The division of labour is the whole point: this callback only *measures and
records*. It never edits the prose, never calls an LLM, and always returns
``None`` (so it never short-circuits the model). It writes a ``style_report``
into session state; the critic reads that report and folds the violations into
its feedback, and the writer rephrases on the next pass. Detection is a cheap
synchronous hook; rephrasing needs a model, so it stays with the agent.
"""

import re

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse

from .config import DRAFT_WORD_MAX, DRAFT_WORD_MIN, SENTENCE_WORD_CEILING

# Naive "to be + past participle" passive-voice heuristic. Deliberately simple:
# it flags candidates for the critic to weigh, it is not a grammar checker.
_PASSIVE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(\w+ed|done|made|seen|known|built|"
    r"shown|given|taken|held)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _extract_text(llm_response: LlmResponse) -> str | None:
    """Pull plain text out of an LlmResponse, or None if this isn't a finished
    text turn (e.g. a tool-call round-trip or a streaming chunk)."""
    if llm_response is None or llm_response.partial:
        return None
    content = llm_response.content
    if content is None or not content.parts:
        return None
    texts = [p.text for p in content.parts if getattr(p, "text", None)]
    # If the model is calling a tool (no text parts), there is nothing to score.
    if not texts:
        return None
    return "\n".join(texts).strip() or None


def measure_style(draft: str) -> dict:
    """Measure a draft against the style thresholds. Pure: no ADK, no I/O.

    Kept separate from the callback so the same measurements can run anywhere
    a plain string is available -- notably the ``style_guardrail_v1`` eval
    metric, which scores the writer's final response. The metric and the
    guardrail cannot drift apart because they are the same function.
    """
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(draft) if s.strip()]
    long_sentences = [
        s.strip() for s in sentences if len(s.split()) > SENTENCE_WORD_CEILING
    ]
    total_words = len(draft.split())
    em_dashes = draft.count("—")  # em dash
    passive_hits = [m.group(0) for m in _PASSIVE_RE.finditer(draft)]

    length_ok = DRAFT_WORD_MIN <= total_words <= DRAFT_WORD_MAX

    return {
        "total_words": total_words,
        "length_ok": length_ok,
        "length_target": [DRAFT_WORD_MIN, DRAFT_WORD_MAX],
        "long_sentences": long_sentences,
        "sentence_word_ceiling": SENTENCE_WORD_CEILING,
        "em_dash_count": em_dashes,
        "passive_voice_candidates": passive_hits,
    }


def style_detector(
    callback_context: CallbackContext, llm_response: LlmResponse
) -> None:
    """after_model_callback: measure the draft and record a style_report.

    Returns None unconditionally -- it observes, it does not rewrite.
    """
    draft = _extract_text(llm_response)
    if not draft:
        return None

    # Delta-aware: mutating callback_context.state records a state_delta the
    # critic, the plugin, and the runner all see.
    callback_context.state["style_report"] = measure_style(draft)
    return None
