"""Central place for every runtime knob.

The point of this module is the pipeline's "model-agnostic" claim: swapping the
model the agents run on is a one-line config change here (or a single env var),
with no edit to ``agent.py``. ``MODEL`` is what the agents receive; ``MODEL_NAME``
is the plain string used for the pricing lookup in ``metrics.py``.
"""

import os

from google.adk.models.lite_llm import LiteLlm

# gemini (default) | claude
PROVIDER = os.getenv("MODEL_PROVIDER", "gemini").lower()

if PROVIDER == "claude":
    # Routed through LiteLlm -> Anthropic. Needs ANTHROPIC_API_KEY.
    MODEL_NAME = os.getenv("CLAUDE_MODEL", "anthropic/claude-sonnet-4-6")
    MODEL = LiteLlm(model=MODEL_NAME)
else:
    # Native Gemini via Google AI Studio. Needs GOOGLE_API_KEY +
    # GOOGLE_GENAI_USE_VERTEXAI=FALSE. A plain string model id is all ADK needs.
    MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    MODEL = MODEL_NAME

# Hard cap on the writer <-> critic loop. RefinementAgent also stops early when
# the critic approves, so this is the worst case, not the typical case.
MAX_ITERATIONS = int(os.getenv("LOOP_MAX_ITERATIONS", "3"))

# --- Style guardrails -------------------------------------------------------
# Thresholds for the deterministic style detector that runs as the writer's
# after_model_callback. The callback only measures; the critic folds the
# violations into its feedback and the writer rephrases on the next pass.
SENTENCE_WORD_CEILING = int(os.getenv("SENTENCE_WORD_CEILING", "25"))
DRAFT_WORD_MIN = int(os.getenv("DRAFT_WORD_MIN", "180"))
DRAFT_WORD_MAX = int(os.getenv("DRAFT_WORD_MAX", "220"))

# --- Research search --------------------------------------------------------
# The research agent grounds factual claims with a real web search. Search is a
# plain Python function, so it stays model-agnostic (it never touches the LLM
# provider). Default is keyless DuckDuckGo; set SEARCH_PROVIDER=tavily plus
# TAVILY_API_KEY to route through Tavily instead.
SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "duckduckgo").lower()
SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "4"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
