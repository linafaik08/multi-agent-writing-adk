"""Central place for every runtime knob.

The point of this module is the article's "model-agnostic" claim: swapping the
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

# Hard cap on the writer <-> critic loop. The loop also exits early when the
# critic calls exit_loop, so this is the worst case, not the typical case.
MAX_ITERATIONS = int(os.getenv("LOOP_MAX_ITERATIONS", "3"))
