"""Token/cost/length aggregation as an ADK plugin.

The old design wired ``metrics.observe(event)`` by hand inside the runner's
event loop. A ``BasePlugin`` registers once on the ``App`` and collects usage
*globally* -- across every agent (coordinator, theme, writer, critic, research)
and every model call -- through the framework's own lifecycle hooks. The runner
no longer has to know anything about metrics.

The plugin is observe-only: every hook returns ``None`` and never mutates the
run. It owns a fresh ``RunMetrics`` per run (reset in ``before_run_callback``).

CAVEAT: plugins do not run under ``adk web``. The metrics report therefore
appears under the CLI and the project's own runner, not the web UI. That is
expected, not a bug -- see the README.
"""

from google.adk.plugins.base_plugin import BasePlugin

from .config import MAX_ITERATIONS, MODEL_NAME
from .metrics import RunMetrics


class MetricsPlugin(BasePlugin):
    """Collects RunMetrics across the whole App via lifecycle hooks."""

    def __init__(self, name: str = "metrics") -> None:
        super().__init__(name=name)
        self.metrics = RunMetrics(
            model_name=MODEL_NAME, max_iterations=MAX_ITERATIONS
        )

    async def before_run_callback(self, *, invocation_context) -> None:
        """Start each run with a clean accumulator."""
        self.metrics = RunMetrics(
            model_name=MODEL_NAME, max_iterations=MAX_ITERATIONS
        )
        return None

    async def after_model_callback(self, *, callback_context, llm_response) -> None:
        """Count tokens from every model call, for every agent."""
        if llm_response is not None:
            self.metrics.add_usage(getattr(llm_response, "usage_metadata", None))
        return None

    async def on_event_callback(self, *, invocation_context, event) -> None:
        """Capture state writes: drafts, critiques, topic, convergence markers."""
        self.metrics.observe_event(event)
        return None
