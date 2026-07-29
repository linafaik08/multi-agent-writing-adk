"""Loading helpers shared by the pytest suite and the notebook.

Everything evaluation-related lives under ``evals/``: the eval sets in
``evals/evalsets/``, the scoring configs in ``evals/configs/``. These helpers
hide the paths so callers can say ``load_eval_set("routing")`` and move on.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = REPO_ROOT / "evals"
EVAL_SET_DIR = EVALS_DIR / "evalsets"
CONFIG_DIR = EVALS_DIR / "configs"
FIXTURE_DIR = EVALS_DIR / "fixtures"


def load_eval_set(name: str):
    """Load ``evals/evalsets/<name>.evalset.json``."""
    from google.adk.evaluation.eval_set import EvalSet

    return EvalSet.model_validate_json(
        (EVAL_SET_DIR / f"{name}.evalset.json").read_text()
    )


def load_eval_config(name: str):
    """Load ``evals/configs/<name>.json``."""
    from google.adk.evaluation.eval_config import EvalConfig

    return EvalConfig.model_validate_json((CONFIG_DIR / f"{name}.json").read_text())


def only(eval_set, eval_id: str):
    """Narrow an eval set to a single case, keeping its id and metadata.

    One pytest node per eval case: a failure then names the branch that broke
    instead of reporting "routing failed".
    """
    narrowed = eval_set.model_copy(deep=True)
    narrowed.eval_cases = [c for c in eval_set.eval_cases if c.eval_id == eval_id]
    if not narrowed.eval_cases:
        raise KeyError(f"no eval case {eval_id!r} in eval set {eval_set.eval_set_id!r}")
    return narrowed


def register_custom_metrics() -> None:
    """Make ``customMetrics`` work under ``AgentEvaluator``.

    ``adk eval`` walks ``eval_config.custom_metrics`` and registers each entry
    before building its eval service. ``AgentEvaluator`` skips that step and
    uses the default registry as-is, so anything driving it -- pytest, a
    notebook -- has to do this first. The registry is a class-level singleton,
    so calling this more than once is harmless.
    """
    # Note where this helper lives: `cli_eval`, not `evaluation`. Custom-metric
    # registration was built for the CLI, which is exactly why the programmatic
    # path does not get it for free.
    from google.adk.cli.cli_eval import get_default_metric_info
    from google.adk.evaluation.custom_metric_evaluator import _CustomMetricEvaluator
    from google.adk.evaluation.metric_evaluator_registry import (
        DEFAULT_METRIC_EVALUATOR_REGISTRY,
    )

    for name, description in [
        ("tool_name_trajectory_v1", "Tool trajectory compared by name only."),
        ("verdict_parseable_v1", "The critic's verdict parses under the production parser."),
        ("style_guardrail_v1", "The response satisfies the deterministic style guardrails."),
    ]:
        DEFAULT_METRIC_EVALUATOR_REGISTRY.register_evaluator(
            get_default_metric_info(metric_name=name, description=description),
            _CustomMetricEvaluator,
        )
