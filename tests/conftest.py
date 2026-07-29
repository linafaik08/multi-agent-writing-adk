"""Shared fixtures for the eval suite.

Three jobs:

1. **Register the custom metrics.** ``adk eval`` does this itself; the
   ``AgentEvaluator`` used from pytest does not. Without the fixture below,
   every pytest-driven eval that names a custom metric dies with a
   ``NotFoundError``. This is the single most confusing thing about the
   programmatic path.
2. **Stub the web search** unless ``--live-search`` is passed, so the suite is
   deterministic, free, and offline in CI.
3. **Load the eval sets and configs** so the test files stay about assertions.
"""

from __future__ import annotations

import json
import os

import pytest
from dotenv import load_dotenv

from evals.loading import FIXTURE_DIR, REPO_ROOT, load_eval_config, register_custom_metrics

load_dotenv(REPO_ROOT / ".env")


# --- options ----------------------------------------------------------------


def pytest_addoption(parser):
    parser.addoption(
        "--live-search",
        action="store_true",
        default=False,
        help="Let the research agent hit the real web instead of the canned corpus.",
    )
    parser.addoption(
        "--num-runs",
        action="store",
        type=int,
        default=1,
        help=(
            "How many times to repeat inference per eval case. ADK averages the "
            "score across all runs and all invocations, then compares the mean "
            "to the threshold -- so this smooths flakiness, it does not require "
            "N of N passes."
        ),
    )


@pytest.fixture(scope="session")
def num_runs(pytestconfig) -> int:
    return pytestconfig.getoption("--num-runs")


# --- custom metric registration ---------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _register_custom_metrics():
    """Make ``customMetrics`` work under ``AgentEvaluator``.

    ``adk eval`` registers custom metrics itself before building its eval
    service; ``AgentEvaluator`` does not. Without this, every pytest-driven
    eval naming a custom metric dies with a ``NotFoundError``.
    """
    register_custom_metrics()


# --- loading ----------------------------------------------------------------
# The helpers themselves live in evals/loading.py so the notebook can use them
# too; `tests` is not an installed package.


@pytest.fixture(scope="session")
def fast_config():
    return load_eval_config("fast")


@pytest.fixture(scope="session")
def quality_config():
    return load_eval_config("quality")


# --- search stubbing --------------------------------------------------------


@pytest.fixture(autouse=True)
def stub_web_search(request, monkeypatch):
    """Serve the research agent from a canned corpus instead of the network.

    Deterministic, free, and it still exercises the whole ``AgentTool``
    boundary -- the research agent runs for real, it just doesn't leave the
    machine. Opt out with ``--live-search``.

    Note this matters less than it looks: ``web_search`` is invisible to eval
    trajectories anyway (``AgentTool`` runs a nested ``Runner`` with its own
    session), so live search can only perturb *prose* metrics, never routing.
    """
    if request.config.getoption("--live-search"):
        return

    corpus = json.loads((FIXTURE_DIR / "search_corpus.json").read_text())
    default = corpus.get("_default", [])

    def _fake_search(query: str) -> dict:
        """Same signature and return shape as the real ``web_search``."""
        for key, results in corpus.items():
            if key != "_default" and key.lower() in query.lower():
                return {"results": results}
        return {"results": default}

    # Patch the module attribute *and* the FunctionTool that already wrapped it
    # at import time -- the agent holds a reference to the original function.
    import writing_pipeline.research as research

    monkeypatch.setattr(research, "web_search", _fake_search)
    for tool in research.research_agent.tools:
        if getattr(tool, "name", None) == "web_search":
            monkeypatch.setattr(tool, "func", _fake_search)


# --- guards -----------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _require_api_key():
    """Every eval in this suite calls a model. Fail loudly, not mysteriously."""
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        pytest.skip(
            "No GOOGLE_API_KEY or ANTHROPIC_API_KEY -- eval tests need a model.",
            allow_module_level=True,
        )
