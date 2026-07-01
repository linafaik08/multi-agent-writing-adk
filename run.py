"""Headless entry point: run the pipeline once and print + save a report.

    uv run writing-pipeline
    uv run writing-pipeline "How do mRNA vaccines train the immune system?"
    # or: uv run python run.py

The coordinator routes the request. With no argument it runs a default specific
question (which goes straight to refinement, fully headless). Pass a broad theme
only in `adk web`, where the human question-selection dialog can run.

Streams the topic, each draft, and each critique as they arrive, then writes a
report to reports/run-<provider>.md. For step-by-step exploration, open
walkthrough.ipynb instead.
"""

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Import after load_dotenv so config.py reads the .env values.
from writing_pipeline.config import PROVIDER  # noqa: E402
from writing_pipeline.runner import DEFAULT_PROMPT, run_pipeline  # noqa: E402


def _make_printer():
    """Build an on_event callback that narrates the run to stdout."""

    def show(event):
        actions = getattr(event, "actions", None)
        delta = getattr(actions, "state_delta", None) if actions else None
        if not delta:
            return
        if delta.get("selected_question") or delta.get("topic"):
            q = delta.get("selected_question") or delta.get("topic")
            print(f"\n=== QUESTION ===\n{q}")
        if delta.get("research_result"):
            print(f"\n=== RESEARCH ===\n{delta['research_result']}")
        if delta.get("draft"):
            print(f"\n=== DRAFT ===\n{delta['draft']}")
        if delta.get("critique"):
            print(f"\n=== CRITIQUE ===\n{delta['critique']}")

    return show


async def _main() -> None:
    prompt = " ".join(sys.argv[1:]).strip() or DEFAULT_PROMPT
    print(f"Running the writing pipeline on provider: {PROVIDER}")
    print(f"Request: {prompt}\n")
    _final_state, metrics = await run_pipeline(prompt=prompt, on_event=_make_printer())

    report = metrics.report()
    print("\n" + "=" * 60)
    print(report)

    reports_dir = Path(__file__).parent / "reports"
    reports_dir.mkdir(exist_ok=True)
    out = reports_dir / f"run-{PROVIDER}.md"
    out.write_text(report)
    print(f"Saved report to {out}")


def cli() -> None:
    """Console-script entry point (see pyproject.toml [project.scripts])."""
    asyncio.run(_main())


if __name__ == "__main__":
    cli()
