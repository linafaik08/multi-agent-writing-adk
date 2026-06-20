"""Headless entry point: run the pipeline once and print + save a report.

    uv run writing-pipeline
    # or: uv run python run.py

Streams the topic, each draft, and each critique as they arrive, then writes a
report to reports/run-<provider>.md. For step-by-step exploration, open
walkthrough.ipynb instead.
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Import after load_dotenv so config.py reads the .env values.
from writing_pipeline.config import PROVIDER  # noqa: E402
from writing_pipeline.runner import run_pipeline  # noqa: E402


def _make_printer():
    """Build an on_event callback that narrates the run to stdout."""

    def show(event):
        actions = getattr(event, "actions", None)
        delta = getattr(actions, "state_delta", None) if actions else None
        if not delta:
            return
        if delta.get("topic"):
            print(f"\n=== TOPIC ===\n{delta['topic']}")
        if delta.get("draft"):
            print(f"\n=== DRAFT ===\n{delta['draft']}")
        if delta.get("critique"):
            print(f"\n=== CRITIQUE ===\n{delta['critique']}")

    return show


async def _main() -> None:
    print(f"Running the writing pipeline on provider: {PROVIDER}\n")
    _final_state, metrics = await run_pipeline(on_event=_make_printer())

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
