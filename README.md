# Multi-Agent Systems with Google ADK: Building a Self-Improving Writing Pipeline
**A Practical Series on Designing Agents, Tools, and Orchestration with the Agent Development Kit**

- Author: [Lina Faik](https://www.linkedin.com/in/lina-faik/)
- Creation date: June 2026
- Last update: June 2026

## Objective

This repo is the runnable companion to the article. It builds a small but complete **three-agent
writing pipeline** on Google's [Agent Development Kit (ADK)](https://google.github.io/adk-docs/):
three agents collaborate to write a short popular-science article and improve it through rounds of critique.

```
theme_agent ──▶ ┌─ refinement_loop (LoopAgent) ──────────────┐
  (picks a      │   writer_agent ──▶ critic_agent            │
   topic)       │       ▲                  │                 │
               │       └──── critique ─────┘                 │
               │   exits when the critic calls exit_loop,    │
               │   or after max_iterations rounds            │
               └─────────────────────────────────────────────┘
```

- **theme agent** — picks one specific topic.
- **writer agent** — drafts the article from the topic; on later passes, rewrites against the
  critic's feedback.
- **critic agent** — reviews the draft. It either returns concrete fixes or, if the draft is good
  enough, calls `exit_loop` to end the loop.

The goal is to make ADK's core ideas concrete by building with them: agents and tools, shared
state, the Runner's event model, and deterministic orchestration. On top of the pipeline itself,
this repo adds a **runner that measures a real run** — iterations to convergence, total tokens,
cost, and first-vs-final draft length.

## Prerequisites

- **Python 3.10+** and **[uv](https://docs.astral.sh/uv/)**
  (`curl -LsSf https://astral.sh/uv/install.sh | sh`).
- **A Google AI Studio API key** for the default Gemini path — free, and it needs **no GCP
  project, no `gcloud`, no billing setup**:
  1. Create a key at <https://aistudio.google.com/apikey>.
  2. In `.env`, set `GOOGLE_API_KEY=...` and `GOOGLE_GENAI_USE_VERTEXAI=FALSE`.
  - *Optional:* to use Vertex AI instead, set `GOOGLE_GENAI_USE_VERTEXAI=TRUE`,
    `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, and run
    `gcloud auth application-default login`.
- **An Anthropic API key** only if you want the Claude swap: create one at
  <https://console.anthropic.com/> and set `ANTHROPIC_API_KEY=...`.

## Setup

```bash
uv sync                 # create the venv and install deps
cp .env.example .env    # then edit .env and set GOOGLE_API_KEY
```

## Run it

### Notebook (recommended)

The notebook is the best way to explore the pipeline — it runs each stage in isolation, then the
full loop, and renders the metrics.

```bash
uv run jupyter lab walkthrough.ipynb
```

Then *Run All*. You'll see the topic, a first draft, a critique, the revised drafts, and finally a report with the four numbers.

### Headless CLI

```bash
uv run writing-pipeline
```

This runs the pipeline once, prints the topic / drafts / critiques as they stream, and writes a
report to `reports/run-gemini.md`.

### Interactive (ADK web UI)

```bash
uv run adk web
```

Select `writing_pipeline` and run it from the browser.

## Swap the model — same agents, different LLM

The "model-agnostic" claim is easy to test. Switching from Gemini to Claude is a config change;
the agents, the loop, and the sequence in [`agent.py`](writing_pipeline/agent.py) are untouched.

```bash
# in .env
MODEL_PROVIDER=claude
ANTHROPIC_API_KEY=sk-ant-...
```

Then rerun (`uv run writing-pipeline` writes `reports/run-claude.md`). In the notebook, the last
cell does the swap in place. Under the hood this is one wrapper in
[`config.py`](writing_pipeline/config.py):

```python
from google.adk.models.lite_llm import LiteLlm
MODEL = LiteLlm(model="anthropic/claude-sonnet-4-6")
```

## What a run produces

The report mirrors the article's blanks:

```
- Iterations to convergence: 2 (critic called exit_loop)
- Total tokens: 4,812 (prompt 3,901 / output 911)
- Cost: $0.0034
- Draft length, first pass vs final: 196 -> 213 words
```

The numbers depend on the model and the topic — they're a snapshot, not a benchmark. A rerun
converges differently.

> **Cost caveat:** the per-token rates live in `PRICING` in
> [`metrics.py`](writing_pipeline/metrics.py) and pricing drifts. Check the current
> [Gemini](https://ai.google.dev/gemini-api/docs/pricing) and
> [Claude](https://www.anthropic.com/pricing) rates and edit the table before quoting a cost.

## Project layout

| Path | What it is |
| --- | --- |
| [`walkthrough.ipynb`](walkthrough.ipynb) | Step-by-step notebook — the primary surface |
| [`writing_pipeline/agent.py`](writing_pipeline/agent.py) | The three agents, the loop, the sequence, and `exit_loop` |
| [`writing_pipeline/prompts.py`](writing_pipeline/prompts.py) | All agent instructions — the one place to tune prompts |
| [`writing_pipeline/config.py`](writing_pipeline/config.py) | Model selection + `MAX_ITERATIONS` (all env-driven knobs) |
| [`writing_pipeline/metrics.py`](writing_pipeline/metrics.py) | Token / cost / draft aggregation and the report |
| [`writing_pipeline/runner.py`](writing_pipeline/runner.py) | `run_pipeline` and `run_single_agent` |
| [`run.py`](run.py) | The `writing-pipeline` CLI |

## Costs and limitations

A multi-agent loop is not free, and not always the right tool:

- **More agents means more tokens.** Each iteration runs the writer and the critic. For a task
  this small, a single well-prompted call may be cheaper and almost as good. The loop earns its
  cost when quality matters and a first draft isn't enough.
- **The exit condition carries the design.** The loop is only as good as the critic's judgment
  about when to stop. Tuning that instruction (in [`prompts.py`](writing_pipeline/prompts.py)) is
  the real work.
- **Results depend on the model and the topic.** The reported numbers are a snapshot.

The broader point is about multi-agent design, not this toy: the structure adds value because
writing benefits from independent review. For a simple lookup, the same machinery would add cost
without adding insight.
