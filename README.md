# Multi-Agent Systems with Google ADK: Building a Self-Improving Writing Pipeline
**A Practical Series on Designing Agents, Tools, and Orchestration with the Agent Development Kit**

- Author: [Lina Faik](https://www.linkedin.com/in/lina-faik/)
- Series: the full series is published on [The AI Practitioner](https://aipractitioner.substack.com/)
- Creation date: June 2026
- Last update: July 2026

## Objective

This repo is the runnable companion to the **Multi-Agent Systems with Google ADK** series on
[The AI Practitioner](https://aipractitioner.substack.com/). It builds a **self-improving writing
pipeline** on Google's [Agent Development Kit (ADK)](https://google.github.io/adk-docs/): agents
collaborate to write a short popular-science article and improve it through rounds of critique. It
then **evaluates that pipeline** with ADK's evaluation stack — eval sets, custom metrics, LLM
judges and a simulated user — so the behaviour the architecture claims is actually asserted.

The core is still the `writer ↔ critic` loop. Around it, six features each demonstrate a distinct
advanced ADK concept — dynamic delegation, agent-as-tool, custom orchestration, callbacks,
plugins, and human-in-the-loop:

```
App(root_agent = coordinator, plugins = [MetricsPlugin])         # plugin metrics
│
coordinator ── routes the request                               # dynamic delegation
├── (broad theme)       → theme_agent → propose 3 Qs, human chooses # human-in-the-loop
├── (specific question) → RefinementAgent (new piece)
└── (adjustment)        → RefinementAgent (seed = instruction)    # revise existing draft
        │
        RefinementAgent (custom BaseAgent)                       # custom orchestration
          writer_agent ──▶ research_agent (AgentTool, gated)     # agent-as-tool
              ▲  [after_model: style detector writes state]       # callback
              └──────── critic_agent (verdict + category) ◀──────┘
          branch:  factual → research, then rewrite
                   stylistic → rewrite
          stop:    critic approves OR MAX_ITERATIONS
```

- **coordinator** — the front door. Owns no writing logic; routes the request to the right
  starting point via `transfer_to_agent`.
- **theme agent** — turns a broad theme into one specific question by proposing three candidates,
  then suspending on ADK's `request_input` until a human picks one by number or writes their own.
- **writer agent** — drafts the article; on later passes rewrites against the critic's feedback,
  and grounds factual claims by calling the **research agent** as a tool — but only when the
  orchestrator asks it to.
- **critic agent** — reviews the draft and emits a structured verdict: `approve`, or `revise`
  with a dominant-weakness category (`factual` or `stylistic`) that drives the research branch.

| Capability | ADK concept | Where |
| --- | --- | --- |
| Front-door coordinator | dynamic delegation (`transfer_to_agent`) | `agent.py` |
| Research agent as a tool | agent-as-tool (`AgentTool`) | `research.py` |
| Critic-gated refinement | custom agent (`BaseAgent`) | `orchestration.py` |
| Style detector | callbacks (`after_model_callback`) | `guardrails.py` |
| Metrics plugin | plugins (`BasePlugin` on an `App`) | `plugins.py` |
| Question selection | human-in-the-loop (`request_input` + schema) | `agent.py` |

The pipeline is **model-agnostic**: every capability works identically on Gemini and Claude, and
the swap is a pure config change (see below). On top of the pipeline, a runner **measures a real
run** — iterations to convergence, total tokens, cost, and first-vs-final draft length — now
collected by the metrics plugin.

Around both sits an **evaluation suite** ([`evals/`](evals/), [`tests/`](tests/)): 12 eval cases
across four eval sets, three custom metrics, and a pytest harness split into a cheap deterministic
gate and a judge-backed dashboard. See [Evaluating the pipeline](#evaluating-the-pipeline).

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

The research agent uses a real web search. The default backend is **keyless
DuckDuckGo** (via `ddgs`), so nothing extra is required. To route through Tavily instead, set
`SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY` in `.env`. All other knobs — the style thresholds,
`MAX_ITERATIONS` — live in [`config.py`](writing_pipeline/config.py).

## Running locally

### Notebook (recommended)

The notebook is the best way to explore the pipeline — it runs each stage in isolation, then the
full loop, and renders the metrics.

```bash
uv run jupyter lab notebooks/walkthrough.ipynb
```

Then *Run All*. You'll see the topic, a first draft, a critique, the revised drafts, and finally a
report with the four numbers.

### Headless CLI

```bash
uv run writing-pipeline
uv run writing-pipeline "How do mRNA vaccines train the immune system?"
```

The coordinator routes the request. With no argument it runs a default **specific question**,
which goes straight to refinement and completes headless. (A broad theme would route to the
human question-selection dialog, which needs the web UI.) The CLI prints the question / research /
drafts / critiques as they stream, then writes a report to `reports/run-gemini.md`.

### Interactive (ADK web UI)

```bash
uv run adk web
```

Select `writing_pipeline` and run it from the browser. Enter a **broad theme** (e.g. "time series
forecasting") to see the human-in-the-loop step: the theme agent proposes three questions and a
prompt asks which one to write about — answer `0`, `1` or `2`, or type your own question.

> **Plugins do not run in `adk web`.** The metrics report is produced by a plugin, so
> it appears under the CLI and the notebook, **not** the web UI. That's expected, not a bug — the
> web UI is the surface for the human-in-the-loop dialog, the CLI/notebook for the metrics.

## Evaluating the pipeline

The pipeline is also **tested**, with ADK's evaluation stack. Install the extra first — `adk eval`
refuses to start without it:

```bash
uv sync --extra eval
```

### What is evaluated

| Eval set | Cases | Asserts | Tier |
| --- | --- | --- | --- |
| `routing` | 5 | The coordinator picks the right entry point, and does **not** over-reach into writing | 1 |
| `refinement` | 4 | Research fires only on a *factual* verdict; the critic's verdict stays parseable | 1 |
| `quality` | 2 | The article meets five editorial rubrics and invents nothing | 3 |
| `simulation` | 1 | A model-played user holds the agent to constraints set turns earlier | 3 |

Three **custom metrics** carry the deterministic tier, each in [`evals/metrics/`](evals/metrics/):

- `tool_name_trajectory_v1` — compares tool **names only**, so LLM-authored arguments cannot fail a
  routing test. Supports `!name` in a case to assert a call must *not* happen.
- `verdict_parseable_v1` — imports the production `parse_verdict`, and scores 0 whenever the parser
  would silently fall through to its tolerant default.
- `style_guardrail_v1` — re-runs `measure_style`, the same function the writer's callback uses.

> **Three tiers, and this repo deliberately skips the middle one.** Routing is checked with
> deterministic trajectory metrics; the article is judged against rubrics. Nothing uses
> `response_match_score`, because it is ROUGE-1 overlap against a reference answer and there is no
> such thing as *the* correct article. **Gate on the deterministic tier only** — judge metrics flap,
> and a gate that flaps is a gate people learn to ignore.

### Notebook (recommended)

```bash
uv run jupyter lab notebooks/evaluation.ipynb
```

The guided tour: what an eval harness can actually see, how a case is built, a deliberate failure
and its fix, sub-agent evals, rubric judging, and a simulated user. Sections 1–7 and 9 are cheap;
8 and 10 use LLM judges and are marked ⚠️.

### The suite

```bash
uv run pytest tests/ -m "not judge and not live"   # the gate: cents, ~1 min
uv run pytest tests/ -m judge                      # the dashboard: dollars, minutes
uv run adk test writing_pipeline                   # conformance replay: free, mocked model
```

The split is the point. The first command is what CI gates on — deterministic, fast, and it does
not flap. The second is a dashboard: rubric scores and the simulated conversation, read as
measurements rather than pass/fail. Four tests are non-strict `xfail` on purpose, each pinning a
**measured gap** rather than a harness bug; they are listed in
[evals/README.md](evals/README.md#known-failing-on-purpose).

### The CLI

```bash
uv run adk eval writing_pipeline \
  evals/evalsets/routing.evalset.json \
  --config_file_path evals/configs/fast.json \
  --print_detailed_results
```

Results land in `writing_pipeline/.adk/eval_history/`, and carry the **whole final session** —
which is how `iterations`, `converged_early` and `style_report` are recoverable even though no
metric can see them.

> **`adk eval` registers custom metrics; `AgentEvaluator` does not.** Anything driving the harness
> from Python must call `evals.loading.register_custom_metrics()` first, or a config naming a custom
> metric dies with `NotFoundError`. `tests/conftest.py` does it in an autouse fixture.

### What writing these evals found

Five real defects, none of them hypothetical:

- a route that fired without a draft — the coordinator revising something that did not exist;
- a pipeline that answered with the **critic's verdict** instead of the article, because the loop's
  last sub-agent was the critic (every final-response metric scored a flat 0.0);
- five metrics that quietly need a GCP project, and report `NOT_EVALUATED` rather than erroring on
  an AI Studio key;
- a simulated user that cannot answer a confirmation dialog, so a human-in-the-loop scenario
  deadlocked for six turns;
- a simulator budget (`maxAllowedInvocations: 6`) set below the length of its own five-step plan,
  which scored as the *simulator* failing rather than the agent.

Each one sat where the architecture had traded visibility for something else — isolation,
deterministic routing, a loop shape `LoopAgent` cannot express. The evals made the trade explicit.
**[evals/README.md](evals/README.md)** is the map and the commands;
**[notebooks/evaluation.ipynb](notebooks/evaluation.ipynb)** is the reasoning behind each choice.

## Deploying to Cloud Run

To run the pipeline as a hosted service — a public URL serving the ADK web UI, so the
human-in-the-loop dialog works in the browser — use the deploy script:

```bash
cp .env.example .env    # set your API key, then the DEPLOYMENT settings (project, region, ...)
./deploy.sh
```

`deploy.sh` reads its configuration from `.env`, provisions the Google Cloud resources (Secret
Manager for the key, and — optionally — Cloud SQL for persistent sessions), builds a container, and
deploys to Cloud Run, printing the public URL. It works on Gemini or Claude by flipping
`MODEL_PROVIDER`, and session persistence is a `PERSIST_SESSIONS` toggle.

See **[DEPLOY.md](DEPLOY.md)** for the full runbook: prerequisites, the step-by-step, cost controls,
access control, and teardown.

## Switching models (Gemini ↔ Claude)

The "model-agnostic" claim is easy to test. Switching from Gemini to Claude is a config change;
the coordinator, the custom refinement loop, the tools, and the callbacks in
[`agent.py`](writing_pipeline/agent.py) are untouched. `transfer_to_agent`, the research
`AgentTool`, and tool confirmation all behave the same on both models.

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

## Run output and metrics

The report is four numbers:

```
- Iterations to convergence: 2 (critic approved)
- Total tokens: 4,812 (prompt 3,901 / output 911)
- Cost: $0.0034
- Draft length, first pass vs final: 196 -> 213 words
```

Because research is gated on the critic's verdict, a run that only ever gets
*stylistic* feedback makes **no** research calls — visibly fewer tokens than a factual run that
grounds a claim. The notebook's "Critic-gated research" section shows the contrast directly.

The numbers depend on the model and the topic — they're a snapshot, not a benchmark. A rerun
converges differently.

> **Cost caveat:** the per-token rates live in `PRICING` in
> [`metrics.py`](writing_pipeline/metrics.py) and pricing drifts. Check the current
> [Gemini](https://ai.google.dev/gemini-api/docs/pricing) and
> [Claude](https://www.anthropic.com/pricing) rates and edit the table before quoting a cost.

## Project layout

| Path | What it is |
| --- | --- |
| [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) | Step-by-step tour of the pipeline — the primary surface |
| [`notebooks/evaluation.ipynb`](notebooks/evaluation.ipynb) | The evaluation tour — what a harness can see, and how to test it |
| [`writing_pipeline/agent.py`](writing_pipeline/agent.py) | Coordinator, routing tools, theme question-selection, the agents, and the `App` |
| [`writing_pipeline/orchestration.py`](writing_pipeline/orchestration.py) | `RefinementAgent` (custom `BaseAgent`) + verdict parsing |
| [`writing_pipeline/research.py`](writing_pipeline/research.py) | `web_search`, `research_agent`, and its `AgentTool` wrapper |
| [`writing_pipeline/guardrails.py`](writing_pipeline/guardrails.py) | The deterministic style detector callback |
| [`writing_pipeline/plugins.py`](writing_pipeline/plugins.py) | `MetricsPlugin` (`BasePlugin`) |
| [`writing_pipeline/prompts.py`](writing_pipeline/prompts.py) | All agent instructions — the one place to tune prompts |
| [`writing_pipeline/config.py`](writing_pipeline/config.py) | Model selection, `MAX_ITERATIONS`, style + search knobs (all env-driven) |
| [`writing_pipeline/metrics.py`](writing_pipeline/metrics.py) | `RunMetrics` — the accumulator the plugin feeds, and the report |
| [`writing_pipeline/runner.py`](writing_pipeline/runner.py) | `run_pipeline` and `run_single_agent` (drive the `App`) |
| [`writing_pipeline/requirements.txt`](writing_pipeline/requirements.txt) | Runtime deps installed into the Cloud Run image |
| [`writing_pipeline/tests/`](writing_pipeline/tests/) | `adk test` conformance recordings — replayed against a mocked model, free |
| [`evals/evalsets/`](evals/evalsets/) | The 12 eval cases: `routing`, `refinement`, `quality`, `simulation` |
| [`evals/configs/`](evals/configs/) | Scoring configs — which metrics and thresholds apply to which cases |
| [`evals/metrics/`](evals/metrics/) | The three custom metrics (`tool_names`, `verdict`, `style`) |
| [`evals/loading.py`](evals/loading.py) | `load_eval_set` / `load_eval_config` / `only` / `register_custom_metrics` |
| [`tests/`](tests/) | The pytest harness — sub-agent evals, state assertions, and the free deterministic tests |
| [`run.py`](run.py) | The `writing-pipeline` CLI |
| [`deploy.sh`](deploy.sh) | One-command Cloud Run deploy — reads config from `.env` |
| [`DEPLOY.md`](DEPLOY.md) | Deployment runbook (prerequisites, steps, cost, teardown) |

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
