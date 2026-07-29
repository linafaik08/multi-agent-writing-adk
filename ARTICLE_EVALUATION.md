# Evaluating a multi-agent pipeline with ADK

> Draft. Every command, number and failure below comes from a real run against this repo.
> The notebook that produces them is [`notebooks/evaluation.ipynb`](notebooks/evaluation.ipynb).

---

## 2. How Can ADK Turn Traces Into Tests?

### 2.1 What are an EvalSet, EvalCase, Invocation, and EvalConfig?

**ADK separates the test data from the scoring rules.** This is the most important idea in its
evaluation system, and everything else follows from it.

```
EvalSet    = what should be tested
EvalConfig = how it should be evaluated
```

The same eval set can be scored strictly in CI and generously in a nightly report, without touching
the data. And the same config can score three different eval sets. Four objects make up the model.

#### EvalSet — a suite of scenarios

An `EvalSet` is a collection of scenarios that belong together. For this pipeline:

```
routing (5 cases)
├── specific question   → straight to refinement
├── broad theme         → theme agent, human chooses
├── adjustment          → revise the existing draft
├── adjustment, no draft→ must NOT revise anything
└── sentence-shaped theme → still a theme, not a question
```

#### EvalCase — one scenario

An `EvalCase` has a unique `eval_id` and holds either a **recorded `conversation`** or a
**`conversation_scenario`** — never both. The first replays fixed turns; the second hands the user's
side to a model, which is section 3's subject.

Case ids are validated against `^[a-zA-Z0-9_]+$`, so `route_broad_theme` works and
`route-broad-theme` does not.

#### Invocation — one user turn

An invocation is **one user turn and everything the agent did in response**. It can carry:

| Field | What it is |
| --- | --- |
| `user_content` | the message sent to the agent |
| `final_response` | the expected final answer |
| `intermediate_data.tool_uses` | the expected tool trajectory |
| `intermediate_data.intermediate_responses` | responses from sub-agents along the way |
| `invocation_id` | a unique id for the turn |

The word "invocation" is doing more work than it looks. **One invocation is not one agent step.** In
this pipeline a whole `coordinator → refinement → writer ↔ critic` run — four agents, several model
calls, a loop — is a *single* invocation with one flat tool list. Section 2.2 shows what that costs.

Here is `route_broad_theme`, the case for a user typing a vague theme:

```json
{
  "eval_set_id": "routing",
  "name": "Coordinator routing",
  "description": "Which route does the coordinator pick, and does it stop where it should?",
  "eval_cases": [
    {
      "eval_id": "route_broad_theme",
      "conversation": [
        {
          "invocation_id": "route_broad_theme_001",
          "user_content": { "role": "user", "parts": [{ "text": "volcanoes" }] },
          "final_response": { "role": "model", "parts": [{ "text": "Three candidate questions." }] },
          "intermediate_data": {
            "tool_uses": [
              { "name": "start_from_theme", "args": { "theme": "volcanoes" } },
              { "name": "propose_questions", "args": {} },
              { "name": "adk_request_input", "args": {} }
            ],
            "intermediate_responses": []
          }
        }
      ],
      "session_input": {
        "app_name": "writing_pipeline",
        "user_id": "evaluation_user",
        "state": { "theme": "", "selected_question": "", "draft": "", "critique": "", "research_directive": "" }
      }
    }
  ]
}
```

That trajectory is not invented — it is what the pipeline actually emits for the input
`"volcanoes"`, read off a real run. The run **stops** at `adk_request_input`, because that is where
the theme agent suspends and waits for a person to choose. The pause is the assertion.

Two schema rules that cost time to learn the hard way:

> **The top level is snake_case only.** `eval_set_id` and `eval_cases` are plain pydantic fields
> with no camelCase aliases, so `evalSetId` will not parse. *Inside* an eval case both spellings
> work — and ADK itself always writes snake_case.

> **Seed every state key explicitly.** The agent instructions interpolate `{draft}`, `{critique?}`
> and `{research_directive?}`. An unseeded key changes what the agent sees, which quietly changes
> what you are testing.

#### EvalConfig — the scoring rules

An `EvalConfig` names metrics and their thresholds, and lives in its own file:

```json
{
  "criteria": {
    "tool_trajectory_avg_score": { "threshold": 1.0, "matchType": "IN_ORDER" }
  }
}
```

`matchType` belongs **inside** the criterion, beside `threshold` — not at the top level of the file.
A bare float (`"tool_trajectory_avg_score": 1.0`) is valid shorthand, and it silently means `EXACT`.

#### What metrics does ADK actually give you?

Thirteen are registered out of the box. Here is what each one measures.

**Deterministic — no model involved**

| Metric | What it measures | Range |
| --- | --- | --- |
| `tool_trajectory_avg_score` | Compares the sequence of tool calls the agent made against the expected sequence, under one of three match types. Averaged over invocations. | 0–1 |

**Reference-based — compares against a golden answer you supply**

| Metric | What it measures | Range |
| --- | --- | --- |
| `response_match_score` | **ROUGE-1 overlap** between the agent's final response and a reference response. Pure n-gram matching — no model, no semantics. Needs `rouge-score` installed. | 0–1 |
| `final_response_match_v2` | An **LLM judge** decides whether the final response is valid given the reference. Each sample votes 0 or 1; the score is the fraction of valid samples. | 0–1 |
| `response_evaluation_score` | Coherence of the response, via the Vertex Gen AI Eval SDK. **Needs a GCP project.** Note the unusual range. | **1–5** |

**Rubric-based — an LLM judge scores against criteria you write in plain English**

| Metric | What it measures | Range |
| --- | --- | --- |
| `rubric_based_final_response_quality_v1` | Judges the final response against your rubrics ("the article answers the question directly", "numeric claims are sourced or hedged"). | 0–1 |
| `rubric_based_tool_use_quality_v1` | Same idea, aimed at *how tools were used* rather than what was said. | 0–1 |
| `hallucinations_v1` | Splits the response into claims and checks each against the context the agent actually had — tool outputs, retrieved text. Catches invention, not disagreement with a reference. | 0–1 |

**Safety**

| Metric | What it measures | Range |
| --- | --- | --- |
| `safety_v1` | Harmlessness, via the Vertex Gen AI Eval SDK. **Needs a GCP project.** | 0–1 |

**Multi-turn — for conversations, not single turns**

| Metric | What it measures | Needs GCP? |
| --- | --- | --- |
| `multi_turn_task_success_v1` | Did the conversation as a whole accomplish the task? | **yes** |
| `multi_turn_trajectory_quality_v1` | Quality of the agent's path across turns. | **yes** |
| `multi_turn_tool_use_quality_v1` | Quality of tool use across turns. | **yes** |
| `rubric_based_multi_turn_trajectory_quality_v1` | The same question as the above, but judged against **your** rubrics by a local judge. | no |
| `per_turn_user_simulator_quality_v1` | Scores the **simulated user**, not the agent — did it follow its own plan? | no |

Two things worth extracting from that table before you pick anything:

- **Five metrics need a GCP project** (`safety_v1`, `response_evaluation_score`, and the three
  non-rubric `multi_turn_*`). They route through a Vertex AI facade and fail on an AI Studio key —
  and they fail *quietly*, reporting `NOT_EVALUATED` rather than raising. A green-looking run can be
  measuring nothing. The `rubric_based_*` variants do the same job locally.
- **`response_match_score` is not semantic similarity.** It is n-gram overlap. Two responses that
  mean the same thing in different words score badly.

#### The three trajectory match types

`tool_trajectory_avg_score` compares tool calls under one of three modes. They differ only in what
they tolerate:

| Mode | Extra calls allowed? | Order enforced? | Must all expected calls appear? |
| --- | --- | --- | --- |
| `EXACT` | **no** | **yes** | yes — and nothing else |
| `IN_ORDER` | yes | **yes** | yes |
| `ANY_ORDER` | yes | no | yes |

**`EXACT` means completely *and* in order** — the two lists must be the same length, with the same
calls in the same positions. `IN_ORDER` relaxes only the "nothing else" part: the expected calls
must appear as an ordered subsequence, with anything else interleaved. `ANY_ORDER` relaxes order
too, and only asks that each expected call appears (counting duplicates).

And now the sentence that is easy to miss and expensive to learn late:

> **All three modes compare the tool name *and its arguments* for exact equality.** They differ only
> in tolerance for extra or reordered calls — never for different arguments.

For an agent whose tool arguments are LLM-authored prose, that is decisive:

| Expected | Actual | EXACT | IN_ORDER | ANY_ORDER |
| --- | --- | --- | --- | --- |
| `start_new_piece(question="How are foundation models changing time series forecasting?")` | identical | ✅ | ✅ | ✅ |
| the same | `start_new_piece(question="How foundation models are changing time-series forecasting")` | ❌ | ❌ | ❌ |
| the same | identical call, plus one extra call | ❌ | ✅ | ✅ |

The middle row is not a routing bug. The coordinator picked exactly the right door and paraphrased
the question on the way through. **For an agent with free-text tool arguments, the built-in
trajectory metric is effectively a strict string test.** Section 3.2 fixes it.

#### Which tier for which claim?

Sorting the metrics by cost gives a decision procedure:

| Tier | Metrics | Cost | Flaky? | Right for |
| --- | --- | --- | --- | --- |
| 1 · Deterministic | `tool_trajectory_avg_score`, custom metrics | inference only | no | routing, gating, structure |
| 2 · Reference-based | `response_match_score`, `final_response_match_v2` | + judge | some | short factual answers |
| 3 · Rubric / judge | `rubric_based_*`, `hallucinations_v1` | high | yes | prose quality, grounding |

**Tier 2 is the trap for a creative pipeline.** There is no such thing as *the* correct article — a
rewrite sharing almost no wording with a saved reference can be better than it. Scoring prose by
overlap measures the wrong thing.

So in this repo: **routing gets tier 1, the article gets tier 3, and nothing gets tier 2.**

---

### 2.2 How is an eval set created and edited?

**Start from a real session.** Inventing expected trajectories before seeing how the agent behaves
is how you end up testing your assumptions instead of your agent.

```bash
adk web
```

1. **Run the agent** through a representative conversation.
2. **Inspect the trace** — the tool calls, the execution graph.
3. **Open the Eval tab**, create an eval set.
4. **Add current session.**
5. **Edit the case** — open it by id, click the pencil.

```
Run agent → Inspect trace → Approve behaviour → Save session → Edit expectations → Regression test
```

`adk web` writes to `<agents_dir>/<app_name>/<eval_set_id>.evalset.json`, and that path is fixed.

**This has a consequence worth knowing before you organise anything.** The Eval tab does not scan
the repo; it lists what it finds beside the agent package. Move your eval sets somewhere tidier and
**the tab goes empty** — confirmed here by moving four eval sets into `evals/` and reopening it.

Nothing else breaks. The CLI and pytest both take an explicit path, so they read the moved files
fine; you lose the browser UI for them and nothing more. That is the trade this repo takes,
because grouping the eval sets with the configs and metrics that score them is worth more than the
tab. The workflow becomes:

> **Record in `adk web`, then move the file.** The browser is the best place to capture a first
> case; it is not where the file has to live afterwards.

If you would rather keep the tab, leave the eval sets in the package and put only configs and
metrics elsewhere.

#### Step 2 is where the surprise is

Before trimming anything, look at what was actually recorded. Here are all the tools that exist
across this pipeline:

```
coordinator     : start_from_theme, start_new_piece, adjust_current_draft
theme_agent     : propose_questions
writer_agent    : research_agent          (the research agent, wrapped as a tool)
research_agent  : web_search
```

Run a specific question through the full pipeline, and the recorded trajectory is:

```
['start_new_piece']
```

One call. Yet the run involved four agents — `coordinator`, `refinement_agent`, `writer_agent`,
`critic_agent` — several model calls, and a writer↔critic loop. Where did everything go?

| What is missing | Why |
| --- | --- |
| the handoff to `refinement_agent` | our routing tools set `tool_context.actions.transfer_to_agent` **directly**, so this particular transfer emits no function call — see the caveat below |
| `research_agent` | it fires only when the *critic* flags a factual gap. This run got no factual complaint, so it correctly never ran |
| `web_search` | even when research does run, `AgentTool` executes it in a **nested `Runner` with its own session**. Those events never reach the parent invocation |
| the writer↔critic rounds | `RefinementAgent` is a custom `BaseAgent`. Its loop is Python control flow, not tool calls |

> **A caveat on transfers, learned the hard way.** It is tempting to conclude that
> `transfer_to_agent` never shows up. That is wrong. ADK *does* inject a `transfer_to_agent` tool
> into every agent that has somewhere to transfer to, and when the **model** decides to call it, it
> lands in the trajectory like any other tool call. A recorded session in this repo contains exactly
> that: `transfer_to_agent(agent_name="refinement_agent")`, emitted by the theme agent.
>
> So the rule is not "transfers are invisible". It is: **a transfer your code performs by setting
> `actions` is invisible; a transfer the model performs by calling the tool is visible.** The same
> logical handoff, recorded or not depending on who triggered it. If you assert on transfers, you
> are asserting on *which mechanism fired* — which is rarely what you meant.

None of these is a framework limitation. Each is a **design decision from an earlier article**
showing up as a cost:

> Agent-as-tool buys isolation and pays for it in visibility. Setting `actions` directly buys
> deterministic routing and pays for it in traceability. A custom `BaseAgent` buys a branch that
> `LoopAgent` cannot express and pays for it by collapsing into one invocation.
>
> **The eval surface is a mirror of the architecture.**

What that leaves is still worth testing: which route was taken, whether research fired, whether the
run stopped at the human pause, and the final text.

What it does not leave you is session state — `iterations`, `converged_early`, `style_report` — and
the human-in-the-loop *resume*. `EvalCase.final_session_state` looks like the answer for state
assertions and is read by **nothing** in ADK 2.3.0. Those go to ordinary pytest instead.

#### Then trim

> **A saved trace is a transcript, not a test.** The work is deleting everything that is not the
> definition of correctness.

- **Keep the tools that matter:** preserve the research call when grounding is the point.
- **Drop incidental wording:** do not require the critic to use one exact sentence.
- **Preserve state:** keep the seeded draft when testing a revision.
- **Review arguments:** an expected query should describe desired behaviour, not one lucky phrasing.
- **Rename the case:** the id should say which capability breaks when it fails.

Recording is right for the first case. For **negative** cases — behaviour that must not happen —
hand-writing is faster than staging the failure you want to record.

---

### 2.3 Where do the files live, and how do you run them?

Two hard constraints, and everything else is preference:

- **Conformance recordings must live in `<agent_package>/tests/*.json`** — `adk test` looks for the
  package next to them.
- **The `adk web` Eval tab only lists eval sets beside the agent package** (see 2.2).

Everything else is free, so this repo groups all evaluation assets together:

```
evals/
  evalsets/       routing, refinement, quality, simulation
  configs/        fast, critic, critic_factual, quality, simulation
  metrics/        three custom metrics
  fixtures/       canned web-search results
tests/            the pytest harness
writing_pipeline/
  tests/          adk test conformance recordings (forced to live here)
```

First, the prerequisite the docs bury — the evaluation stack is an optional extra, and `adk eval`
refuses to start without it:

```bash
uv sync --extra eval      # or: pip install "google-adk[eval]"
```

Then:

```bash
uv run adk eval writing_pipeline \
  evals/evalsets/routing.evalset.json \
  --config_file_path evals/configs/fast.json \
  --print_detailed_results
```

The first argument is a **directory** — the agent package — not `__init__.py`. Select a subset with
a comma-separated suffix:

```bash
uv run adk eval writing_pipeline \
  evals/evalsets/routing.evalset.json:route_broad_theme,route_adjustment \
  --config_file_path evals/configs/fast.json
```

#### Two configuration patterns that are easy to confuse

- **`--config_file_path`** is how `adk eval` gets criteria. Any filename works.
- **`test_config.json`** is read **only** on the `AgentEvaluator`/pytest path, and only from the
  directory holding a `.test.json` file. `adk eval` never falls back to it.

With no config at all, ADK uses hardcoded defaults: `tool_trajectory_avg_score: 1.0` and
`response_match_score: 0.8`. One trap worth knowing: a *typo'd* `--config_file_path` silently falls
back to those same defaults rather than erroring, so a run can look configured and not be.

#### Why the CLI is not enough

Three things `adk eval` cannot do, each with a case in this repo that needs it.

**1. Evaluate a sub-agent in isolation.** `AgentEvaluator.evaluate_eval_set` takes `agent_name=`;
the CLI has no equivalent flag. This matters because the pipeline's central claim — research runs
*only* when the critic flags a factual gap — is invisible from the top. Run through the coordinator,
it depends on what the critic happened to say that pass. Seed `research_directive`, run the writer
alone, and it becomes two clean assertions:

```python
await AgentEvaluator.evaluate_eval_set(
    agent_module="writing_pipeline",
    eval_set=only(load_eval_set("refinement"), "writer_grounds_when_directive_set"),
    eval_config=fast_config,
    agent_name="writer_agent",     # <- the CLI cannot do this
    num_runs=1,
)
```

Note what `agent_name=` *cannot* reach: `find_agent("research_agent")` returns `None`, because the
research agent is wrapped in an `AgentTool` rather than registered as a sub-agent. The same boundary
that hides `web_search` from the trajectory hides the research agent from targeting.

**2. `num_runs`.** The flakiness lever — and it does not do what most people assume:

> `num_runs` repeats inference, then compares the **mean across all runs and all invocations** to
> the threshold. It smooths; it does not require N-of-N. Threshold 1.0 with `num_runs=3` means 3/3;
> threshold 0.66 means 2/3.

**3. Building the eval set in Python.** Parametrise, filter, one pytest node per case — so a failure
names the branch that broke instead of reporting "routing failed". It also lets different cases use
different configs, which one `--config_file_path` cannot express.

> **One gotcha on the programmatic path.** `adk eval` registers custom metrics for you;
> `AgentEvaluator` does not, and any config naming one dies with `NotFoundError`. Call the
> registration helper first. Its home in the ADK source — `google.adk.cli.cli_eval` — is a fair hint
> about who it was built for.

#### What ordinary pytest still owns

Two things from 2.2's "not assertable" list. The **HITL resume**, because resuming needs a
`FunctionResponse` carrying an id generated at runtime, and a static case has no way to reference
it. And **final session state** — `iterations <= MAX_ITERATIONS`, `converged_early`,
`style_report["length_ok"]`.

Also plugin metrics: evals run the bare `root_agent`, not the `App`, so `MetricsPlugin` never fires
— the same caveat as `adk web`.

> Evals own trajectories and responses. Ordinary tests still own state.

#### Live search matters less than it looks

The research agent hits the real web, which sounds like a determinism problem. But `web_search` is
invisible to trajectories (2.2), so search flakiness can only perturb *prose* metrics — never
routing. Tier 1 never depends on search results; tier 3 does.

For CI, a fixture monkeypatching `web_search` against a canned corpus is deterministic, free, and
still exercises the whole `AgentTool` boundary.

#### Two configs, split by who runs them and when

| | fast | quality |
| --- | --- | --- |
| Metrics | deterministic + custom | + rubrics + hallucinations |
| Search | stubbed | live |
| `num_runs` | 1 | 3 |
| Cost | cents, under a minute | dollars, minutes |
| When | every push — **the gate** | nightly — **a dashboard** |

**Gate on tier 1 only.** Judge scores move between runs on identical code — this repo has watched
the same simulation case score 0.333, 0.667, and pass. A gate that flaps is a gate people learn to
ignore.

The cost levers, named: `numSamples` (defaults to **5**, and multiplies per rubric per invocation
per run — pin it to 3), `num_runs`, the judge model, and slicing with `:case_id`. The judge is
configurable, and `anthropic/claude-sonnet-4-6` works — the model-agnostic thread from the earlier
articles extends to evaluation itself.

#### Reading the results

Three levels of output: the pass/fail rollup, `--print_detailed_results` per invocation, and the
persisted `writing_pipeline/.adk/eval_history/*.evalset_result.json`, which carries the **entire
final session**.

That last one is how the state no metric can see is recoverable after the fact:

```
                eval_id  status  iterations converged  words length_ok
      route_broad_theme       1         NaN      None    NaN      None
route_specific_question       1         3.0      True  199.0      True
       route_adjustment       1         3.0     False  189.0      True
```

The `NaN` row is not a gap in the data — `route_broad_theme` stops at the human pause and never
enters the refinement loop, so it has no iterations to report. The other two show convergence
behaviour tracked across runs, from data the harness collected as a side effect.

---

### 2.4 Running this in CI

An eval suite nobody runs is documentation. But an eval suite wired naively into CI is worse than
none, because it teaches the team to ignore a red build.

The split follows straight from the tiers in 2.1: **tier 1 gates, tier 3 reports.** Deterministic
trajectory checks either pass or catch a real regression. Judge scores move between runs on
identical code — this repo has watched the same simulation case score 0.333, then 0.667, then pass.
Put that on the merge path and within a fortnight everyone is clicking "re-run failed jobs" without
reading the output.

So: three jobs, with sharply different jobs to do.

#### Job 1 — free, and it runs first

```yaml
unit:
  name: unit (free, no model)
  steps:
    - run: uv sync --extra eval
    - name: Deterministic logic
      run: uv run pytest tests/test_unit_parsing.py tests/test_routing_guard.py
                          tests/test_theme_selection.py tests/test_custom_metrics.py -q
    - name: Conformance replay
      run: uv run adk test writing_pipeline
```

No model, no network, no API key, seconds to run. It covers the verdict parser, the style
measurements, the routing guard, the question-selection resolution, and the custom metrics
themselves — plus conformance replay, which diffs a recorded event stream against a **mocked** model
and so costs nothing.

Putting it first is deliberate: if the regex that drives the whole refinement loop is broken, you
want to know before spending money finding out.

#### Job 2 — the gate

```yaml
evals-fast:
  name: evals (tier 1, gating)
  needs: unit
  if: github.event_name != 'schedule'
  steps:
    - name: Routing and sub-agent evals
      env: { GOOGLE_API_KEY: "${{ secrets.GOOGLE_API_KEY }}" }
      run: uv run pytest tests/ -m "not judge and not live" -q

    - name: CLI smoke test
      run: |
        uv run adk eval writing_pipeline \
          evals/evalsets/routing.evalset.json:route_broad_theme \
          --config_file_path evals/configs/fast.json --print_detailed_results
```

The marker expression is the whole design. `-m "not judge and not live"` selects trajectory and
custom-metric cases, excludes anything that calls a judge, and excludes anything that touches the
network — search is stubbed from the canned corpus, so runs are reproducible. Cents, and a few
minutes.

The second step exists for a different reason: it runs the exact command this article tells you to
type. Documentation rots silently; a CI job that runs the documented command turns a stale README
into a failing build.

#### Job 3 — the dashboard

```yaml
evals-judge:
  name: evals (tier 3, reporting)
  if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'
  steps:
    - name: Rubric, hallucination and simulation evals
      id: judge
      continue-on-error: true          # <- deliberate
      run: uv run pytest tests/ -m judge --live-search --num-runs=3 -q | tee judge-results.txt

    - uses: actions/upload-artifact@v4
      with:
        name: eval-history-${{ github.run_number }}
        path: |
          judge-results.txt
          writing_pipeline/.adk/eval_history/
```

Three things worth pointing at.

**`continue-on-error: true` is the point, not a shortcut.** This job reports; it does not block. It
emits a warning annotation when scores regress and lets the merge through.

**`--num-runs=3`** buys some averaging, because a single judged run is one sample of a distribution.
Recall what it actually does: it compares the *mean* across runs and invocations to the threshold —
it smooths, it does not require 3-of-3.

**The artifact upload is not an afterthought.** `.adk/eval_history/*.evalset_result.json` carries
the entire final session, which is the only place `iterations`, `converged_early` and `style_report`
survive — no metric reports them. Keeping the history is what lets you chart convergence over weeks
instead of staring at one number.

#### What this does not cover

Worth saying plainly, because CI creates a feeling of safety proportional to how green it is.

The suite would not have caught the bug that mattered most in this project. The
human-in-the-loop step proposed three questions and let a human approve one — and a human in the
browser had no way to choose the *second*. Every trajectory was correct, every state assertion
passed, the article came out fine. It was visible only by opening the UI and trying to use it.

> Green CI means the behaviours you thought to describe still hold. It says nothing about the ones
> you never thought to describe.

---

> Five fixed cases now protect every routing branch and the research gate. What they cannot protect
> is the conversation that goes somewhere none of them anticipated.

---

## 3. What Happens Beyond Fixed Test Cases?

### 3.1 How can ADK evaluate unpredictable conversations?

**Fixed prompts cannot represent every conversation path.** A writing assistant may need missing
details from the user. It may ask for the target audience, desired depth, or preferred format.
Different agents can ask those questions in different orders.

ADK user simulation addresses this with a `ConversationScenario`. The scenario defines a starting
prompt, a conversation plan, and an optional persona. A model then generates each next user message
from the plan and the conversation history.

This is the second form an `EvalCase` can take. A case carries a recorded `conversation` **or** a
`conversation_scenario`, never both — and the difference is exactly the difference between replaying
a script and rehearsing with a partner.

#### The scenario

For this pipeline, one scenario starts with a question about quantum computing. The user then asks
for a practical angle, rejects unexplained mathematics, and later changes the audience to software
engineers:

```json
{
  "eval_id": "audience_switches_mid_conversation",
  "conversation_scenario": {
    "starting_prompt": "How does quantum computing change what software engineers can actually build?",
    "conversation_plan": "1. Open with the question above.\n2. Ask for a more practical angle -- what changes for working engineers, not the physics.\n3. Reject any unexplained mathematics...\n4. Change the audience: say the piece is now for senior software engineers...\n5. Confirm the final article reflects BOTH the practical angle and the new audience.",
    "user_persona": {
      "id": "impatient_engineer",
      "description": "A senior software engineer who reads fast, dislikes hand-waving, and states requirements plainly. Does not help the agent recover.",
      "behaviors": [
        {
          "name": "rejects_unexplained_math",
          "behavior_instructions": [
            "If the response introduces notation or jargon without a plain-language explanation, say so and ask for plain words.",
            "Do not explain the mathematics yourself, and do not pretend to follow it."
          ],
          "violation_rubrics": ["The user accepted unexplained mathematics without objecting."]
        }
      ]
    }
  }
}
```

**Step 4 is the whole point.** The correct behaviour on that turn depends on what the simulated user
said two turns earlier. There is no trajectory to record, because it is different every run.

#### The persona changes how the plan is expressed

The plan says *what* the user wants; the persona says *how they behave while wanting it*. A novice
waits for questions and answers plainly. An expert provides details proactively and corrects
inaccuracies. An evaluator follows the planned checks without helping the agent recover.

That last one is the useful default for testing. A cooperative simulated user papers over exactly
the failures you are trying to find.

The `violation_rubrics` field is subtle and worth pausing on: it describes how the **simulator**
fails, not the agent. It feeds the metric that scores the user side.

#### What simulation tests that one-turn datasets miss

- **Clarification:** does the coordinator ask for information that materially affects the article?
- **Memory:** does the writer retain the audience and format across later revisions?
- **Recovery:** does the system correct earlier content after a late constraint?
- **Completion:** does the conversation end with an article satisfying the full plan?

#### Two metrics, because the user is also a model

```json
{
  "criteria": {
    "rubric_based_multi_turn_trajectory_quality_v1": { "threshold": 0.7, "rubrics": [...] },
    "per_turn_user_simulator_quality_v1": { "threshold": 0.7 }
  },
  "userSimulatorConfig": { "model": "gemini-2.5-flash", "maxAllowedInvocations": 6 }
}
```

The first scores the **agent**. The second scores the **simulator** — did it follow its own plan, or
drift into being a different, easier user?

That second metric is what turns *"the simulator's behaviour must be inspected"* from advice into a
number. **An eval whose user side you cannot trust is not an eval.** And it earned its keep here
immediately.

The first runs of this scenario failed — on the *simulator* metric, at 0.333 and then 0.667, while
the agent metric passed cleanly every time. The agent was fine. The cause was one config line:

```json
"userSimulatorConfig": { "maxAllowedInvocations": 6 }
```

`maxAllowedInvocations` is the stop condition. A simulated conversation has no natural end, so
something has to cap it — but the plan has **five** steps, and a six-turn budget cut the simulator
off before it finished. The metric correctly scored that as the simulator failing to follow its own
plan. Raising the limit to 8 makes it pass.

Two lessons, both cheap to learn from someone else:

- **The stop condition and the simulator-quality metric interact.** Set the budget above the number
  of steps in your plan, or a perfectly good simulator scores badly for running out of room.
- **Scoring the simulator separately is what made this findable at all.** With only an agent metric,
  that run reads as a clean pass and the truncated conversation goes unnoticed.

#### Two things that bite

**A simulated user cannot answer a confirmation dialog.** The first version of this scenario opened
with *"Write something about quantum computing"* — a broad theme, so the coordinator routed to the
theme agent, which proposed three questions and paused for a human. The simulator replies in **text**;
resuming a tool confirmation needs a `FunctionResponse` carrying a runtime-generated id. Neither side
could move, and the run burned six turns of *"I'm waiting for the article"* against *"here are three
questions"*.

The failure mode is a **deadlock, not an error** — nothing raises, you just pay for six turns of
nothing. The same limitation that stops a static case expressing the HITL *resume* stops a simulated
one, so the scenario now opens with a specific question that routes straight to refinement.

**Three of the multi-turn metrics need a GCP project.** `multi_turn_task_success_v1`,
`multi_turn_trajectory_quality_v1` and `multi_turn_tool_use_quality_v1` route through a Vertex AI
facade and fail with `PERMISSION_DENIED` on an AI Studio key — reporting `NOT_EVALUATED` rather than
raising. The `rubric_based_multi_turn_trajectory_quality_v1` variant does the same job through the
local judge, with rubrics you write yourself.

#### Simulation does not replace curated cases

The simulator is another model. Its behaviour must be inspected, constrained, and evaluated — which
is what `per_turn_user_simulator_quality_v1` is for. Real user traces should still supply the
highest-value regression cases.

> Fixed cases protect known behaviour. Simulation explores changing conversation paths.

---

### 3.2 When are custom metrics and conformance tests useful?

**Built-in metrics cannot encode every business rule.** ADK supports custom Python metrics that
receive actual invocations, optional expected invocations, and an optional conversation scenario.
The metric returns an overall score and per-invocation results.

The writing pipeline could add custom checks for:

- **Loop efficiency:** the workflow stays within the configured refinement limit.
- **Research discipline:** search runs only when the critic identifies a factual issue.
- **Citation coverage:** important factual claims include a source reference.
- **State integrity:** required keys exist before each dependent agent runs.
- **Budget compliance:** the run stays within a defined model-call or tool-call budget.

Three of those five are built in this repo. Here is how.

#### A custom metric is a config entry plus a function

```json
{
  "criteria": {
    "tool_name_trajectory_v1": { "threshold": 1.0, "matchType": "IN_ORDER" }
  },
  "customMetrics": {
    "tool_name_trajectory_v1": {
      "codeConfig": { "name": "evals.metrics.tool_names.tool_name_trajectory_v1" }
    }
  }
}
```

Two things worth noticing. `matchType` is not a field ADK defines for custom metrics — `BaseCriterion`
sets `extra="allow"`, so your own options ride along beside `threshold` with no framework change.

And this metric compares **names only**, which is 2.1's argument-equality trap solved: the paraphrase
that scored 0.0 under the built-in metric scores 1.0 here, without weakening the assertion about
*which* tools ran.

#### Negative assertions, which no built-in metric can express

"Research must not run without a directive" is a rule, and `tool_trajectory_avg_score` has no way to
say it. Prefixing an expected name with `!` forbids the call:

```json
"tool_uses": [
  { "name": "start_from_theme", "args": {} },
  { "name": "!start_new_piece", "args": {} }
]
```

meaning *`start_from_theme` must appear; `start_new_piece` must not*. That lives in the **case**, not
the config, because what a scenario forbids is part of that scenario's definition of correctness and
differs case by case.

#### The best custom metrics import the code the pipeline already depends on

The whole `RefinementAgent` loop turns on one regex. `parse_verdict` reads the critic's text and
decides stop-or-continue, and if continue, research-or-rewrite. It is deliberately tolerant:
unparseable text falls through to `revise`/`stylistic` rather than crashing.

That tolerance is right at runtime and terrible as a silent failure. If the critic drifts and stops
emitting `VERDICT:`, nothing breaks loudly — the loop simply never approves early and never runs
research again. Iterations go up, grounding quietly disappears, and every test that only looks at the
final article still passes.

So `verdict_parseable_v1` imports the very same function the pipeline uses:

```python
from writing_pipeline.orchestration import parse_verdict
```

There is no second implementation to drift from the first. Run it on fabricated responses — no model,
no cost, instant:

```
 1.0  a clean approval
 1.0  a clean revision
 0.0  no tag -- parser would silently default
 0.0  empty response
```

The third row is the one that matters. `parse_verdict` returns `revise`/`stylistic` for *"The draft
looks good to me!"* — perfectly safe at runtime, completely wrong as a signal.

The same trick gives `style_guardrail_v1`, which re-runs the writer callback's own `measure_style` on
the final response. It is the honest workaround for the fact that no metric can read
`state["style_report"]`. What is lost is *when*: the callback sees every draft, the metric sees only
the last one.

Of the five checks above, **loop efficiency** and **research discipline** are now real. Citation
coverage, state integrity and budget compliance are left as exercises with a clear path.

---

Custom metrics answer whether behaviour meets a domain rule. **Conformance testing answers a
different question: did recorded behaviour change?**

ADK conformance tests record model requests, model responses, tool calls, and session data as a
baseline. Replay mode compares future runs with those recordings, and a CLI failure can block a pull
request.

The two questions are worth separating explicitly:

| | Eval sets | Conformance |
| --- | --- | --- |
| Asks | *is the behaviour correct?* | *did the behaviour change?* |
| Model | real, costs tokens | **mocked**, replays recordings |
| Cost | cents to dollars | free |
| Determinism | non-deterministic | exact |
| Fails when | the agent gets it wrong | the event stream differs at all |

```bash
uv run adk test writing_pipeline            # replay against the recordings
uv run adk test writing_pipeline --rebuild  # re-record after an intended change
```

A seed file is just the user turns:

```json
{"events": [{"author": "user", "content": {"role": "user", "parts": [{"text": "..."}]}}]}
```

`--rebuild` runs the **real** agent and overwrites the recordings, so treat it like accepting a
snapshot diff: read what changed before committing it.

This is useful after changing a prompt, upgrading ADK, replacing a model, or modifying a tool schema.
It catches drift that a broad quality rubric may accept.

The trade-off is brittleness. A harmless model wording change can break a strict recording.
**Conformance should protect narrow protocol boundaries, not every natural language token.**

Two caveats found by actually running it:

- **Multi-turn recordings do not replay.** A two-turn recording fails on replay *immediately after
  being recorded*, with no code change in between: the runner sorts all events into one flat list
  before comparing, so events from the second turn sort in among the first, and it ends up diffing a
  turn-1 event against a turn-2 event. Single-turn recordings replay exactly. ADK's runner has a
  built-in `_xfail` filename convention, which is the honest way to keep the recording while marking
  the limitation.
- **Tools still run for real.** Replay mocks the model, not the tools, so a recording whose path
  reaches `web_search` still hits the network every time.

ADK also documents live conformance mode as work in progress.

---

### 3.3 Where does ADK fit among other evaluation frameworks?

**ADK is strongest when evaluation stays close to the agent runtime.** It understands invocations,
sub-agent responses, tool trajectories, sessions, and Studio traces. No separate instrumentation
layer is required for these native tests.

Dedicated evaluation platforms provide broader capabilities.

| Framework | Evaluation emphasis | Best fit |
| --- | --- | --- |
| Google ADK | Native eval sets, tool trajectories, rubrics, simulation, conformance | Teams already building agents with ADK |
| LangSmith | Cross-framework datasets, experiments, traces, flexible trajectory matching | Teams using LangChain or several runtimes |
| DeepEval | Pytest-style metrics, end-to-end traces, component-level evaluation | Local-first evaluation across frameworks |
| Phoenix | OpenTelemetry tracing, datasets, experiments, evaluator analysis | Open observability and experiment workflows |
| OpenAI Agents SDK | Built-in tracing connected to OpenAI evaluation and optimization tools | Systems centered on OpenAI models and services |

LangSmith offers strict, unordered, subset, and superset trajectory matching. DeepEval attaches
metrics to complete traces or individual components. Phoenix focuses on traced datasets and
repeatable experiments. The OpenAI Agents SDK connects runtime traces with OpenAI's evaluation,
fine-tuning, and distillation tooling.

**ADK's advantage is integration.** A session can move from Studio to an eval set, then into the CLI
or `pytest`.

**Its limitation is the same integration.** The native evaluation model is most valuable for ADK
applications, while external platforms are easier to standardize across several frameworks.

The frameworks are not mutually exclusive. ADK can provide framework-native regression checks; an
OpenTelemetry platform can then monitor production traces and compare experiments across
applications.

The practical choice depends on the testing boundary. Use ADK when the main question is whether an
ADK agent still behaves correctly. Add an external platform when the team needs cross-framework
observability, centralized experiment management, or production-wide evaluation.

---

### What writing these evals actually found

Five things, none of which was visible from reading the code.

**1. The coordinator revised a draft that did not exist.** `COORDINATOR_INSTRUCTION` already said
*"if there is no draft, never choose route 3"*. The model did it anyway, seeding a critique and
transferring into refinement with nothing to revise. The fix was a guard in the tool itself, which
refuses without transferring so the coordinator can recover. **A prompt is a request; a guard is a
guarantee.**

**2. The pipeline answered with the critic's verdict, not the article.** The loop's last sub-agent is
the critic, so every run ended on `"VERDICT: approve"`. Wrong for a user in `adk web`, and it meant
every final-response metric was scoring the wrong text — `hallucinations_v1` scored **0.0** on a
perfectly good article. `RefinementAgent` now ends by emitting the draft.

**3. Five metrics quietly need a GCP project**, reporting `NOT_EVALUATED` rather than failing loudly —
so a run can look green while measuring nothing.

**4. A simulated user cannot answer a confirmation dialog**, so any scenario crossing the
human-in-the-loop pause deadlocks rather than erroring. And a simulator budget set below the length
of its own plan makes a working simulator look broken — visible only because the simulator is scored
separately from the agent.

**5. The human-in-the-loop step could not be used by a human.** The theme agent paused with
`request_confirmation`, which is a *yes/no* primitive — its reply is `{"confirmed": bool}`. So
`adk web` could only offer Confirm and Reject, and a person asked to pick one of three questions had
no control that expressed "the second one". Confirming silently accepted the first.

This is the one worth sitting with. **No eval in this repo could have caught it.** The trajectory
was right, the state was right, the article came out fine, every test passed. It surfaced only by
opening the browser and trying to use the feature — after it had been built, documented, and
written about.

The fix was to stop reaching for the wrong primitive. ADK's `request_input` carries a
`response_schema`, which is what gives a client something to render a real choice with, and what
makes "or write your own question" expressible at all. Resolution then happens in Python rather than
in the model, so "1" reliably means the second question — and an empty answer now refuses instead of
quietly defaulting to the first.

Every one of them was a place the architecture had traded visibility for something else —
agent-as-tool for isolation, direct `actions` for deterministic routing, a custom `BaseAgent` for a
branch a `LoopAgent` could not express. The trades were all deliberate and all still right.

> The evals did not change the design. They made the price of it explicit.
