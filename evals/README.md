# Evaluation assets

The *why* behind all of this — what the harness can and cannot see, how the metrics differ, what
writing these evals found — is in
**[../notebooks/evaluation.ipynb](../notebooks/evaluation.ipynb)**. This file is just the map and
the commands.

```
evals/
  evalsets/    routing (5) · refinement (4) · quality (2) · simulation (1)
  configs/     fast · critic · critic_factual · quality · simulation
  metrics/     tool_names · verdict · style
  fixtures/    canned web-search results
  loading.py   load_eval_set / load_eval_config / only / register_custom_metrics
```

Two directories are *not* here, and both are forced by ADK:

- `writing_pipeline/tests/` — `adk test` conformance recordings must sit beside the agent package.
- `writing_pipeline/.adk/eval_history/` — where `adk eval` writes results (gitignored).

## Commands

```bash
uv sync --extra eval                               # nothing below works without this

uv run pytest tests/ -m "not judge and not live"   # the gate: cents, ~3 min
uv run pytest tests/ -m judge                      # the dashboard: dollars, minutes
uv run adk test writing_pipeline                   # conformance replay: free, mocked model
uv run jupyter lab notebooks/evaluation.ipynb      # the guided tour

uv run adk eval writing_pipeline \
  evals/evalsets/routing.evalset.json \
  --config_file_path evals/configs/fast.json \
  --print_detailed_results
```

## Which config scores which eval set

| Eval set | Config | Metric | Tier |
| --- | --- | --- | --- |
| `routing` | `fast` | `tool_name_trajectory_v1` | 1 |
| `refinement` (writer cases) | `fast` | `tool_name_trajectory_v1` | 1 |
| `refinement` (critic cases) | `critic`, `critic_factual` | `verdict_parseable_v1` | 1 |
| `quality` | `quality` | `rubric_based_final_response_quality_v1`, `hallucinations_v1` | 3 |
| `simulation` | `simulation` | `rubric_based_multi_turn_trajectory_quality_v1`, `per_turn_user_simulator_quality_v1` | 3 |

Different cases need different configs, which is one of the reasons the suite is driven from pytest
rather than a single `adk eval` invocation.

## Custom metrics

| Metric | What it does |
| --- | --- |
| `tool_name_trajectory_v1` | Compares tool **names only**, so LLM-authored arguments cannot fail a routing test. Supports `!name` in a case's `tool_uses` to forbid a call. |
| `verdict_parseable_v1` | Imports the production `parse_verdict`. Scores 0 when the parser would silently fall through to its tolerant default. |
| `style_guardrail_v1` | Re-runs `measure_style`, the same function the writer's callback uses. |

All three read their options off the criterion — `BaseCriterion` allows extra keys, so `matchType`
and `ignoreTools` ride along beside `threshold`.

> **Gotcha:** `adk eval` registers custom metrics itself; `AgentEvaluator` does not. Anything driving
> it from Python must call `evals.loading.register_custom_metrics()` first. `tests/conftest.py` does
> this in an autouse fixture.

## Known-failing on purpose

Four tests are non-strict `xfail`. None is a harness bug, and none should be quietly relaxed —
each measures a real gap, and lowering the threshold would delete the signal.

| Test | Measured |
| --- | --- |
| `test_final_draft_lands_in_the_length_band` | The writer undershoots the 180–220 band on most runs (153, 173, 174 observed) but not all. |
| `test_article_quality` | Has scored ~0.6 against the 0.75 rubric threshold, and has also passed. `hallucinations_v1` passes consistently. |
| `test_audience_switch_mid_conversation` | `per_turn_user_simulator_quality_v1` has scored 0.667 — exactly 2 of 3, the `numSamples: 3` panel splitting. |
| `test_routing[route_adjustment_without_draft]` | The guard always holds, but which route the coordinator recovers onto is the model's choice. The hard guarantee is pinned in `tests/test_routing_guard.py`. |
