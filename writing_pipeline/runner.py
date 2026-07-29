"""Execute the pipeline programmatically and collect metrics.

ADK ships ``adk web`` / ``adk run`` for interactive use, but to capture the
numbers the article wants we run the pipeline ourselves: a ``Runner`` over the
``App`` (so the ``MetricsPlugin`` is active), iterating the async event stream.

Two entry points:

  * ``run_pipeline``      -- runs the whole coordinator -> refinement pipeline.
                             Pass the user's request (a broad theme, a specific
                             question, or an adjustment); the coordinator routes
                             it. Defaults to a specific question so the CLI runs
                             end-to-end headless (theme selection needs a human).
  * ``run_single_agent``  -- runs one agent in isolation (seed its inputs via
                             ``initial_state``). Used by the notebook to inspect
                             each role before running the whole thing.

Metrics come from the App's ``MetricsPlugin`` rather than a hand-rolled loop:
the plugin collects token usage on every model call and state writes on every
event, globally across all agents.

Both entry points are ``async``. From a plain script use ``asyncio.run(...)``;
in a Jupyter cell just ``await`` them.
"""

import uuid

from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agent import app as pipeline_app
from .metrics import RunMetrics
from .plugins import MetricsPlugin

APP_NAME = "writing_pipeline"
USER_ID = "local"

# A specific question -> the coordinator takes route 2 (straight to refinement),
# which runs fully headless. A vague theme would route to the HITL theme agent,
# which needs a human and so can't complete from the CLI.
DEFAULT_PROMPT = "How are foundation models changing time series forecasting?"


def _metrics_of(app: App) -> RunMetrics:
    """Pull the RunMetrics off the App's MetricsPlugin."""
    for plugin in app.plugins:
        if isinstance(plugin, MetricsPlugin):
            return plugin.metrics
    raise RuntimeError("App has no MetricsPlugin registered")


async def _drive(
    app: App, prompt: str, initial_state=None, on_event=None
) -> tuple[dict, RunMetrics]:
    """Run ``app`` to completion on ``prompt``, returning (final_state, metrics)."""
    session_service = InMemorySessionService()
    session_id = str(uuid.uuid4())
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
        state=initial_state or {},
    )

    runner = Runner(app=app, session_service=session_service)
    message = types.Content(role="user", parts=[types.Part(text=prompt)])

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=message,
    ):
        if on_event is not None:
            on_event(event)

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    return dict(session.state), _metrics_of(app)


async def run_pipeline(
    prompt: str = DEFAULT_PROMPT, on_event=None
) -> tuple[dict, RunMetrics]:
    """Run the full pipeline on ``prompt``.

    ``on_event`` is an optional callback invoked for every ADK event, so a caller
    (e.g. the notebook) can display drafts and critiques as they stream. Returns
    the final session state and a populated ``RunMetrics`` (from the plugin).
    """
    return await _drive(pipeline_app, prompt, on_event=on_event)


async def run_single_agent(
    agent, initial_state=None, on_event=None, prompt: str = "Begin."
) -> tuple[dict, RunMetrics]:
    """Run one agent on its own, wrapped in a throwaway App so the plugin runs.

    Seed whatever state its instruction reads via ``initial_state`` -- e.g.
    ``{"selected_question": "..."}`` for the writer, ``{"draft": "..."}`` for the
    critic.
    """
    solo_app = App(
        name=APP_NAME,
        root_agent=agent,
        plugins=[MetricsPlugin()],
    )
    return await _drive(
        solo_app, prompt, initial_state=initial_state, on_event=on_event
    )


# ADK suspends the run on a long-running function call of this name; the client
# resumes by replying with a FunctionResponse carrying its id.
#
# This replaced ``adk_request_confirmation``. That one could only carry a
# yes/no, so a human in ``adk web`` got Confirm and Reject and no way to say
# "the second question" -- confirming silently accepted the first. See the note
# in agent.py.
_REQUEST_INPUT_FUNCTION_NAME = "adk_request_input"


async def run_theme_selection(
    theme: str, select: int = 0, edited: str | None = None, on_event=None
) -> tuple[dict, RunMetrics, list[str]]:
    """Drive the human-in-the-loop theme path end-to-end, answering for the human.

    The notebook-runnable version of the HITL path. A broad ``theme`` routes to
    the theme agent, which proposes three questions and then suspends on
    ``adk_request_input``. Here we answer programmatically instead of in
    ``adk web``: pick a candidate by index with ``select``, or write your own
    question with ``edited``.

    The reply is exactly what a person would type -- "1", or their own question
    -- so this exercises the same resolution path the UI does.

    Returns ``(final_state, metrics, candidates)`` -- the last being the three
    questions that were offered. ``metrics`` covers the post-selection refinement
    run (the plugin resets per run invocation, and the resume is a fresh one).
    """
    session_service = InMemorySessionService()
    session_id = str(uuid.uuid4())
    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state={}
    )
    runner = Runner(app=pipeline_app, session_service=session_service)

    # --- Pass 1: run until the theme agent asks -----------------------------
    request_id = None
    kickoff = types.Content(role="user", parts=[types.Part(text=theme)])
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=kickoff
    ):
        if on_event is not None:
            on_event(event)
        for call in event.get_function_calls():
            if call.name == _REQUEST_INPUT_FUNCTION_NAME:
                request_id = call.id

    # Candidates come from state, written by propose_questions -- not from the
    # model's prose in the request_input message, which nothing should re-parse.
    session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    candidates = list(session.state.get("candidates") or [])

    if request_id is None:
        # The coordinator didn't route to the theme agent (e.g. it read the
        # input as already specific). Nothing to resume.
        return dict(session.state), _metrics_of(pipeline_app), candidates

    # --- Pass 2: resume with the human's answer -----------------------------
    reply = edited if edited is not None else str(select)
    answer = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=request_id,
                    name=_REQUEST_INPUT_FUNCTION_NAME,
                    response={"result": reply},
                )
            )
        ],
    )
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=answer
    ):
        if on_event is not None:
            on_event(event)

    session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    return dict(session.state), _metrics_of(pipeline_app), candidates
