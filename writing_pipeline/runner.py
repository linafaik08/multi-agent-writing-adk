"""Execute agents programmatically and collect metrics.

ADK ships ``adk web`` / ``adk run`` for interactive use, but to capture the
numbers the article wants we run the pipeline ourselves: a ``Runner`` over an
``InMemorySessionService``, iterating the async event stream.

Two entry points:

  * ``run_pipeline``      -- runs the whole theme -> writer/critic pipeline.
  * ``run_single_agent``  -- runs one agent in isolation (seed its inputs via
                             ``initial_state``). Used by the notebook to inspect
                             each role's raw behaviour before running the loop.

Both are ``async``. From a plain script use ``asyncio.run(...)``; in a Jupyter
cell (which already has a running event loop) just ``await`` them.
"""

import uuid

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agent import root_agent
from .config import MAX_ITERATIONS, MODEL_NAME
from .metrics import RunMetrics

APP_NAME = "writing_pipeline"
USER_ID = "local"

# Any non-empty user message kicks the pipeline off; the theme agent ignores
# its content and picks a topic from scratch.
_KICKOFF = types.Content(role="user", parts=[types.Part(text="Begin.")])


async def _drive(agent, initial_state=None, on_event=None) -> tuple[dict, RunMetrics]:
    """Run ``agent`` to completion, returning (final_state, metrics)."""
    session_service = InMemorySessionService()
    session_id = str(uuid.uuid4())
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
        state=initial_state or {},
    )

    runner = Runner(
        agent=agent,
        app_name=APP_NAME,
        session_service=session_service,
    )
    metrics = RunMetrics(model_name=MODEL_NAME, max_iterations=MAX_ITERATIONS)

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=_KICKOFF,
    ):
        metrics.observe(event)
        if on_event is not None:
            on_event(event)

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    return dict(session.state), metrics


async def run_pipeline(on_event=None) -> tuple[dict, RunMetrics]:
    """Run the full pipeline.

    ``on_event`` is an optional callback invoked for every ADK event, so a
    caller (e.g. the notebook) can display drafts and critiques as they stream.
    Returns the final session state (``topic`` / ``draft`` / ``critique``) and
    a populated ``RunMetrics``.
    """
    return await _drive(root_agent, on_event=on_event)


async def run_single_agent(
    agent, initial_state=None, on_event=None
) -> tuple[dict, RunMetrics]:
    """Run one agent on its own.

    Seed whatever state its instruction reads via ``initial_state`` -- e.g.
    ``{"topic": "..."}`` for the writer, ``{"draft": "..."}`` for the critic.
    """
    return await _drive(agent, initial_state=initial_state, on_event=on_event)
