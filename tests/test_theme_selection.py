"""The human's choice actually reaching the pipeline. Free, instant, no model.

Background, because it is the whole reason this file exists.

The theme agent used to pause with ``request_confirmation``. That is a *yes/no*
primitive -- its reply is ``{"confirmed": bool}`` -- so ``adk web`` could only
render Confirm and Reject. Asked to pick one of three questions, a human had no
control that expressed "the second one", and confirming silently accepted the
first. Every test passed. The feature was unusable in the browser.

Nothing an eval set can express would have caught that: the trajectory was
correct, the state was correct, the article was fine. It was only visible by
opening the UI and trying to use it.

The replacement splits the job in three: ``propose_questions`` records the
candidates, ADK's ``adk_request_input`` asks (with a ``response_schema``, which
is what lets a client render a real choice), and ``select_question`` resolves
the answer. Resolution is deliberately **in Python, not in the model**, so these
tests pin it exactly.
"""

from __future__ import annotations

import pytest

from writing_pipeline.agent import propose_questions, select_question

Q = [
    "How do volcanic eruptions shape climate for years afterwards?",
    "What decides whether a volcano erupts explosively or gently?",
    "What lives in the water around volcanic vents?",
]


class FakeActions:
    def __init__(self):
        self.transfer_to_agent = None
        self.skip_summarization = None


class FakeToolContext:
    def __init__(self, state=None):
        self.state = dict(state or {})
        self.actions = FakeActions()


# --- propose_questions ------------------------------------------------------


def test_propose_questions_records_candidates_without_pausing():
    """It stores; it does not ask. Asking is adk_request_input's job now."""
    ctx = FakeToolContext()
    result = propose_questions(list(Q), ctx)

    assert ctx.state["candidates"] == Q
    assert result["candidates"] == Q
    # Crucially: no transfer. The run must reach the human first.
    assert ctx.actions.transfer_to_agent is None


def test_propose_questions_drops_blanks():
    ctx = FakeToolContext()
    propose_questions(["  a  ", "", "   ", "b"], ctx)
    assert ctx.state["candidates"] == ["a", "b"]


# --- select_question: choosing by number ------------------------------------


@pytest.mark.parametrize("answer, expected", [("0", Q[0]), ("1", Q[1]), ("2", Q[2])])
def test_zero_based_index(answer, expected):
    """The prompt numbers the list from 0, so 0/1/2 must map straight through."""
    ctx = FakeToolContext({"candidates": Q})
    result = select_question(answer, ctx)

    assert result["selected_question"] == expected
    assert result["resolved_by"] == "index"
    assert ctx.state["selected_question"] == expected
    assert ctx.actions.transfer_to_agent == "refinement_agent"


def test_one_based_index_is_tolerated():
    """Humans reading a numbered list often count from 1. '3' can only mean the
    third question, so accept it rather than treating it as a written question."""
    ctx = FakeToolContext({"candidates": Q})
    assert select_question("3", ctx)["selected_question"] == Q[2]


def test_the_second_question_is_actually_reachable():
    """The exact thing the old design could not do, stated as a test."""
    ctx = FakeToolContext({"candidates": Q})
    assert select_question("1", ctx)["selected_question"] == Q[1]
    assert ctx.state["selected_question"] != Q[0], "must not silently pick the first"


def test_whitespace_around_the_answer():
    ctx = FakeToolContext({"candidates": Q})
    assert select_question("  2  ", ctx)["selected_question"] == Q[2]


# --- select_question: writing your own --------------------------------------


def test_free_text_is_taken_as_the_question():
    ctx = FakeToolContext({"candidates": Q})
    written = "Why do some volcanoes ooze instead of exploding?"

    result = select_question(written, ctx)

    assert result["selected_question"] == written
    assert result["resolved_by"] == "edited"
    assert ctx.actions.transfer_to_agent == "refinement_agent"


def test_out_of_range_number_is_treated_as_written_text():
    """'9' is not a candidate. Better to carry it forward as the human's own
    words than to silently clamp to a question they did not choose."""
    ctx = FakeToolContext({"candidates": Q})
    result = select_question("9", ctx)
    assert result["selected_question"] == "9"
    assert result["resolved_by"] == "edited"


def test_free_text_works_even_with_no_candidates_recorded():
    ctx = FakeToolContext()
    written = "What makes a supervolcano super?"
    assert select_question(written, ctx)["selected_question"] == written


# --- select_question: refusing to guess -------------------------------------


@pytest.mark.parametrize("answer", ["", "   ", None])
def test_empty_answer_refuses_rather_than_defaulting(answer):
    """The old bug, pinned so it cannot come back.

    An empty answer must NOT quietly become "the first question". The pipeline
    asks again instead.
    """
    ctx = FakeToolContext({"candidates": Q})

    result = select_question(answer, ctx)

    assert result["error"] == "no_choice"
    assert "selected_question" not in ctx.state
    assert ctx.actions.transfer_to_agent is None, "must not proceed on no answer"


def test_selection_is_what_the_writer_will_read():
    """select_question writes the key the writer's instruction interpolates."""
    ctx = FakeToolContext({"candidates": Q})
    select_question("1", ctx)
    assert ctx.state["selected_question"] == Q[1]
