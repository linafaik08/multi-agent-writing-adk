"""The routing precondition, pinned in code rather than hoped for in a prompt.

Background worth keeping: ``COORDINATOR_INSTRUCTION`` has always said "if there
is no draft, never choose route 3". The routing eval caught the model doing it
anyway on "make it shorter" with empty state -- it called
``adjust_current_draft``, which seeded a critique and transferred into
refinement with nothing to revise.

The fix was a guard in ``adjust_current_draft`` itself. These tests pin that
guard: they are free, instant, and deterministic, which is exactly what you want
for an invariant. The eval case that found the bug now asserts the *recovery*
(the coordinator picks a valid route instead), because with the guard in place
a refused call is harmless.
"""

from __future__ import annotations

import pytest

from writing_pipeline.agent import adjust_current_draft


class FakeActions:
    def __init__(self):
        self.transfer_to_agent = None
        self.skip_summarization = None


class FakeToolContext:
    """Just enough ToolContext for a routing tool: state plus actions."""

    def __init__(self, state):
        self.state = dict(state)
        self.actions = FakeActions()


@pytest.mark.parametrize("draft", ["", "   ", "\n\t "])
def test_refuses_when_there_is_no_draft(draft):
    ctx = FakeToolContext({"draft": draft})

    result = adjust_current_draft("make it shorter", ctx)

    assert result["error"] == "no_draft"
    # The three things that must NOT have happened:
    assert ctx.actions.transfer_to_agent is None, "must not hand off to refinement"
    assert "critique" not in ctx.state, "must not seed a critique"
    # And the model is told what to do instead, so it can recover.
    assert "start_from_theme" in result["message"]
    assert "start_new_piece" in result["message"]


def test_refuses_when_draft_key_is_absent_entirely():
    """A missing key and an empty string must behave the same."""
    ctx = FakeToolContext({})
    assert adjust_current_draft("make it shorter", ctx)["error"] == "no_draft"
    assert ctx.actions.transfer_to_agent is None


def test_routes_when_a_draft_exists():
    ctx = FakeToolContext({"draft": "An existing draft about volcanoes."})

    result = adjust_current_draft("make it shorter", ctx)

    assert result["route"] == "adjustment"
    assert ctx.actions.transfer_to_agent == "refinement_agent"
    # The instruction is seeded as critic feedback, tagged stylistic so the
    # first revision does not fire a research call.
    assert ctx.state["critique"] == (
        "VERDICT: revise\nCATEGORY: stylistic\nFIXES:\n1. make it shorter"
    )


def test_seeded_critique_parses_as_the_loop_expects():
    """The seeded critique is consumed by parse_verdict on the next pass, so
    the two have to agree. Pin the round trip, not just the string."""
    from writing_pipeline.orchestration import parse_verdict

    ctx = FakeToolContext({"draft": "An existing draft."})
    adjust_current_draft("cut the jargon", ctx)

    verdict = parse_verdict(ctx.state["critique"])
    assert verdict.approved is False
    assert verdict.category == "stylistic"
    assert "cut the jargon" in verdict.feedback
