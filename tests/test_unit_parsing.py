"""The tests that need no model, no network, and no ADK eval harness.

Start here, deliberately. The article's point is that evaluation is a ladder,
not a single tool: an eval set is the right instrument for "did the agent take
the right route", but the two pieces of *deterministic* logic the pipeline
depends on -- the critic's verdict parser and the style detector -- are plain
functions, and plain functions deserve plain tests.

They are also the two places where a silent regression is most expensive.
``parse_verdict`` defaults to ``revise``/``stylistic`` on unparseable text, so a
broken regex does not crash the loop: it quietly stops the research branch from
ever firing. Nothing in an eval set would catch that. This file would.
"""

import pytest

from writing_pipeline.config import (
    DRAFT_WORD_MAX,
    DRAFT_WORD_MIN,
    SENTENCE_WORD_CEILING,
)
from writing_pipeline.guardrails import measure_style
from writing_pipeline.orchestration import parse_verdict


# --- parse_verdict ----------------------------------------------------------
# The contract the whole RefinementAgent loop rests on. Three outcomes matter:
# approve (stop), revise+factual (research branch), revise+stylistic (rewrite).


@pytest.mark.parametrize(
    "critique, approved, category",
    [
        # -- the happy paths, exactly as the critic is instructed to answer ---
        ("VERDICT: approve", True, ""),
        ("VERDICT: revise\nCATEGORY: factual\nFIXES:\n1. Cite the M4 result.", False, "factual"),
        ("VERDICT: revise\nCATEGORY: stylistic\nFIXES:\n1. Shorten sentence 3.", False, "stylistic"),
        # -- tolerance the parser deliberately allows ------------------------
        ("verdict: APPROVE", True, ""),                    # case-insensitive
        ("Verdict : approve", True, ""),                   # space before colon
        ("Some preamble.\nVERDICT: approve\nTrailing.", True, ""),  # embedded
        ("VERDICT:revise\nCATEGORY:factual", False, "factual"),     # no spaces
        # -- the safe failure mode, which is the interesting half ------------
        # Unparseable text must never auto-approve, and must never claim
        # "factual" (which would trigger a research call on garbage).
        ("", False, "stylistic"),
        (None, False, "stylistic"),
        ("The draft looks good to me!", False, "stylistic"),
        ("VERDICT: looks-fine", False, "stylistic"),       # unknown verdict
        ("VERDICT: revise\nCATEGORY: vibes", False, "stylistic"),   # unknown category
    ],
)
def test_parse_verdict(critique, approved, category):
    verdict = parse_verdict(critique)
    assert verdict.approved is approved
    assert verdict.category == category


def test_approve_discards_feedback():
    """An approval carries no feedback -- the loop stops, nothing to act on."""
    verdict = parse_verdict("VERDICT: approve\nCATEGORY: factual\nFIXES:\n1. ignored")
    assert verdict.approved is True
    assert verdict.feedback == ""


def test_revise_keeps_full_text_as_feedback():
    """On revise, the whole critique becomes the research directive verbatim.

    RefinementAgent hands `feedback` straight to the writer as
    ``research_directive``, so anything the parser drops here is lost to the
    research pass.
    """
    critique = "VERDICT: revise\nCATEGORY: factual\nFIXES:\n1. Ground the ARIMA claim."
    verdict = parse_verdict(critique)
    assert "Ground the ARIMA claim." in verdict.feedback


def test_unparseable_text_never_triggers_research():
    """The property that matters, stated as a property.

    A garbled critique costs one wasted rewrite. A garbled critique that reads
    as `factual` costs a wasted rewrite *and* a web search.
    """
    for junk in ["", "???", "I think it's fine", "ERROR: model timeout"]:
        verdict = parse_verdict(junk)
        assert verdict.category != "factual", f"{junk!r} would have triggered research"


# --- measure_style ----------------------------------------------------------
# The deterministic half of quality. The critic reads this report; if the
# measurements are wrong, the critic is arguing from bad evidence.


def _draft_of(word_count: int) -> str:
    """A draft of exactly `word_count` words, in sentences of 10."""
    words = ["word"] * word_count
    sentences = [
        " ".join(words[i : i + 10]) + "." for i in range(0, word_count, 10)
    ]
    return " ".join(sentences)


def test_length_ok_inside_the_band():
    report = measure_style(_draft_of(200))
    assert report["total_words"] == 200
    assert report["length_ok"] is True
    assert report["length_target"] == [DRAFT_WORD_MIN, DRAFT_WORD_MAX]


@pytest.mark.parametrize("count", [DRAFT_WORD_MIN - 1, DRAFT_WORD_MAX + 1])
def test_length_not_ok_outside_the_band(count):
    assert measure_style(_draft_of(count))["length_ok"] is False


@pytest.mark.parametrize("count", [DRAFT_WORD_MIN, DRAFT_WORD_MAX])
def test_band_is_inclusive(count):
    """Both edges count as fine -- the writer is not punished for landing exactly on target."""
    assert measure_style(_draft_of(count))["length_ok"] is True


def test_long_sentences_are_flagged_by_word_count():
    long_sentence = " ".join(["word"] * (SENTENCE_WORD_CEILING + 1)) + "."
    short_sentence = "This one is short."
    report = measure_style(f"{short_sentence} {long_sentence}")
    assert len(report["long_sentences"]) == 1
    assert report["long_sentences"][0].startswith("word word")


def test_sentence_at_the_ceiling_is_not_flagged():
    at_ceiling = " ".join(["word"] * SENTENCE_WORD_CEILING) + "."
    assert measure_style(at_ceiling)["long_sentences"] == []


def test_sentences_split_on_all_terminators():
    """`?` and `!` end sentences too -- otherwise a question merges into its
    neighbour and gets flagged as one long sentence."""
    text = "Is this a question? Yes it is! And this is a statement."
    assert measure_style(text)["long_sentences"] == []


def test_em_dashes_are_counted_not_hyphens():
    report = measure_style("An em dash — here, and a hyphen-joined word there.")
    assert report["em_dash_count"] == 1


def test_passive_voice_candidates():
    report = measure_style("The model was trained on text. Researchers built it.")
    assert report["passive_voice_candidates"] == ["was trained"]


def test_active_voice_is_clean():
    report = measure_style("Researchers trained the model. It forecasts demand.")
    assert report["passive_voice_candidates"] == []


def test_report_shape_is_stable():
    """The critic's prompt interpolates this dict. Adding or renaming a key is
    a prompt change, so pin the shape."""
    assert set(measure_style("A short draft.")) == {
        "total_words",
        "length_ok",
        "length_target",
        "long_sentences",
        "sentence_word_ceiling",
        "em_dash_count",
        "passive_voice_candidates",
    }
