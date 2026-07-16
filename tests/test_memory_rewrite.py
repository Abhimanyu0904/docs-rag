"""Deterministic follow-up rewriting (no LLM)."""
from rag.conversation_context import rewrite_followup_question
from rag.conversation_store import Message


def _hist(*qs):
    return [Message(f"id{i}", "c", "user", q, None, "2026-01-01T00:00:00Z")
            for i, q in enumerate(qs)]


def test_standalone_question_unchanged():
    r = rewrite_followup_question("How do I install pandas?", _hist("unrelated topic"), [])
    assert r["was_rewritten"] is False
    assert r["rewritten_question"] == "How do I install pandas?"
    assert r["reason"] == "standalone"


def test_followup_is_rewritten_with_prior_topic():
    hist = _hist("How do I save a PyTorch model checkpoint?")
    r = rewrite_followup_question("how do I load it again?", hist, ["pytorch"])
    assert r["was_rewritten"] is True
    rq = r["rewritten_question"].lower()
    assert "save" in rq and "checkpoint" in rq and "load" in rq      # carries topic + follow-up
    assert "pytorch" in rq                                            # library hint


def test_followup_with_no_history_is_unchanged():
    r = rewrite_followup_question("what about loading it?", [], ["pytorch"])
    assert r["was_rewritten"] is False                               # nothing to anchor to


def test_metadata_object_shape():
    r = rewrite_followup_question("continue", _hist("How do I use LoRA?"), ["peft"])
    assert set(r) == {"was_rewritten", "original_question",
                      "rewritten_question", "reason"}
