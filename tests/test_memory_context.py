"""Follow-up detection + conversation context builder."""
from rag.conversation_context import (is_followup_question, build_conversation_context,
                                      last_user_question)
from rag.conversation_store import Message


def _m(role, content):
    return Message("id", "c", role, content, None, "2026-01-01T00:00:00Z")


def test_followup_detection_true_cases():
    for q in ["what about loading it?", "can you show me the full example?",
              "explain that", "continue", "same for fastapi", "what if it's on CPU?",
              "and how do I load it back?"]:
        assert is_followup_question(q), q


def test_followup_detection_false_for_standalone():
    for q in ["How do I install pandas?",
              "What are the parameters of torch.save?",
              "How do I create a FastAPI route with a path parameter?"]:
        assert not is_followup_question(q), q


def test_context_builder_formats_and_bounds():
    msgs = [_m("user", "How do I move a tensor to GPU?"),
            _m("assistant", "Use tensor.to('cuda')."),
            _m("user", "what about loading it?")]
    ctx = build_conversation_context(msgs)
    assert ctx.startswith("Previous conversation:")
    assert "User:" in ctx and "Assistant:" in ctx


def test_context_builder_respects_max_chars():
    msgs = [_m("user", "x" * 500) for _ in range(8)]
    ctx = build_conversation_context(msgs, max_chars=300)
    assert len(ctx) <= 300 + len("Previous conversation:\n") + 5


def test_last_user_question():
    msgs = [_m("user", "first?"), _m("assistant", "a"), _m("user", "second?")]
    assert last_user_question(msgs) == "second?"
    assert last_user_question([_m("assistant", "a")]) is None
