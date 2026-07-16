"""Build compact conversation context + detect follow-up questions (no LLM)."""
import re

from rag.conversation_store import Message

# Phrases / pronouns that signal a follow-up referring to earlier turns.
_FOLLOWUP_PATTERNS = [
    r"^\s*(what|how) about\b",
    r"^\s*(and|also|then)\b",
    r"^\s*(can you )?(show|give)\b.*\b(it|that|this|example|full)\b",
    r"^\s*(explain|expand on|elaborate on|continue|go on)\b",
    r"^\s*same\b.*\b(for|in|with)\b",
    r"^\s*what if\b",
    r"\b(it|that|this|those|these|them|its|their)\b",   # pronoun with no clear noun
    r"^\s*(yes|no|why|why not)\b",
]
_FOLLOWUP_RE = [re.compile(p, re.IGNORECASE) for p in _FOLLOWUP_PATTERNS]

# A standalone-looking question usually names a concrete topic; short pronoun-y ones don't.
_MAX_FOLLOWUP_WORDS = 12


def is_followup_question(question: str) -> bool:
    """Heuristic: does this question depend on earlier conversation context?"""
    q = question.strip()
    if not q:
        return False
    words = q.split()
    # Very short questions are usually follow-ups ("continue", "show the example").
    short = len(words) <= _MAX_FOLLOWUP_WORDS
    has_signal = any(rx.search(q) for rx in _FOLLOWUP_RE)
    # A pronoun-only signal counts only when the question is also short (avoid false
    # positives on long, self-contained questions that happen to contain "it").
    if has_signal and (short or _FOLLOWUP_RE[0].search(q) or _FOLLOWUP_RE[1].search(q)
                       or _FOLLOWUP_RE[3].search(q) or _FOLLOWUP_RE[4].search(q)):
        return True
    return False


def build_conversation_context(messages: list[Message], max_chars: int = 3000) -> str:
    """Compact recent dialogue for the prompt — short, no full source text."""
    recent = messages[-8:]
    lines = []
    for m in recent:
        if m.role not in ("user", "assistant"):
            continue
        content = m.content.strip()
        # Trim long assistant answers / big code blocks; keep it interpretive, not factual.
        if len(content) > 400:
            content = content[:400].rsplit("\n", 1)[0] + " …"
        who = "User" if m.role == "user" else "Assistant"
        lines.append(f"{who}: {content}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[-max_chars:]                    # keep the most recent
        text = text[text.find("\n") + 1:]            # drop a partial first line
    return ("Previous conversation:\n" + text) if text else ""


def last_user_question(messages: list[Message]) -> str | None:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return None


def rewrite_followup_question(question: str, recent_messages: list[Message],
                              detected_libraries: list[str] | None = None) -> dict:
    """Rewrite a context-dependent follow-up for retrieval without using an LLM."""
    original = question.strip()
    topic = last_user_question(recent_messages)

    if topic is None or not is_followup_question(original):
        return {"was_rewritten": False, "original_question": original,
                "rewritten_question": original, "reason": "standalone"}

    topic_short = topic.strip().rstrip("?")[:140]
    lib_hint = ""
    if detected_libraries:
        lib_hint = f" (libraries: {', '.join(detected_libraries)})"
    rewritten = f"In the context of: {topic_short}{lib_hint}, {original}"
    return {"was_rewritten": True, "original_question": original,
            "rewritten_question": rewritten, "reason": "followup"}
