"""Answer modes: validation + deterministic Auto routing + task classification.

  simple   = fast normal RAG (default path, no extra work)
  thinking = deeper multi-aspect retrieval for complex tasks (still one generation)
  auto     = pick simple or thinking from deterministic signals (no LLM classifier)

The normal path stays fast: only genuinely complex questions go to thinking.
"""
import re

from rag.routing import is_metadata_question, is_freshness_question
from rag.retrieval import detect_libraries, _symbol_candidates, _DOTTED

VALID_MODES = ("auto", "simple", "thinking")

# Deterministic signals (checked in order of specificity).
_COMPARISON = [r"\bcompare\b", r"\bcomparison\b", r"\bdifference(s)?\b", r"\bvs\.?\b",
               r"\bversus\b", r"\bpros and cons\b", r"\bwhen to use (each|which)\b",
               r"\bbetter\b.*\b(or|than)\b"]
_DEBUG = [r"\bwhy did(n'?t)?\b", r"\bdebug\b", r"\bwrong source\b", r"\bbad answer\b",
          r"\bmiss(ed)? .*\bsource\b", r"\btrace\b", r"\bwhy .*\bretriev"]
_MULTISTEP = [r"\bstep by step\b", r"\bend[- ]to[- ]end\b", r"\bpipeline\b",
              r"\bsave and load\b", r"\bworkflow\b",
              # verb ... (and/then/,) ... verb  (e.g. "train, save, and reload")
              r"\b(train|save|load|reload|serve|deploy|integrate|fine[- ]?tune|export)\b"
              r"[\s\S]*\b(and|then|,)\b[\s\S]*"
              r"\b(save|load|reload|serve|deploy|integrate|run|use)\b"]
_INTEGRATE = [r"\bserve\b", r"\bintegrate\b", r"\bdeploy\b", r"\b\w+ with \w+\b"]


def validate_mode(mode: str | None) -> str:
    mode = (mode or "auto").lower()
    if mode not in VALID_MODES:
        raise ValueError(f"invalid mode '{mode}'; expected one of {VALID_MODES}")
    return mode


def _any(patterns, q):
    return any(re.search(p, q) for p in patterns)


def classify_task_type(question: str, libraries: list[str] | None = None) -> str:
    """One of: freshness_or_metadata, debug_retrieval, comparison, multi_library_question,
    multi_step_how_to, complex_general_doc_question, simple."""
    q = question.lower()
    if is_freshness_question(question) or is_metadata_question(question):
        return "freshness_or_metadata"
    if _any(_DEBUG, q):
        return "debug_retrieval"
    if _any(_COMPARISON, q):
        return "comparison"
    libs = libraries if libraries is not None else detect_libraries(question)
    if len(libs) >= 2:
        return "multi_library_question"
    if _any(_MULTISTEP, q) or _any(_INTEGRATE, q):
        return "multi_step_how_to"
    # Long, multi-clause general doc questions are "complex"; short ones are simple.
    if (q.count("?") > 1 or len(re.findall(r"\b(and|then|after that|also)\b", q)) >= 2) \
            and len(question.split()) > 18:
        return "complex_general_doc_question"
    return "simple"


def choose_mode(question: str, retrieval_preview: dict | None = None) -> dict:
    """Auto routing -> {mode_used, task_type, reason}. Deterministic."""
    task_type = classify_task_type(question)
    if task_type == "simple":
        # Optional low-confidence escalation from a cheap retrieval preview.
        if retrieval_preview and retrieval_preview.get("max_rerank_score") is not None \
                and retrieval_preview["max_rerank_score"] < 0.50 \
                and retrieval_preview.get("n_libraries", 1) >= 2:
            return {"mode_used": "thinking", "task_type": "multi_library_question",
                    "reason": "low_confidence_multi_library"}
        return {"mode_used": "simple", "task_type": "simple", "reason": "no_complex_signal"}
    return {"mode_used": "thinking", "task_type": task_type, "reason": task_type}


def decide_mode(question: str, requested: str,
                retrieval_preview: dict | None = None) -> dict:
    """Resolve the requested mode to an actual mode + task_type."""
    requested = validate_mode(requested)
    if requested == "auto":
        d = choose_mode(question, retrieval_preview)
        d["mode_requested"] = "auto"
        return d
    return {"mode_requested": requested, "mode_used": requested,
            "task_type": classify_task_type(question), "reason": "explicit"}
