"""Deterministic task planner for thinking mode.

Produces a STRUCTURED plan (task_type + aspects + steps), never hidden reasoning.
Each aspect carries a retrieval `query` (and optional `symbol`/`library`) so thinking
mode can gather evidence per aspect, then merge.
"""
import re

from rag.retrieval import _DOTTED, detect_libraries
from configs.settings import MAX_PLANNING_STEPS

_ACTION_VERBS = ["install", "configure", "train", "fine-tune", "finetune", "save",
                 "load", "reload", "serve", "deploy", "export", "integrate", "run"]


def _symbols(question: str) -> list[str]:
    seen, out = set(), []
    for tok in _DOTTED.findall(question):
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _aspect(label, query, symbol=None, library=None):
    return {"label": label, "query": query, "symbol": symbol, "library": library}


def make_plan(question: str, task_type: str,
              libraries: list[str] | None = None) -> dict:
    libs = libraries if libraries is not None else detect_libraries(question)
    lib_hint = " ".join(libs)
    syms = _symbols(question)
    aspects: list[dict] = []

    if task_type == "comparison":
        if len(syms) >= 2:
            aspects.append(_aspect(syms[0], syms[0], symbol=syms[0]))
            aspects.append(_aspect(syms[1], syms[1], symbol=syms[1]))
        else:
            # "compare X and Y" without dotted symbols
            m = re.search(r"compare\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)[\.\?]?$",
                          question, re.IGNORECASE)
            if m:
                aspects.append(_aspect(m.group(1).strip(), f"{lib_hint} {m.group(1)}".strip()))
                aspects.append(_aspect(m.group(2).strip(), f"{lib_hint} {m.group(2)}".strip()))
            else:
                aspects.append(_aspect(question, question))
        aspects.append(_aspect("differences / when to use each",
                               f"{lib_hint} {question}".strip()))

    elif task_type == "multi_step_how_to":
        q = question.lower()
        verbs = [v for v in _ACTION_VERBS if re.search(rf"\b{re.escape(v)}\b", q)]
        core = re.sub(r"\bhow (do|can) i\b", "", q).strip(" ?.")
        for v in verbs[:MAX_PLANNING_STEPS - 1]:
            aspects.append(_aspect(f"{v} step", f"{lib_hint} {v} {core}".strip()))
        if not aspects:
            aspects.append(_aspect(question, f"{lib_hint} {question}".strip()))

    elif task_type == "multi_library_question":
        for L in libs:
            aspects.append(_aspect(L, question, library=L))

    elif task_type == "debug_retrieval":
        aspects.append(_aspect("retrieval inspection", question))

    else:  # complex_general_doc_question / fallback
        aspects.append(_aspect(question, f"{lib_hint} {question}".strip()))

    aspects = aspects[:MAX_PLANNING_STEPS]
    steps = []
    for a in aspects:
        if a["symbol"]:
            steps.append({"tool": "get_symbol_docs", "symbol": a["symbol"]})
        else:
            steps.append({"tool": "search_docs", "query": a["query"]})
    steps.append({"tool": "check_coverage"})
    steps.append({"tool": "generate_answer"})
    return {"task_type": task_type, "aspects": aspects, "steps": steps}
