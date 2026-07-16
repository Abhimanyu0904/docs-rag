"""Thinking mode: deterministic, bounded, multi-aspect retrieval — ONE generation call.

Pipeline: classify -> plan -> retrieve per aspect (existing primitives) -> merge/dedupe
-> rerank -> heuristic coverage check -> at most one targeted fill pass -> generate.
No LLM judge, no verification calls, no unbounded loops. Metadata/freshness questions
short-circuit to the deterministic answer (fast).
"""
import time

from rag.store import Store
from rag.retrieval import detect_libraries
from rag.ranking import rerank
from rag.routing import is_freshness_question, library_for_question
from rag.metadata_answers import answer_metadata, answer_freshness
from rag.modes import classify_task_type
from rag.planner import make_plan
from rag.bm25 import tokenize
from rag import tools, traces
from configs.settings import (THINKING_TOP_K, RERANK_MIN_SCORE,
                              MAX_RETRIEVAL_ROUNDS, MAX_TOTAL_TOOL_CALLS)


def check_coverage(aspects: list[dict], sources: list[dict]) -> dict:
    """Heuristic: does each aspect have at least one supporting source?"""
    labels = [a["label"] for a in aspects]
    evidence = {lbl: [] for lbl in labels}
    for a in aspects:
        lbl = a["label"]
        terms = [t for t in tokenize(a["label"]) if len(t) >= 3]
        sym = (a.get("symbol") or "").lower()
        for s in sources:
            meta = s.get("meta", {})
            hay = " ".join([meta.get("symbol", "") or "", meta.get("heading_path", "") or "",
                            meta.get("file_path", "") or "", s.get("text", "")[:400]]).lower()
            hit = (sym and sym in hay) or (terms and all(t in hay for t in terms))
            if hit:
                evidence[lbl].append(s["id"])
    covered = [l for l in labels if evidence[l]]
    missing = [l for l in labels if not evidence[l]]
    return {"required_aspects": labels, "covered": covered, "missing": missing,
            "evidence_by_aspect": evidence}


def _retrieve_thinking(question: str, store: Store, rq: str, libs: list[str]):
    """Plan + per-aspect retrieval + rerank + coverage (+ one fill pass). Pure retrieval."""
    task_type = classify_task_type(rq)
    plan = make_plan(rq, task_type, libs)
    merged: dict[str, dict] = {}
    keep_ids: set = set()
    tool_calls: list[dict] = []

    def _ingest(hits, keep=None):
        if keep:
            keep_ids.update(keep)
        for h in hits:
            merged.setdefault(h["id"], h)

    for a in plan["aspects"]:
        if len(tool_calls) >= MAX_TOTAL_TOOL_CALLS:
            break
        if a.get("symbol"):
            hits = tools.get_symbol_docs(a["symbol"], store,
                                         libs[0] if len(libs) == 1 else None)
            _ingest(hits, keep={h["id"] for h in hits})
            tool_calls.append({"tool": "get_symbol_docs", "symbol": a["symbol"],
                               "n": len(hits)})
        else:
            r = tools.search_docs(a["query"], store, libs or None)
            _ingest(r["pool"], keep=r["keep_ids"])
            tool_calls.append({"tool": "search_docs", "query": a["query"],
                               "n": len(r["pool"])})

    ranked = _rank(rq, merged, keep_ids)
    coverage = check_coverage(plan["aspects"], ranked)

    # One targeted fill pass for missing aspects (bounded).
    rounds = 1
    if coverage["missing"] and rounds < MAX_RETRIEVAL_ROUNDS \
            and len(tool_calls) < MAX_TOTAL_TOOL_CALLS:
        for lbl in coverage["missing"]:
            if len(tool_calls) >= MAX_TOTAL_TOOL_CALLS:
                break
            r = tools.search_docs(lbl, store, libs or None)
            _ingest(r["pool"], keep=r["keep_ids"])
            tool_calls.append({"tool": "search_docs", "query": lbl, "n": len(r["pool"]),
                               "round": 2})
        ranked = _rank(rq, merged, keep_ids)
        coverage = check_coverage(plan["aspects"], ranked)
        rounds = 2

    return {"task_type": task_type, "plan": plan, "ranked": ranked,
            "coverage": coverage, "tool_calls": tool_calls}


def _rank(rq, merged, keep_ids):
    pool = list(merged.values())
    try:
        return rerank(rq, pool, THINKING_TOP_K, RERANK_MIN_SCORE, keep_ids=keep_ids)
    except Exception:
        return pool[:THINKING_TOP_K]


def _metadata_shortcut(rq, libs):
    """Deterministic metadata/freshness answer (thinking stays fast for these)."""
    lib = libs[0] if libs else library_for_question(rq)
    res = answer_freshness(rq, lib) if is_freshness_question(rq) else answer_metadata(rq, lib)
    return res, lib


def thinking_answer(question: str, store: Store, libraries=None,
                    retrieval_question=None, conversation_context="") -> dict:
    t0 = time.perf_counter()
    rq = retrieval_question or question
    libs = libraries or detect_libraries(rq)

    if classify_task_type(rq) == "freshness_or_metadata":
        res, lib = _metadata_shortcut(rq, libs)
        res.update({"mode": "metadata", "detected_libraries": [lib],
                    "task_type": "freshness_or_metadata", "trace_id": None,
                    "trace_summary": None})
        return res

    r = _retrieve_thinking(question, store, rq, libs)
    gen = tools.generate_answer(question, r["ranked"], conversation_context)
    trace = traces.thinking_trace(question, r["task_type"], r["plan"], r["tool_calls"],
                                  r["coverage"], r["ranked"],
                                  (time.perf_counter() - t0) * 1000)
    traces.write_trace(trace)
    return {"answer": gen["answer"], "sources": gen["sources"], "mode": "rag",
            "detected_libraries": libs, "task_type": r["task_type"],
            "trace_id": trace["trace_id"], "trace_summary": traces.summary(trace),
            "coverage": r["coverage"]}


def thinking_answer_stream(question: str, store: Store, libraries=None,
                           retrieval_question=None, conversation_context=""):
    """Yield meta -> token… -> sources -> trace. Retrieval is done up front; only the
    single generation streams."""
    from rag.generation import stream_answer
    t0 = time.perf_counter()
    rq = retrieval_question or question
    libs = libraries or detect_libraries(rq)

    if classify_task_type(rq) == "freshness_or_metadata":
        res, lib = _metadata_shortcut(rq, libs)
        yield {"type": "meta", "mode": "metadata", "detected_libraries": [lib],
               "task_type": "freshness_or_metadata"}
        yield {"type": "token", "text": res["answer"]}
        yield {"type": "sources", "sources": res["sources"]}
        return

    r = _retrieve_thinking(question, store, rq, libs)
    yield {"type": "meta", "mode": "rag", "detected_libraries": libs,
           "task_type": r["task_type"]}
    yield from stream_answer(question, r["ranked"], context=conversation_context)
    trace = traces.thinking_trace(question, r["task_type"], r["plan"], r["tool_calls"],
                                  r["coverage"], r["ranked"],
                                  (time.perf_counter() - t0) * 1000)
    traces.write_trace(trace)
    yield {"type": "trace", "trace_summary": traces.summary(trace)}
