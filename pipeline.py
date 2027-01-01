"""Single entry point shared by scripts.ask and app.api.

Routes metadata/version questions to a deterministic lookup; everything else goes
through normal RAG (retrieve -> grounded generation). Both a blocking (`answer_question`)
and a streaming (`answer_question_stream`) variant share the same routing.

Conversation memory is optional and layered on top:
- `retrieval_question` (the rewritten follow-up) drives routing/retrieval/rerank;
- `conversation_context` is injected into the final prompt for pronoun/ellipsis
  resolution only — documentation excerpts remain the factual grounding.
Defaults reproduce the pre-memory behavior exactly.
"""
import time

from rag.store import Store
from rag.routing import (is_metadata_question, is_freshness_question,
                         is_version_lookup_question, extract_symbol,
                         is_dependency_question, parse_dependency_query,
                         is_environment_check, is_compat_question,
                         parse_compat_query, is_missing_module_question,
                         parse_missing_module, library_for_question)
from rag import version_archaeology, dependency_info
from configs import registry
from rag.retrieval import (retrieve, detect_libraries, candidate_pool, _DOTTED)
from rag.ranking import rerank
from rag.metadata_answers import answer_metadata, answer_freshness
from rag.generation import answer as rag_answer, stream_answer
from rag import traces, agent
from rag.modes import decide_mode
from configs.settings import TOP_K, RERANK_MIN_SCORE, MAX_DISTANCE


def _deterministic(question: str, libraries: list[str] | None):
    """Return (library, result_dict) for metadata/freshness/version questions.

    result_dict carries a "mode" so callers don't re-derive the route. Version
    lookup is checked first (it requires a concrete symbol, so it won't shadow a
    plain "which version am I using").
    """
    lib = libraries[0] if libraries else library_for_question(question)
    if is_compat_question(question):
        cq = parse_compat_query(question)
        res = dependency_info.answer_compatible(cq["subject"], cq["dependency"],
                                                cq["dep_version"])
        res["mode"] = "compat"
        return res.get("library") or cq["subject"], res
    if is_missing_module_question(question):
        res = dependency_info.answer_missing_module(parse_missing_module(question))
        res["mode"] = "missing_module"
        return res.get("library") or lib, res
    if is_version_lookup_question(question, lib):
        sym = extract_symbol(question, lib)
        # Named library wins; otherwise search every configured library so an
        # unqualified symbol (e.g. "scaled_dot_product_attention") still resolves.
        cands = libraries or detect_libraries(question) or registry.libraries()
        res = version_archaeology.answer_question(question, cands, sym)
        res["mode"] = "version"
        return res.get("library") or lib, res
    if is_environment_check(question):
        dq = parse_dependency_query(question)
        res = dependency_info.answer_environment(dq["subject"], dq["version"])
        res["mode"] = "environment"
        return res.get("library") or dq["subject"], res
    if is_dependency_question(question):
        dq = parse_dependency_query(question)
        res = dependency_info.answer_question(dq["subject"], dq["dependency"],
                                              dq["version"])
        res["mode"] = "dependency"
        return res.get("library") or dq["subject"], res
    if is_freshness_question(question):
        res = answer_freshness(question, lib); res["mode"] = "metadata"
        return lib, res
    if is_metadata_question(question):
        res = answer_metadata(question, lib); res["mode"] = "metadata"
        return lib, res
    return None, None


def answer_question(question: str, store: Store, libraries: list[str] | None = None,
                    retrieval_question: str | None = None,
                    conversation_context: str = "") -> dict:
    rq = retrieval_question or question
    lib, res = _deterministic(rq, libraries)
    if res is not None:
        res["detected_libraries"] = [lib]
        return res

    hits = retrieve(rq, store, libraries=libraries)
    res = rag_answer(question, hits, context=conversation_context)
    res["mode"] = "rag"
    res["detected_libraries"] = libraries or detect_libraries(rq)
    return res


def answer_question_stream(question: str, store: Store,
                           libraries: list[str] | None = None,
                           retrieval_question: str | None = None,
                           conversation_context: str = ""):
    """Yield events: a leading {"type":"meta",..}, then token/sources events."""
    rq = retrieval_question or question
    lib, res = _deterministic(rq, libraries)
    if res is not None:
        yield {"type": "meta", "mode": res["mode"], "detected_libraries": [lib]}
        yield {"type": "token", "text": res["answer"]}
        yield {"type": "sources", "sources": res["sources"]}
        return

    yield {"type": "meta", "mode": "rag",
           "detected_libraries": libraries or detect_libraries(rq)}
    hits = retrieve(rq, store, libraries=libraries)
    yield from stream_answer(question, hits, context=conversation_context)


# --------------------------------------------------------------------------- #
# Answer modes: simple (fast, default) / thinking (deep) / auto (router)
# --------------------------------------------------------------------------- #
def _rank_pool(rq, pool, keep_ids):
    try:
        return rerank(rq, pool, TOP_K, RERANK_MIN_SCORE, keep_ids=keep_ids)
    except Exception:
        return [h for h in pool if h["id"] in keep_ids
                or (h.get("distance") is not None and h["distance"] <= MAX_DISTANCE)][:TOP_K]


def simple_answer(question, store, libraries=None, retrieval_question=None,
                  conversation_context="") -> dict:
    """The fast normal RAG path (identical behavior) + a lightweight trace."""
    rq = retrieval_question or question
    lib, det = _deterministic(rq, libraries)
    if det is not None:
        det.update({"detected_libraries": [lib],
                    "task_type": det["mode"], "trace_id": None,
                    "trace_summary": None})
        return det

    t0 = time.perf_counter()
    pool, keep_ids, libs = candidate_pool(rq, store, libraries)
    ranked = _rank_pool(rq, pool, keep_ids)
    gen = rag_answer(question, ranked, context=conversation_context)
    trace = traces.simple_trace(question, libs, _DOTTED.findall(rq), pool, ranked,
                                (time.perf_counter() - t0) * 1000)
    traces.write_trace(trace)
    return {"answer": gen["answer"], "sources": gen["sources"], "mode": "rag",
            "detected_libraries": libs, "task_type": "simple",
            "trace_id": trace["trace_id"], "trace_summary": traces.summary(trace)}


def answer(question, store, *, mode="auto", libraries=None, retrieval_question=None,
           conversation_context="") -> dict:
    """Mode-aware blocking answer. Adds mode_requested/mode_used/task_type."""
    d = decide_mode(retrieval_question or question, mode)
    if d["mode_used"] == "thinking":
        res = agent.thinking_answer(question, store, libraries, retrieval_question,
                                    conversation_context)
    else:
        res = simple_answer(question, store, libraries, retrieval_question,
                            conversation_context)
    res["mode_requested"] = d["mode_requested"]
    res["mode_used"] = d["mode_used"]
    res["task_type"] = d.get("task_type")
    return res


def answer_stream(question, store, *, mode="auto", libraries=None,
                  retrieval_question=None, conversation_context=""):
    """Mode-aware streaming answer. The leading meta event carries the mode fields."""
    d = decide_mode(retrieval_question or question, mode)
    if d["mode_used"] == "thinking":
        inner = agent.thinking_answer_stream(question, store, libraries,
                                             retrieval_question, conversation_context)
    else:
        inner = _simple_answer_stream(question, store, libraries, retrieval_question,
                                      conversation_context)
    for ev in inner:
        if ev["type"] == "meta":
            ev = {**ev, "mode_requested": d["mode_requested"],
                  "mode_used": d["mode_used"], "task_type": d.get("task_type")}
        yield ev


def _simple_answer_stream(question, store, libraries=None, retrieval_question=None,
                          conversation_context=""):
    rq = retrieval_question or question
    lib, det = _deterministic(rq, libraries)
    if det is not None:
        yield {"type": "meta", "mode": det["mode"], "detected_libraries": [lib],
               "task_type": det["mode"]}
        yield {"type": "token", "text": det["answer"]}
        yield {"type": "sources", "sources": det["sources"]}
        return

    t0 = time.perf_counter()
    pool, keep_ids, libs = candidate_pool(rq, store, libraries)
    ranked = _rank_pool(rq, pool, keep_ids)
    yield {"type": "meta", "mode": "rag", "detected_libraries": libs,
           "task_type": "simple"}
    yield from stream_answer(question, ranked, context=conversation_context)
    trace = traces.simple_trace(question, libs, _DOTTED.findall(rq), pool, ranked,
                                (time.perf_counter() - t0) * 1000)
    traces.write_trace(trace)
    yield {"type": "trace", "trace_summary": traces.summary(trace)}
