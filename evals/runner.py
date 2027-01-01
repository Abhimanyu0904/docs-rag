"""Run the golden dataset through the full pipeline and score each case.

Imports internal modules directly — no running server required. Retrieval is split
into the pre-rerank candidate pool and the post-rerank result so reranker lift can be
measured. Generation is optional (skipped for --quick / --no-generate).
"""
import time
import subprocess
from datetime import datetime, timezone

from configs.settings import TOP_K, RERANK_MIN_SCORE, LLM_MODEL
from configs import registry
from rag.store import Store
from rag.retrieval import candidate_pool, detect_libraries
from rag.ranking import rerank
from rag.routing import predicted_mode
from pipeline import answer_question
from rag.generation import stream_answer
from evals import metrics
from evals.schema import CaseResult, EvalRunResult, EvalCase


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _paths(hits):
    return [h["meta"].get("file_path", "") for h in hits]


def _symbols(hits):
    return [h["meta"].get("symbol") for h in hits if h["meta"].get("symbol")]


def _libs(hits):
    return sorted({h["meta"].get("library") for h in hits if h["meta"].get("library")})


def _generate_rag(question: str, hits: list[dict]):
    acc, ttft, sources = "", None, []
    t0 = time.perf_counter()
    for ev in stream_answer(question, hits):
        if ev["type"] == "token":
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            acc += ev["text"]
        elif ev["type"] == "sources":
            sources = ev["sources"]
    total = (time.perf_counter() - t0) * 1000
    return acc, sources, ttft, total


def run_case(case: EvalCase, store: Store, generate_rag: bool,
             generate_metadata: bool, k: int = TOP_K) -> CaseResult:
    r = CaseResult(id=case.id, question=case.question)
    r.predicted_mode = predicted_mode(
        case.question, case.libraries[0] if case.libraries else None)
    r.detected_libraries = detect_libraries(case.question)

    # --- routing checks ---
    if case.expected_intent:
        r.add("intent", r.predicted_mode == case.expected_intent,
              f"got {r.predicted_mode}, want {case.expected_intent}")
    if case.expected_libraries:
        score = metrics.library_detection_score(case.expected_libraries,
                                                r.detected_libraries)
        r.metrics["library_detection_score"] = score
        r.add("library_detection", score == 1.0,
              f"got {r.detected_libraries}, want {case.expected_libraries}")

    needs_retrieval = (r.predicted_mode == "rag" or case.expect_refusal
                       or case.expected_paths_any or case.expected_paths_all
                       or case.expected_symbols_any or case.expected_symbols_all)

    post = []
    if needs_retrieval:
        t0 = time.perf_counter()
        pool, keep_ids, _ = candidate_pool(case.question, store, case.libraries)
        r.latency_ms["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        t1 = time.perf_counter()
        try:
            post = rerank(case.question, pool, k, RERANK_MIN_SCORE, keep_ids=keep_ids)
        except Exception:
            post = pool[:k]
        r.latency_ms["rerank_ms"] = round((time.perf_counter() - t1) * 1000, 1)

        r.retrieved_paths = _paths(post)
        r.retrieved_symbols = _symbols(post)
        r.retrieved_libraries = _libs(post)
        r.retrieved_pre_paths = _paths(pool)[:k]
        r.retrieved_pre_symbols = _symbols(pool)[:k]

        # --- hybrid diagnostics ---
        from collections import Counter
        r.pool_size = len(pool)
        r.source_counts = dict(Counter(h.get("source", "dense") for h in pool))
        r.pre_pool = [{"path": h["meta"].get("file_path", ""),
                       "source": h.get("source"),
                       "dense": (round(h["dense_score"], 3)
                                 if h.get("dense_score") is not None else None),
                       "bm25": h.get("bm25_score")} for h in pool[:k]]
        if case.expected_paths_any:
            def _by(srcs):
                return any(any(e in h["meta"].get("file_path", "")
                               for e in case.expected_paths_any)
                           for h in pool if h.get("source") in srcs)
            in_dense = _by({"dense", "both", "symbol"})
            in_bm25 = _by({"bm25", "both"})
            r.expected_found_by = ("both" if in_dense and in_bm25
                                   else "dense" if in_dense
                                   else "bm25" if in_bm25 else "none")

        if case.expect_refusal:
            r.add("gate", len(post) == 0, f"{len(post)} hits (expected 0)")
        if case.expected_paths_any:
            r.hit_at_k = metrics.hit_at_k(r.retrieved_paths, case.expected_paths_any, k)
            r.mrr = metrics.mrr(r.retrieved_paths, case.expected_paths_any)
            r.mrr_pre_rerank = metrics.mrr(_paths(pool), case.expected_paths_any)
            if r.mrr is not None and r.mrr_pre_rerank is not None:
                r.rerank_effect = ("helped" if r.mrr > r.mrr_pre_rerank
                                   else "hurt" if r.mrr < r.mrr_pre_rerank else "same")
            r.add("hit@k", r.hit_at_k,
                  f"paths={r.retrieved_paths[:3]} want~{case.expected_paths_any}")
        if case.expected_paths_all:
            r.recall_at_k = metrics.recall_at_k(r.retrieved_paths,
                                               case.expected_paths_all, k)
            r.add("recall@k", r.recall_at_k == 1.0, f"recall={r.recall_at_k:.2f}")
        if case.expected_symbols_any or case.expected_symbols_all:
            ok = metrics.symbols_present(r.retrieved_symbols,
                                        case.expected_symbols_any or None,
                                        case.expected_symbols_all or None)
            r.add("symbols_present", ok, f"got {r.retrieved_symbols[:3]}")
            top_sym = post[0]["meta"].get("symbol") if post else None
            want = set(case.expected_symbols_any) | set(case.expected_symbols_all)
            r.add("symbol@1", top_sym in want, f"top={top_sym}")
        if case.expected_libraries and not case.expect_refusal and post:
            ok = set(r.retrieved_libraries).issubset(set(case.expected_libraries))
            r.add("library_isolation", ok,
                  f"retrieved from {r.retrieved_libraries}, want⊆{case.expected_libraries}")

    # --- generation (optional) ---
    answer, sources, source_texts = None, [], []
    if r.predicted_mode in ("metadata", "version", "dependency", "environment",
                            "compat", "missing_module") and generate_metadata:
        t0 = time.perf_counter()
        res = answer_question(case.question, store, libraries=case.libraries)
        r.latency_ms["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        answer, sources = res["answer"], res.get("sources", [])
    elif r.predicted_mode == "rag" and generate_rag:
        answer, sources, ttft, total = _generate_rag(case.question, post)
        if ttft is not None:
            r.latency_ms["ttft_ms"] = round(ttft, 1)
        r.latency_ms["total_ms"] = round(total, 1)
        source_texts = [h["text"] for h in post]

    r.answer = answer
    r.n_sources = len(sources)

    # --- answer-dependent checks ---
    if answer is not None:
        cit = metrics.citation_validity(answer, r.n_sources)
        r.add("citation_valid", cit["valid"], f"invalid={cit['invalid']}")
        if case.requires_citation:
            r.add("has_citation", cit["has_citation"], "no [n] marker")
        if case.required_answer_terms:
            miss = metrics.missing_terms(answer, case.required_answer_terms)
            r.add("required_terms", not miss, f"missing={miss}")
        if case.forbidden_answer_terms:
            found = metrics.found_forbidden_terms(answer, case.forbidden_answer_terms)
            r.add("forbidden_terms", not found, f"found={found}")
        if case.requires_code:
            r.add("requires_code", metrics.has_code_block(answer), "no code block")
        if case.expect_refusal:
            r.add("refusal", answer.strip().lower().startswith("i couldn't find"),
                  "did not refuse")
        if source_texts and case.required_answer_terms:
            r.add("grounding", metrics.keyword_grounding(answer, source_texts,
                                                        case.required_answer_terms),
                  "no required term found in cited sources")
        total_ms = r.latency_ms.get("total_ms")
        if case.max_total_ms and total_ms is not None:
            r.add("latency", total_ms <= case.max_total_ms,
                  f"{total_ms}ms > {case.max_total_ms}ms")
    else:
        for nm in ("citation_valid", "answer_terms"):
            r.skip(nm, "generation disabled")

    return r


def _rate(results, check_name):
    # Only pass/fail count toward a rate; skipped checks (e.g. citation checks under
    # --no-generate) are excluded so the metric reads "n/a" instead of a false 0%.
    statuses = [ck.status for c in results for ck in c.checks
                if ck.name == check_name and ck.status in ("pass", "fail")]
    if not statuses:
        return None
    return statuses.count("pass") / len(statuses)


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def aggregate(results: list[CaseResult]) -> dict:
    lat = lambda key: _avg([c.latency_ms.get(key) for c in results])
    return {
        "n_cases": len(results),
        "pass_rate": _avg([1.0 if c.passed else 0.0 for c in results]),
        "router_intent_acc": _rate(results, "intent"),
        "library_detection_acc": _rate(results, "library_detection"),
        "library_isolation_acc": _rate(results, "library_isolation"),
        "hit@k_rate": _rate(results, "hit@k"),
        "symbol@1_rate": _rate(results, "symbol@1"),
        "gate_acc": _rate(results, "gate"),
        "mrr": _avg([c.mrr for c in results]),
        "mrr_pre_rerank": _avg([c.mrr_pre_rerank for c in results]),
        "rerank_helped": sum(1 for c in results if c.rerank_effect == "helped"),
        "rerank_hurt": sum(1 for c in results if c.rerank_effect == "hurt"),
        "rerank_same": sum(1 for c in results if c.rerank_effect == "same"),
        "pool_size_avg": _avg([c.pool_size for c in results if c.pool_size]),
        "expected_found_both": sum(1 for c in results if c.expected_found_by == "both"),
        "expected_found_dense_only": sum(1 for c in results
                                         if c.expected_found_by == "dense"),
        "expected_found_bm25_only": sum(1 for c in results
                                        if c.expected_found_by == "bm25"),
        "expected_found_none": sum(1 for c in results if c.expected_found_by == "none"),
        "recall": _avg([c.recall_at_k for c in results]),
        "citation_validity": _rate(results, "citation_valid"),
        "required_terms_rate": _rate(results, "required_terms"),
        "forbidden_clean_rate": _rate(results, "forbidden_terms"),
        "code_rate": _rate(results, "requires_code"),
        "grounding_rate": _rate(results, "grounding"),
        "retrieval_ms_avg": lat("retrieval_ms"),
        "rerank_ms_avg": lat("rerank_ms"),
        "ttft_ms_avg": lat("ttft_ms"),
        "total_ms_avg": lat("total_ms"),
    }


THRESHOLDS = {
    "router_intent_acc": 0.95,
    "citation_validity": 1.0,
    "hit@k_rate": 0.80,
    "forbidden_clean_rate": 1.0,
    "required_terms_rate": 0.80,
}


def check_thresholds(agg: dict) -> tuple[dict, bool]:
    out, ok = {}, True
    for key, thr in THRESHOLDS.items():
        val = agg.get(key)
        if val is None:
            out[key] = {"value": None, "threshold": thr, "status": "n/a"}
            continue
        passed = val >= thr
        out[key] = {"value": round(val, 4), "threshold": thr,
                    "status": "pass" if passed else "fail"}
        ok = ok and passed
    return out, ok


def run(cases: list[EvalCase], generate_rag: bool, generate_metadata: bool,
        dataset: str, quick: bool) -> EvalRunResult:
    store = Store()
    results = [run_case(c, store, generate_rag, generate_metadata) for c in cases]
    agg = aggregate(results)
    thr, thr_ok = check_thresholds(agg)
    return EvalRunResult(
        timestamp=datetime.now(timezone.utc).isoformat(),
        git_commit=_git_commit(),
        model=LLM_MODEL,
        generate=generate_rag,
        quick=quick,
        libraries=registry.libraries(),
        dataset=dataset,
        cases=results,
        aggregate=agg,
        thresholds=thr,
        threshold_pass=thr_ok,
    )
