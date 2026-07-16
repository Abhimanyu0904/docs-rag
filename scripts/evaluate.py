"""Evaluate the RAG system against the golden set in tests/eval_questions.yaml.

    venv/bin/python -m scripts.evaluate              # fast: retrieval + gate + metadata
    venv/bin/python -m scripts.evaluate --answers     # also generate & grade RAG answers
    venv/bin/python -m scripts.evaluate --answers --judge      # + LLM faithfulness judge
    venv/bin/python -m scripts.evaluate --answers --baseline   # + bare-LLM comparison

Metrics:
  Retrieval Hit@k   doc questions: an expected file is in the top-k sources
  Symbol@1          api questions: the #1 source is the expected API symbol
  Gate accuracy     off-topic questions correctly refused (0 hits / "not found")
  Mode accuracy     metadata vs rag routed correctly
  Answer-contains   (--answers) generated answer contains the expected substrings
  Faithfulness      (--judge) LLM judges the answer fully supported by the excerpts
  Freshness         indexed commit == current repo HEAD
  Latency           retrieval and end-to-end timing
"""
import sys
import json
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import ROOT, TOP_K, LLM_MODEL
from rag.store import Store
from rag.retrieval import retrieve
from pipeline import answer_question
from rag.generation import NOT_FOUND
from indexer.update_status import load_repos, repo_status

EVAL_FILE = ROOT / "tests" / "eval_questions.yaml"
RESULTS_FILE = ROOT / "tests" / "eval_results.json"


def _contains_all(text: str, subs: list[str]) -> bool:
    t = text.lower()
    return all(s.lower() in t for s in subs)


def _is_not_found(answer: str) -> bool:
    return answer.strip().lower().startswith("i couldn't find")


def judge_faithfulness(question: str, answer: str, hits: list[dict]) -> bool | None:
    """LLM-as-judge: is the answer fully supported by the retrieved excerpts?"""
    import ollama
    excerpts = "\n\n".join(h["text"] for h in hits)
    prompt = (f"QUESTION: {question}\n\nEXCERPTS:\n{excerpts}\n\nANSWER:\n{answer}\n\n"
              "Is every factual claim in ANSWER supported by EXCERPTS? "
              "Reply with exactly one word: YES or NO.")
    try:
        r = ollama.chat(model=LLM_MODEL, options={"temperature": 0},
                        messages=[{"role": "user", "content": prompt}])
        return r["message"]["content"].strip().upper().startswith("YES")
    except Exception:
        return None


def bare_answer(question: str) -> str:
    import ollama
    try:
        r = ollama.chat(model=LLM_MODEL, options={"temperature": 0.1},
                        messages=[{"role": "user", "content": question}])
        return r["message"]["content"].strip()
    except Exception as e:
        return f"(baseline error: {e})"


def evaluate(do_answers=False, do_judge=False, do_baseline=False) -> dict:
    spec = yaml.safe_load(EVAL_FILE.read_text())
    store = Store()
    rows = []

    # Warm up the embedder + reranker so timings reflect steady state, not the
    # one-time model load (~30-40s cold).
    retrieve("warmup", store)

    for q in spec["questions"]:
        question, qtype = q["question"], q["type"]
        checks: dict[str, bool] = {}

        # --- retrieval (skip for metadata: it's answered deterministically) ---
        retr_ms, files, top_symbol = None, [], None
        if qtype != "metadata":
            t0 = time.perf_counter()
            hits = retrieve(question, store)
            retr_ms = (time.perf_counter() - t0) * 1000
            files = [h["meta"].get("file_path", "") for h in hits]
            top_symbol = hits[0]["meta"].get("symbol") if hits else None
        else:
            hits = []

        if qtype == "doc" and q.get("expect_files"):
            checks["hit@k"] = any(any(e in f for f in files)
                                  for e in q["expect_files"])
        if qtype == "api" and q.get("expect_symbol"):
            checks["symbol@1"] = (top_symbol == q["expect_symbol"])
        if qtype == "offtopic":
            checks["gate"] = (len(hits) == 0)
        if q.get("expect_library"):  # routing isolation: all hits from one library
            libs_hit = {h["meta"].get("library") for h in hits}
            checks["routing"] = bool(hits) and libs_hit == {q["expect_library"]}

        # --- answer (always for metadata; rag/offtopic only with --answers) ---
        # Off-topic is graded at the retrieval gate by default (fast, no LLM);
        # the "not found" wording is only checked when answers are generated.
        answer, mode, e2e_ms, faithful = None, None, None, None
        run_answer = do_answers or qtype == "metadata"
        if run_answer:
            t0 = time.perf_counter()
            res = answer_question(question, store)
            e2e_ms = (time.perf_counter() - t0) * 1000
            answer, mode = res["answer"], res.get("mode")
            if q.get("expect_mode"):
                checks["mode"] = (mode == q["expect_mode"])
            if q.get("expect_not_found"):
                checks["not_found"] = _is_not_found(answer)
            if q.get("answer_contains"):
                checks["answer_contains"] = _contains_all(answer, q["answer_contains"])
            if do_judge and qtype in ("doc", "api") and not _is_not_found(answer):
                faithful = judge_faithfulness(question, answer, hits)
                if faithful is not None:
                    checks["faithful"] = faithful

        base = bare_answer(question) if (do_baseline and qtype in ("doc", "api")) else None

        rows.append({
            "question": question, "type": qtype,
            "checks": checks, "passed": all(checks.values()) if checks else None,
            "retrieved_files": files, "top_symbol": top_symbol,
            "mode": mode, "answer": answer, "baseline_answer": base,
            "retrieval_ms": round(retr_ms, 1) if retr_ms else None,
            "e2e_ms": round(e2e_ms, 1) if e2e_ms else None,
        })

    return _summarize(rows)


def _rate(rows, qtype, check):
    vals = [r["checks"][check] for r in rows
            if r["type"] == qtype and check in r["checks"]]
    return (sum(vals), len(vals))


def _summarize(rows: list[dict]) -> dict:
    repos, _ = load_repos()
    s = repo_status(repos[0], do_fetch=False)
    fresh = bool(s.get("index_matches_local"))

    retr = [r["retrieval_ms"] for r in rows if r["retrieval_ms"]]
    e2e = [r["e2e_ms"] for r in rows if r["e2e_ms"]]

    summary = {
        "hit@k": _rate(rows, "doc", "hit@k"),
        "symbol@1": _rate(rows, "api", "symbol@1"),
        "gate": _rate(rows, "offtopic", "gate"),
        "routing": (sum(r["checks"].get("routing", False) for r in rows),
                    sum("routing" in r["checks"] for r in rows)),
        "mode": (sum(r["checks"].get("mode", False) for r in rows),
                 sum("mode" in r["checks"] for r in rows)),
        "answer_contains": (sum(r["checks"].get("answer_contains", False) for r in rows),
                            sum("answer_contains" in r["checks"] for r in rows)),
        "faithful": (sum(r["checks"].get("faithful", False) for r in rows),
                     sum("faithful" in r["checks"] for r in rows)),
        "freshness_index_matches_local": fresh,
        "retrieval_ms_avg": round(sum(retr) / len(retr), 1) if retr else None,
        "e2e_ms_avg": round(sum(e2e) / len(e2e), 1) if e2e else None,
    }
    return {"rows": rows, "summary": summary, "top_k": TOP_K}


def _fmt(pair) -> str:
    n, d = pair
    return f"{n}/{d} ({100*n/d:.0f}%)" if d else "n/a"


def main():
    args = set(sys.argv[1:])
    out = evaluate(do_answers="--answers" in args,
                   do_judge="--judge" in args,
                   do_baseline="--baseline" in args)

    print("\nPer-question:")
    for r in out["rows"]:
        flag = {True: "PASS", False: "FAIL", None: "—  "}[r["passed"]]
        detail = " ".join(f"{k}={'Y' if v else 'N'}" for k, v in r["checks"].items())
        print(f"  [{flag}] ({r['type']:8}) {r['question'][:52]:54} {detail}")

    s = out["summary"]
    print("\nSummary")
    print(f"  Retrieval Hit@k (doc)   : {_fmt(s['hit@k'])}")
    print(f"  Symbol@1 (api)          : {_fmt(s['symbol@1'])}")
    print(f"  Gate accuracy (offtopic): {_fmt(s['gate'])}")
    print(f"  Library routing (isol.) : {_fmt(s['routing'])}")
    print(f"  Mode routing            : {_fmt(s['mode'])}")
    print(f"  Answer-contains         : {_fmt(s['answer_contains'])}")
    print(f"  Faithfulness (judge)    : {_fmt(s['faithful'])}")
    print(f"  Freshness (idx==local)  : {s['freshness_index_matches_local']}")
    print(f"  Retrieval latency avg   : {s['retrieval_ms_avg']} ms")
    print(f"  End-to-end latency avg  : {s['e2e_ms_avg']} ms")

    RESULTS_FILE.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {RESULTS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
