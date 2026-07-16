"""Tests for report generation + regression comparison (no Ollama)."""
from evals.schema import EvalRunResult, CaseResult
from evals.report import to_markdown
from evals.compare import compare


def _run(pass_rate, hit, cit, cases):
    r = EvalRunResult(
        timestamp="2026-06-21T00:00:00", git_commit="abc123", model="qwen2.5:14b",
        generate=False, quick=False, libraries=["pytorch"], dataset="evals/golden.jsonl",
        cases=cases,
        aggregate={"n_cases": len(cases), "pass_rate": pass_rate,
                   "router_intent_acc": 1.0, "library_detection_acc": 1.0,
                   "library_isolation_acc": 1.0, "hit@k_rate": hit, "symbol@1_rate": 1.0,
                   "gate_acc": 1.0, "mrr": 0.9, "mrr_pre_rerank": 0.8, "recall": 1.0,
                   "citation_validity": cit, "required_terms_rate": 1.0,
                   "forbidden_clean_rate": 1.0, "code_rate": 1.0, "grounding_rate": 1.0,
                   "retrieval_ms_avg": 100.0, "rerank_ms_avg": 50.0,
                   "ttft_ms_avg": None, "total_ms_avg": 200.0},
        thresholds={"hit@k_rate": {"value": hit, "threshold": 0.8,
                                   "status": "pass" if hit >= 0.8 else "fail"}},
        threshold_pass=hit >= 0.8)
    return r.to_dict()


def test_markdown_has_expected_sections():
    cr = CaseResult(id="c1", question="Q?", predicted_mode="rag", passed=True)
    md = to_markdown(_run(1.0, 1.0, 1.0, [cr]))
    for section in ["# Eval Report", "## Summary metrics", "## Latency",
                    "## Thresholds", "## Failed cases", "## Per-case",
                    "## Recommendations"]:
        assert section in md
    assert "qwen2.5:14b" in md


def test_compare_flags_regression():
    good = CaseResult(id="c1", question="Q?", passed=True)
    bad = CaseResult(id="c1", question="Q?", passed=False)
    baseline = _run(1.0, 1.0, 1.0, [good])
    current = _run(0.5, 0.6, 0.9, [bad])
    cmp = compare(current, baseline)
    assert cmp["has_regression"]
    metrics_flagged = {r.get("metric") for r in cmp["regressions"]}
    assert "hit@k_rate" in metrics_flagged
    assert "citation_validity" in metrics_flagged
    # newly failing case detected
    nf = [r for r in cmp["regressions"] if "newly_failing" in r]
    assert nf and nf[0]["newly_failing"] == ["c1"]


def test_compare_no_regression_when_equal():
    cr = CaseResult(id="c1", question="Q?", passed=True)
    run = _run(1.0, 1.0, 1.0, [cr])
    assert not compare(run, run)["has_regression"]
