"""Write JSON + Markdown eval reports."""
import json
from datetime import datetime, timezone
from pathlib import Path

from evals.schema import EvalRunResult


def _pct(x):
    return "—" if x is None else f"{x*100:.0f}%"


def _num(x):
    return "—" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def to_markdown(run: dict) -> str:
    agg = run["aggregate"]
    cases = run["cases"]
    n_pass = sum(1 for c in cases if c["passed"])
    lines = []
    L = lines.append

    L(f"# Eval Report — {run['timestamp']}")
    L("")
    L(f"- **Model:** {run['model']}")
    L(f"- **Git commit:** {run.get('git_commit') or 'n/a'}")
    L(f"- **Libraries:** {', '.join(run['libraries'])}")
    L(f"- **Dataset:** {run['dataset']}")
    L(f"- **Mode:** {'full' if run['generate'] else ('quick' if run['quick'] else 'no-generate')}")
    L(f"- **Result:** {n_pass}/{len(cases)} cases passed · "
      f"thresholds {'PASS' if run['threshold_pass'] else 'FAIL'}")
    L("")

    L("## Summary metrics")
    L("")
    L("| metric | value |")
    L("|---|---|")
    L(f"| Pass rate | {_pct(agg['pass_rate'])} |")
    L(f"| Router intent accuracy | {_pct(agg['router_intent_acc'])} |")
    L(f"| Library detection accuracy | {_pct(agg['library_detection_acc'])} |")
    L(f"| Library isolation | {_pct(agg['library_isolation_acc'])} |")
    L(f"| Retrieval Hit@k | {_pct(agg['hit@k_rate'])} |")
    L(f"| Symbol@1 | {_pct(agg['symbol@1_rate'])} |")
    L(f"| Gate accuracy (refusals) | {_pct(agg['gate_acc'])} |")
    L(f"| MRR (post-rerank) | {_num(agg['mrr'])} |")
    L(f"| MRR (pre-rerank) | {_num(agg['mrr_pre_rerank'])} |")
    L(f"| Recall@k | {_num(agg['recall'])} |")
    L(f"| Citation validity | {_pct(agg['citation_validity'])} |")
    L(f"| Required terms present | {_pct(agg['required_terms_rate'])} |")
    L(f"| Forbidden-term clean | {_pct(agg['forbidden_clean_rate'])} |")
    L(f"| Code-when-expected | {_pct(agg['code_rate'])} |")
    L(f"| Grounding (heuristic) | {_pct(agg['grounding_rate'])} |")
    L("")
    L("## Latency")
    L("")
    L("| stage | avg ms |")
    L("|---|---|")
    L(f"| retrieval | {_num(agg['retrieval_ms_avg'])} |")
    L(f"| rerank | {_num(agg['rerank_ms_avg'])} |")
    L(f"| time-to-first-token | {_num(agg['ttft_ms_avg'])} |")
    L(f"| total | {_num(agg['total_ms_avg'])} |")
    L("")

    L("## Thresholds")
    L("")
    L("| metric | value | threshold | status |")
    L("|---|---|---|---|")
    for k, t in run["thresholds"].items():
        L(f"| {k} | {_num(t['value'])} | {t['threshold']} | {t['status']} |")
    L("")

    failed = [c for c in cases if not c["passed"]]
    L(f"## Failed cases ({len(failed)})")
    L("")
    if not failed:
        L("_None._")
    for c in failed:
        reasons = [f"{ck['name']}: {ck['detail']}" for ck in c["checks"]
                   if ck["status"] == "fail"]
        L(f"- **{c['id']}** — {c['question']}")
        for rsn in reasons:
            L(f"    - ✗ {rsn}")
    L("")

    # Reranker impact — explain, don't just score.
    L("## Reranker impact")
    L("")
    L(f"- pre-rerank MRR: **{_num(agg.get('mrr_pre_rerank'))}** · "
      f"post-rerank MRR: **{_num(agg.get('mrr'))}**")
    L(f"- helped: {agg.get('rerank_helped', 0)} · "
      f"hurt: {agg.get('rerank_hurt', 0)} · same: {agg.get('rerank_same', 0)}")
    moved = [c for c in cases if c.get("rerank_effect") in ("helped", "hurt")]
    if moved:
        L("")
        L("| id | effect | top-3 pre-rerank | top-3 post-rerank |")
        L("|---|---|---|---|")
        for c in moved:
            pre = ", ".join(p.split("/")[-1] for p in c.get("retrieved_pre_paths", [])[:3])
            post = ", ".join(p.split("/")[-1] for p in c.get("retrieved_paths", [])[:3])
            L(f"| {c['id']} | {c['rerank_effect']} | {pre} | {post} |")
    L("")

    # Hybrid retrieval — dense vs BM25 contribution.
    L("## Hybrid retrieval (dense ∪ BM25)")
    L("")
    L(f"- avg candidate-pool size: **{_num(agg.get('pool_size_avg'))}**")
    L(f"- expected path found by — both: {agg.get('expected_found_both', 0)} · "
      f"dense-only: {agg.get('expected_found_dense_only', 0)} · "
      f"bm25-only: {agg.get('expected_found_bm25_only', 0)} · "
      f"none: {agg.get('expected_found_none', 0)}")
    rows = [c for c in cases if c.get("source_counts")]
    if rows:
        L("")
        L("| id | pool | dense | bm25 | both | expected found by |")
        L("|---|---|---|---|---|---|")
        for c in rows:
            sc = c.get("source_counts", {})
            L(f"| {c['id']} | {c.get('pool_size', 0)} | "
              f"{sc.get('dense', 0)} | {sc.get('bm25', 0)} | {sc.get('both', 0)} | "
              f"{c.get('expected_found_by') or '—'} |")
    L("")

    L("## Per-case")
    L("")
    L("| id | mode | hit@k | mrr | total ms | passed |")
    L("|---|---|---|---|---|---|")
    for c in cases:
        L(f"| {c['id']} | {c['predicted_mode']} | "
          f"{'' if c['hit_at_k'] is None else ('Y' if c['hit_at_k'] else 'N')} | "
          f"{_num(c['mrr'])} | {_num(c['latency_ms'].get('total_ms'))} | "
          f"{'✅' if c['passed'] else '❌'} |")
    L("")

    L("## Recommendations")
    L("")
    for rec in _recommendations(agg, failed):
        L(f"- {rec}")
    L("")
    return "\n".join(lines)


def _recommendations(agg, failed) -> list[str]:
    recs = []
    if (agg.get("hit@k_rate") or 1) < 0.8:
        recs.append("Retrieval Hit@k below 80% — review chunking or expected paths for "
                    "failing cases; consider raising RERANK_CANDIDATES.")
    if (agg.get("citation_validity") or 1) < 1.0:
        recs.append("Citation validity below 100% — the model emitted invalid [n] "
                    "markers; tighten the prompt or post-validate citations.")
    if (agg.get("router_intent_acc") or 1) < 0.95:
        recs.append("Router intent accuracy below 95% — extend the metadata/freshness "
                    "patterns in rag/routing.py.")
    if agg.get("mrr") and agg.get("mrr_pre_rerank") and agg["mrr"] < agg["mrr_pre_rerank"]:
        recs.append("Rerank MRR is lower than pre-rerank MRR — the reranker may be "
                    "hurting on this set; inspect RERANK_MIN_SCORE.")
    if not recs and not failed:
        recs.append("All thresholds met. Save this run as the baseline "
                    "(reports/evals/baseline.json) to guard against regressions.")
    return recs


def write_reports(run: EvalRunResult, out_dir: str | Path,
                  baseline_name: str | None = None) -> dict:
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    run_dict = run.to_dict()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")

    paths = {}
    for label, target in [("run_json", out / "runs" / f"{stamp}.json"),
                          ("latest_json", out / "latest.json")]:
        target.write_text(json.dumps(run_dict, indent=2))
        paths[label] = str(target)
    md = to_markdown(run_dict)
    for label, target in [("run_md", out / "runs" / f"{stamp}.md"),
                          ("latest_md", out / "latest.md")]:
        target.write_text(md)
        paths[label] = str(target)
    if baseline_name:
        bpath = out / f"{baseline_name}.json"
        bpath.write_text(json.dumps(run_dict, indent=2))
        paths["baseline"] = str(bpath)
    return paths
