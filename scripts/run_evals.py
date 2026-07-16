"""Run the golden eval dataset through the full pipeline and write reports.

    venv/bin/python -m scripts.run_evals --dataset evals/golden.jsonl
    venv/bin/python -m scripts.run_evals --dataset evals/golden.jsonl --quick
    venv/bin/python -m scripts.run_evals --dataset evals/golden.jsonl --no-generate
    venv/bin/python -m scripts.run_evals --dataset evals/golden.jsonl --baseline-name baseline

Flags:
  --quick         skip RAG LLM generation; still run deterministic metadata answers
  --no-generate   never call Ollama at all — pure router + retrieval + rerank metrics
  --out-dir       where reports go (default reports/evals)
  --baseline-name also save the run as <name>.json (e.g. "baseline")
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.schema import load_cases
from evals.runner import run
from evals.report import write_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="evals/golden.jsonl")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-generate", dest="no_generate", action="store_true")
    ap.add_argument("--out-dir", default="reports/evals")
    ap.add_argument("--baseline-name", default=None)
    args = ap.parse_args()

    generate_rag = not (args.quick or args.no_generate)
    generate_metadata = not args.no_generate

    cases = load_cases(args.dataset)
    mode = ("full" if generate_rag else ("quick" if args.quick else "no-generate"))
    print(f"Running {len(cases)} cases [{mode}] …")

    result = run(cases, generate_rag, generate_metadata, args.dataset, args.quick)
    paths = write_reports(result, args.out_dir, args.baseline_name)

    agg = result.aggregate
    n_pass = sum(1 for c in result.cases if c.passed)
    print(f"\n{n_pass}/{len(result.cases)} cases passed  |  thresholds "
          f"{'PASS' if result.threshold_pass else 'FAIL'}")
    pct = lambda x: "—" if x is None else f"{x*100:.0f}%"
    print(f"  router intent : {pct(agg['router_intent_acc'])}")
    print(f"  lib detection : {pct(agg['library_detection_acc'])}")
    print(f"  Hit@k         : {pct(agg['hit@k_rate'])}")
    print(f"  Symbol@1      : {pct(agg['symbol@1_rate'])}")
    print(f"  MRR post/pre  : {agg['mrr']} / {agg['mrr_pre_rerank']}")
    print(f"  citation valid: {pct(agg['citation_validity'])}")
    print(f"  retrieval avg : {agg['retrieval_ms_avg']} ms")
    print(f"\nReports: {paths['latest_md']}")
    if not result.threshold_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
