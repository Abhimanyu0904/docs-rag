"""Compare an eval run against a baseline and report regressions.

    venv/bin/python -m scripts.compare_eval_runs \
        --current reports/evals/latest.json --baseline reports/evals/baseline.json
    # add --fail-on-regression to exit non-zero (for CI)
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.compare import compare, format_comparison


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--fail-on-regression", action="store_true")
    args = ap.parse_args()

    if not Path(args.baseline).exists():
        print(f"Baseline not found: {args.baseline}\n"
              f"Create one with:  ... run_evals ... --baseline-name baseline")
        sys.exit(2)

    cur = json.loads(Path(args.current).read_text())
    base = json.loads(Path(args.baseline).read_text())
    cmp = compare(cur, base)
    print(format_comparison(cmp))

    if cmp["has_regression"] and args.fail_on_regression:
        sys.exit(1)


if __name__ == "__main__":
    main()
