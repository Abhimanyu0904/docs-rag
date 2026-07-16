"""Aggregate rate logic — notably that skipped checks don't count as failures.

Regression guard: under --no-generate, citation checks are skipped; they must read
as n/a (None), never as a false 0% that fails the thresholds.
"""
from evals.runner import _rate
from evals.schema import CaseResult


def _case(checks):
    r = CaseResult(id="x", question="q")
    for name, status in checks:
        if status == "pass":
            r.add(name, True)
        elif status == "fail":
            r.add(name, False)
        else:
            r.skip(name)
    return r


def test_rate_excludes_skips():
    # 1 pass + 1 skip -> 100% (skip ignored), NOT 50%
    results = [_case([("citation_valid", "pass")]),
               _case([("citation_valid", "skip")])]
    assert _rate(results, "citation_valid") == 1.0


def test_rate_is_none_when_all_skipped():
    results = [_case([("citation_valid", "skip")]),
               _case([("citation_valid", "skip")])]
    assert _rate(results, "citation_valid") is None


def test_rate_counts_pass_and_fail():
    results = [_case([("hit@k", "pass")]), _case([("hit@k", "fail")])]
    assert _rate(results, "hit@k") == 0.5


def test_rate_none_for_unknown_check():
    assert _rate([_case([("x", "pass")])], "nonexistent") is None
