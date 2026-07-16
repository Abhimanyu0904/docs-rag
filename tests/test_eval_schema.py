"""Tests for eval schema: JSONL loading + CaseResult bookkeeping."""
from evals.schema import EvalCase, CaseResult, load_cases


def test_from_dict_ignores_unknown_and_defaults():
    c = EvalCase.from_dict({"id": "x", "question": "q?", "bogus_field": 1,
                            "requires_code": True})
    assert c.id == "x" and c.question == "q?"
    assert c.requires_code is True
    assert c.expected_libraries == [] and c.requires_citation is False


def test_load_cases_from_jsonl(tmp_path):
    f = tmp_path / "cases.jsonl"
    f.write_text(
        '{"id": "a", "question": "Q1", "expected_intent": "rag"}\n'
        "# a comment line\n"
        "\n"
        '{"id": "b", "question": "Q2", "expected_libraries": ["pytorch"]}\n'
    )
    cases = load_cases(f)
    assert [c.id for c in cases] == ["a", "b"]
    assert cases[1].expected_libraries == ["pytorch"]


def test_case_result_pass_fail_skip():
    r = CaseResult(id="x", question="q")
    assert r.passed is True
    r.add("intent", True)
    assert r.passed is True
    r.add("hit@k", False, "missed")
    assert r.passed is False
    r.skip("citation_valid", "no generation")
    statuses = {c.name: c.status for c in r.checks}
    assert statuses == {"intent": "pass", "hit@k": "fail",
                        "citation_valid": "skip"}
