"""Unit tests for pure eval metric functions."""
from evals import metrics


def test_hit_at_k():
    paths = ["docs/source/cuda.md", "docs/source/amp.md"]
    assert metrics.hit_at_k(paths, ["cuda.md"], 6) is True
    assert metrics.hit_at_k(paths, ["amp"], 6) is True
    assert metrics.hit_at_k(paths, ["serialization"], 6) is False
    assert metrics.hit_at_k(["a.md", "cuda.md"], ["cuda"], 1) is False   # not in top-1
    assert metrics.hit_at_k(["a.md", "cuda.md"], ["cuda"], 2) is True
    assert metrics.hit_at_k(paths, [], 6) is True                         # no expectation


def test_mrr():
    paths = ["a.md", "b.md", "target.md"]
    assert metrics.mrr(paths, ["target"]) == 1.0 / 3
    assert metrics.mrr(paths, ["a"]) == 1.0
    assert metrics.mrr(paths, ["missing"]) == 0.0


def test_recall_at_k():
    paths = ["x.md", "y.md", "z.md"]
    assert metrics.recall_at_k(paths, ["x", "y"], 6) == 1.0
    assert metrics.recall_at_k(paths, ["x", "missing"], 6) == 0.5
    assert metrics.recall_at_k(paths, [], 6) == 1.0


def test_required_and_forbidden_terms():
    ans = "Use torch.save with pickle_protocol set to 2."
    assert metrics.contains_required_terms(ans, ["torch.save", "pickle_protocol"])
    assert metrics.missing_terms(ans, ["torch.save", "nope"]) == ["nope"]
    assert metrics.contains_forbidden_terms(ans, ["TensorFlow"]) is False
    assert metrics.found_forbidden_terms("I love TensorFlow", ["tensorflow"]) == ["tensorflow"]


def test_has_code_block():
    assert metrics.has_code_block("text\n```python\nx=1\n```\nmore")
    assert not metrics.has_code_block("no code here")
    assert not metrics.has_code_block("only one ``` fence")


def test_citation_validity():
    assert metrics.citation_validity("see [1] and [2]", 3)["valid"]
    assert metrics.citation_validity("see [1] and [2]", 3)["has_citation"]
    bad = metrics.citation_validity("see [0] and [5]", 3)
    assert not bad["valid"]
    assert set(bad["invalid"]) == {0, 5}
    none = metrics.citation_validity("no markers", 3)
    assert none["valid"] and not none["has_citation"]


def test_library_detection_score():
    assert metrics.library_detection_score(["pytorch"], ["pytorch"]) == 1.0
    assert metrics.library_detection_score([], []) == 1.0
    assert metrics.library_detection_score(["pytorch"], ["fastapi"]) == 0.0
    assert metrics.library_detection_score(["a", "b"], ["a"]) == 0.5


def test_symbols_present():
    rs = ["torch.save", "torch.load"]
    assert metrics.symbols_present(rs, expected_any=["torch.save"])
    assert metrics.symbols_present(rs, expected_all=["torch.save", "torch.load"])
    assert not metrics.symbols_present(rs, expected_all=["torch.save", "torch.cat"])


def test_keyword_grounding():
    srcs = ["torch.save serializes an object using pickle_protocol"]
    assert metrics.keyword_grounding("answer", srcs, ["pickle_protocol"])
    assert not metrics.keyword_grounding("answer", srcs, ["tensorflow"])
    assert metrics.keyword_grounding("answer", srcs, [])  # no terms -> vacuous
