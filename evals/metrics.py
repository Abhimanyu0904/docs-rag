"""Pure, testable eval metric functions. No I/O, no models, no Ollama."""
import re

_CITATION = re.compile(r"\[(\d+)\]")
_CODE_FENCE = re.compile(r"```")


def _matches(path: str, needle: str) -> bool:
    return needle.lower() in path.lower()


def hit_at_k(retrieved_paths: list[str], expected_any: list[str], k: int) -> bool:
    """True if ANY expected path-substring appears in the first k retrieved paths."""
    if not expected_any:
        return True
    topk = retrieved_paths[:k]
    return any(_matches(p, e) for p in topk for e in expected_any)


def mrr(retrieved_paths: list[str], expected_any: list[str]) -> float:
    """Reciprocal rank of the first retrieved path matching any expected substring."""
    if not expected_any:
        return 0.0
    for i, p in enumerate(retrieved_paths, 1):
        if any(_matches(p, e) for e in expected_any):
            return 1.0 / i
    return 0.0


def recall_at_k(retrieved_paths: list[str], expected_all: list[str], k: int) -> float:
    """Fraction of expected_all paths present in the first k retrieved paths."""
    if not expected_all:
        return 1.0
    topk = retrieved_paths[:k]
    found = sum(1 for e in expected_all if any(_matches(p, e) for p in topk))
    return found / len(expected_all)


def symbols_present(retrieved_symbols: list[str], expected_any=None,
                    expected_all=None) -> bool:
    rs = {s for s in retrieved_symbols if s}
    if expected_all and not all(s in rs for s in expected_all):
        return False
    if expected_any and not any(s in rs for s in expected_any):
        return False
    return True


def missing_terms(answer: str, terms: list[str]) -> list[str]:
    a = (answer or "").lower()
    return [t for t in (terms or []) if t.lower() not in a]


def contains_required_terms(answer: str, terms: list[str]) -> bool:
    return not missing_terms(answer, terms)


def found_forbidden_terms(answer: str, terms: list[str]) -> list[str]:
    a = (answer or "").lower()
    return [t for t in (terms or []) if t.lower() in a]


def contains_forbidden_terms(answer: str, terms: list[str]) -> bool:
    return bool(found_forbidden_terms(answer, terms))


def has_code_block(answer: str) -> bool:
    return (answer or "").count("```") >= 2


def citation_markers(answer: str) -> list[int]:
    return [int(m) for m in _CITATION.findall(answer or "")]


def citation_validity(answer: str, n_sources: int) -> dict:
    """Every [n] must satisfy 1 <= n <= n_sources. No [0], no out-of-range."""
    markers = citation_markers(answer)
    invalid = [n for n in markers if n < 1 or n > n_sources]
    return {
        "markers": markers,
        "invalid": invalid,
        "has_citation": bool(markers),
        "valid": len(invalid) == 0,
    }


def library_detection_score(expected: list[str], actual: list[str]) -> float:
    """1.0 if the detected library set equals the expected set, else Jaccard overlap."""
    e, a = set(expected or []), set(actual or [])
    if e == a:
        return 1.0
    if not e and not a:
        return 1.0
    union = e | a
    return len(e & a) / len(union) if union else 0.0


def keyword_grounding(answer: str, source_texts: list[str], terms: list[str]) -> bool:
    """Heuristic faithfulness: at least one important answer term appears in a cited
    source's text. Empty terms -> vacuously grounded."""
    terms = [t for t in (terms or []) if t]
    if not terms:
        return True
    joined = " ".join(source_texts).lower()
    return any(t.lower() in joined for t in terms)
