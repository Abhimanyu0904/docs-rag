"""_sources() citation formatting — must tolerate hybrid hit shapes (no LLM)."""
from rag.generation import _sources


def test_sources_handles_none_distance_from_bm25_only_hit():
    # BM25-only candidates carry distance=None; _sources must not crash on round(None).
    hits = [
        {"id": "a", "distance": None, "rerank_score": 0.81,
         "meta": {"library": "pytorch", "file_path": "a.md",
                  "github_url": "https://x/a.md#L1", "heading_path": "H"}},
        {"id": "b", "distance": 0.2134, "rerank_score": 0.92,
         "meta": {"library": "pytorch", "file_path": "b.md",
                  "github_url": "https://x/b.md#L9", "heading_path": "H2"}},
    ]
    s = _sources(hits)
    assert s[0]["distance"] is None              # bm25-only -> None, not a crash
    assert s[1]["distance"] == 0.2134
    assert [x["n"] for x in s] == [1, 2]
    assert s[0]["library"] == "pytorch" and s[0]["file"] == "a.md"


def test_sources_tolerates_missing_meta_keys():
    s = _sources([{"id": "a", "distance": 0.1, "meta": {}}])
    assert s[0]["library"] is None and s[0]["file"] is None and s[0]["url"] is None
