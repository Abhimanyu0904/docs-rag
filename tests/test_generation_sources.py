"""_sources() citation formatting — must tolerate hybrid hit shapes (no LLM)."""
import rag.generation as gen
from rag.generation import _sources


_HIT = [{"id": "a", "text": "torch.save(model.state_dict(), path)", "distance": 0.1,
         "rerank_score": 0.9,
         "meta": {"library": "pytorch", "file_path": "a.md",
                  "github_url": "https://x/a.md#L1", "heading_path": "H"}}]


def test_answer_degrades_when_ollama_unreachable(monkeypatch):
    # Ollama down must not crash: return a clear fix + the retrieved sources.
    def boom(*a, **k):
        raise ConnectionError("connection refused")
    monkeypatch.setattr(gen.ollama, "chat", boom)
    res = gen.answer("how do I save a model?", _HIT)
    assert res.get("llm_error") and "Ollama" in res["answer"]
    assert len(res["sources"]) == 1               # retrieval still surfaced


def test_stream_degrades_when_ollama_unreachable(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("connection refused")
    monkeypatch.setattr(gen.ollama, "chat", boom)
    evs = list(gen.stream_answer("how do I save a model?", _HIT))
    assert any("Ollama" in e.get("text", "") for e in evs if e["type"] == "token")
    assert evs[-1]["type"] == "sources" and len(evs[-1]["sources"]) == 1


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
