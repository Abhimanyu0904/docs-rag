"""Hybrid candidate generation (dense ∪ BM25). Integration — uses the real index.

Skipped if the Chroma collection is empty. No Ollama / no server.
"""
import pytest

from rag.store import Store
from rag.retrieval import candidate_pool

_store = Store()
pytestmark = pytest.mark.skipif(_store.count() == 0,
                                reason="no indexed chunks (run scripts.index_repo)")


def test_pool_is_deduplicated_and_scored():
    pool, keep_ids, libs = candidate_pool("how do I use the PyTorch DataLoader?", _store)
    ids = [h["id"] for h in pool]
    assert len(ids) == len(set(ids))                     # no duplicate chunk ids
    for h in pool:
        assert h["source"] in {"dense", "bm25", "both", "symbol"}
        # each candidate carries at least one retrieval signal
        assert h.get("dense_score") is not None or h.get("bm25_score") is not None


def test_pool_mixes_dense_and_bm25_sources():
    pool, _, _ = candidate_pool("how do I use the PyTorch DataLoader?", _store)
    sources = {h["source"] for h in pool}
    # a normal query should pull both dense and BM25 candidates (and overlap "both")
    assert "dense" in sources
    assert "bm25" in sources or "both" in sources


def test_both_source_has_both_scores():
    pool, _, _ = candidate_pool("save and load a model state_dict", _store)
    both = [h for h in pool if h["source"] == "both"]
    for h in both:
        assert h["dense_score"] is not None and h["bm25_score"] is not None
