"""BM25 lexical retrieval: tokenization, ranking, persistence (no model, no store)."""
from rag import bm25
from rag.bm25 import BM25Index, BM25Document


def test_tokenize_api_and_case_fragments():
    assert bm25.tokenize("torch.Tensor.to") == ["torch", "tensor"]   # 'to' is a stopword
    assert "pretrained" in bm25.tokenize("from_pretrained")          # snake_case split
    assert bm25.tokenize("FastAPI") == ["fast", "api"]               # camelCase split
    assert bm25.tokenize("LoRA") == ["lo", "ra"]
    assert bm25.tokenize("get_autocast_dtype") == ["get", "autocast", "dtype"]
    toks = bm25.tokenize("DataLoader")                               # camelCase
    assert "data" in toks and "loader" in toks


def _docs():
    return [
        BM25Document("d1", "torch save and load a model state_dict to disk"),
        BM25Document("d2", "FastAPI dependency injection with Depends"),
        BM25Document("d3", "a recipe for cooking pasta with tomato sauce"),
    ]


def test_bm25_ranks_exact_term_match_first():
    idx = BM25Index.build(_docs())
    hits = idx.search("save model state_dict", top_k=3)
    assert hits and hits[0].chunk_id == "d1"
    ids = [h.chunk_id for h in hits]
    assert "d3" not in ids[:1]                                       # unrelated not on top


def test_bm25_unrelated_query_scores_low_or_empty():
    idx = BM25Index.build(_docs())
    hits = idx.search("kubernetes helm chart", top_k=3)
    assert hits == [] or all(h.chunk_id != "d1" for h in hits)


def test_bm25_persistence_roundtrip():
    idx = BM25Index.build(_docs())
    idx2 = BM25Index.from_dict(idx.to_dict())
    assert idx2.N == idx.N
    assert idx2.search("FastAPI Depends", 3)[0].chunk_id == "d2"


def test_bm25_top_k_limit():
    idx = BM25Index.build(_docs())
    assert len(idx.search("a model with sauce save", top_k=1)) <= 1
