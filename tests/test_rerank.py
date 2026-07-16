"""Blended reranking logic (pure functions — no cross-encoder model loaded)."""
from rag.ranking import _blend_order, _minmax, _path_boost


def hit(id, rr, dist, path, text="x"):
    return {"id": id, "rerank_score": rr, "distance": dist,
            "meta": {"file_path": path}, "text": text}


def test_minmax_basic_and_degenerate():
    assert _minmax([0.0, 5.0, 10.0]) == [0.0, 0.5, 1.0]
    assert _minmax([3.0, 3.0, 3.0]) == [1.0, 1.0, 1.0]   # all-equal -> neutral
    assert _minmax([]) == []


def test_path_boost_matches_filename_token():
    assert _path_boost("how do I use the pytorch dataloader", "docs/data.md") > 0
    assert _path_boost("how does autograd work", "docs/notes/autograd.md") > 0
    assert _path_boost("how do I create a route", "docs/data.md") == 0
    assert _path_boost("anything", "docs/io.md") == 0       # token too short (<4)


def test_exact_symbol_match_pinned_to_top_even_with_low_score():
    hits = [hit("a", 0.95, 0.30, "other.md"),
            hit("b", 0.90, 0.05, "data.md"),
            hit("c", 0.10, 0.40, "torch_save.md")]   # low score, but exact symbol
    out = _blend_order("torch.save params", hits, top_k=6, min_score=0.5,
                       keep_ids={"c"})
    assert out[0]["id"] == "c"                        # pinned despite low score & gate


def test_vector_signal_rescues_canonical_page():
    # 'a' has the best cross-encoder score but poor vector rank; 'b' is vector #1 and
    # its filename matches the query -> the blend should lift 'b' to the top.
    hits = [hit("a", 0.92, 0.40, "other.md"),
            hit("b", 0.80, 0.02, "data.md"),
            hit("c", 0.60, 0.50, "misc.md")]
    out = _blend_order("how do I use the dataloader", hits, top_k=6, min_score=0.5)
    assert out[0]["id"] == "b"                        # was 'a' under pure cross-encoder


def test_gate_excludes_low_score_non_exact():
    hits = [hit("a", 0.90, 0.10, "x.md"),
            hit("b", 0.10, 0.05, "y.md")]            # below min_score, not exact
    out = _blend_order("q", hits, top_k=6, min_score=0.5)
    assert [h["id"] for h in out] == ["a"]


def test_missing_scores_do_not_crash():
    hits = [{"id": "a", "meta": {"file_path": "a.md"}, "text": "x"},  # no scores
            hit("b", 0.9, 0.1, "b.md")]
    out = _blend_order("q", hits, top_k=6, min_score=0.5)
    assert "b" in [h["id"] for h in out]             # 'a' gated out (score defaults 0)


def test_empty_pool():
    assert _blend_order("q", [], top_k=6, min_score=0.5) == []


# --- hybrid (dense + BM25) blend ---

def hit3(id, rr, dense, bm25, path, text="x"):
    return {"id": id, "rerank_score": rr, "dense_score": dense, "bm25_score": bm25,
            "meta": {"file_path": path}, "text": text}


def test_blend_handles_missing_bm25_and_dense_scores():
    hits = [hit3("a", 0.90, 0.50, None, "a.md"),     # no bm25
            hit3("b", 0.85, None, 12.0, "b.md")]     # no dense (bm25-only)
    out = _blend_order("q", hits, top_k=6, min_score=0.5)
    assert {h["id"] for h in out} == {"a", "b"}      # no crash, both survive gate


def test_bm25_signal_lifts_lexical_match():
    # equal cross-encoder + dense; 'a' has a strong BM25 (exact term) match -> ranks first
    hits = [hit3("a", 0.85, 0.50, 20.0, "a.md"),
            hit3("b", 0.85, 0.50, 0.0, "b.md")]
    out = _blend_order("q", hits, top_k=6, min_score=0.5)
    assert out[0]["id"] == "a"


def test_legacy_distance_feeds_dense_signal():
    # hits carrying only `distance` (no dense_score): equal cross-encoder, so the lower
    # distance must win via the dense signal (backward-compat for the old hit shape).
    hits = [hit("a", 0.85, 0.40, "a.md"), hit("b", 0.85, 0.02, "b.md")]
    out = _blend_order("q", hits, top_k=6, min_score=0.5)
    assert out[0]["id"] == "b"
