"""Retrieval: detect library, embed query, filtered vector search, score gate.

For queries that name a specific API symbol (e.g. "torch.save", "nn.Conv2d"),
we add an exact-symbol boost: the matching API chunk is looked up directly by
metadata and pinned to the top. Dense embeddings alone don't reliably prefer the
exact symbol over similarly-named ones, and the API reference is the whole reason
those chunks exist.
"""
import re

from rag.embedder import embed
from rag.store import Store
from rag.ranking import rerank
from rag import bm25
from configs import registry
from configs.settings import (TOP_K, MAX_DISTANCE, RERANK_MIN_SCORE,
                              HYBRID_RETRIEVAL_ENABLED, DENSE_CANDIDATE_K,
                              BM25_CANDIDATE_K)

# Dotted API names like torch.save, nn.Conv2d, torch.nn.functional.relu
_DOTTED = re.compile(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b")


def detect_libraries(query: str) -> list[str]:
    """Which configured libraries the query is about. Empty -> search all."""
    q = query.lower()
    return [lib for lib, words in registry.aliases_map().items()
            if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)]


def _symbol_candidates(query: str, prefixes: list[str]) -> list[str]:
    """Fully-qualified symbol names the query might reference.

    e.g. prefixes ["torch."]: "nn.Conv2d" -> ["nn.Conv2d", "torch.nn.Conv2d"].
    """
    cands: list[str] = []
    for tok in _DOTTED.findall(query):
        cands.append(tok)
        for p in prefixes:
            if not tok.startswith(p):
                cands.append(f"{p}{tok}")
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def candidate_pool(query: str, store: Store,
                   libraries: list[str] | None = None) -> tuple[list[dict], set, list[str]]:
    """The pre-rerank candidate pool: exact symbol hits first, then vector hits.

    Returned separately so callers (e.g. the eval runner) can measure reranker lift.
    Returns (pool, keep_ids, detected_libraries).
    """
    libs = libraries if libraries else detect_libraries(query)
    lib = libs[0] if len(libs) == 1 else None

    # Symbol prefixes come from the detected libraries (or all, if none detected).
    prefixes: list[str] = []
    for L in (libs or registry.libraries()):
        prefixes.extend(registry.symbol_prefixes(L))

    # Exact API-symbol matches (e.g. "torch.save") — always kept, the reranker
    # only orders them.
    symbol_hits: list[dict] = []
    for cand in _symbol_candidates(query, prefixes):
        symbol_hits.extend(store.get_by_symbol(cand, library=lib))

    qvec = embed([query], is_query=True)[0]
    dense_hits = store.query(qvec, k=DENSE_CANDIDATE_K, libraries=libs or None)

    # BM25 lexical candidates per library (chunk_id -> best bm25 score).
    bm25_scores: dict[str, float] = {}
    if HYBRID_RETRIEVAL_ENABLED:
        for L in (libs or registry.libraries()):
            for hit in bm25.search(query, L, BM25_CANDIDATE_K):
                prev = bm25_scores.get(hit.chunk_id)
                if prev is None or hit.score > prev:
                    bm25_scores[hit.chunk_id] = hit.score

    pool, seen, keep_ids = [], set(), set()

    def _add(h, source, *, keep=False):
        if h["id"] in seen:
            return
        seen.add(h["id"])
        d = h.get("distance")
        h["dense_score"] = (1.0 - d) if d is not None else None
        h["bm25_score"] = bm25_scores.get(h["id"])
        h["source"] = source
        if keep:
            keep_ids.add(h["id"])
        pool.append(h)

    for h in symbol_hits:          # exact symbol matches (pinned)
        _add(h, "symbol", keep=True)
    for h in dense_hits:           # dense / vector candidates
        _add(h, "both" if h["id"] in bm25_scores else "dense")

    # BM25-only candidates: fetch their chunk records and add.
    bm25_only = [cid for cid in bm25_scores if cid not in seen]
    for h in store.get_by_ids(bm25_only):
        _add(h, "bm25")

    return pool, keep_ids, libs


def retrieve(query: str, store: Store, k: int = TOP_K,
             libraries: list[str] | None = None) -> list[dict]:
    pool, keep_ids, _ = candidate_pool(query, store, libraries)
    try:
        return rerank(query, pool, k, RERANK_MIN_SCORE, keep_ids=keep_ids)
    except Exception:
        # Fallback: cosine gate (reranker model unavailable / offline first run).
        gated = [h for h in pool
                 if h["id"] in keep_ids
                 or (h.get("distance") is not None and h["distance"] <= MAX_DISTANCE)]
        return gated[:k]
