"""Lightweight tool wrappers for thinking mode.

Each wraps an EXISTING retrieval/metadata/generation primitive — no new retrieval
stack, and no web search (local Git docs stay the source of truth).
"""
from rag.store import Store
from rag.retrieval import candidate_pool
from rag.generation import answer as _generate


def search_docs(query: str, store: Store, libraries: list[str] | None = None) -> dict:
    """Hybrid candidate pool (symbol + dense + BM25) for a query/aspect."""
    pool, keep_ids, libs = candidate_pool(query, store, libraries)
    return {"pool": pool, "keep_ids": keep_ids, "libraries": libs}


def get_symbol_docs(symbol: str, store: Store, library: str | None = None) -> list[dict]:
    """Exact API-symbol lookup."""
    return store.get_by_symbol(symbol, library)


def check_repo_metadata(library: str) -> dict | None:
    from indexer.repo_store import get
    return get(library)


def inspect_retrieval(question: str, store: Store,
                      libraries: list[str] | None = None) -> list[dict]:
    """A compact view of what retrieval returns (for debug_retrieval task type)."""
    pool, _, _ = candidate_pool(question, store, libraries)
    return [{"id": h["id"], "file": h["meta"].get("file_path"),
             "symbol": h["meta"].get("symbol") or None, "source": h.get("source"),
             "dense_score": h.get("dense_score"), "bm25_score": h.get("bm25_score")}
            for h in pool[:12]]


def generate_answer(question: str, sources: list[dict], context: str = "") -> dict:
    """Single grounded generation call (no judge, no verification call)."""
    return _generate(question, sources, context=context)
