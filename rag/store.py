"""Chroma persistent store. Embedded, no Docker.

We pass our own embeddings, so Chroma is used purely as a vector index +
metadata filter. Chunk text lives in the document; metadata in the payload.
"""
import chromadb
from configs.settings import CHROMA_DIR, COLLECTION

# Metadata keys we persist (Chroma metadata must be flat scalars).
META_KEYS = ("library", "repo", "branch", "commit_hash",
             "file_path", "heading_path", "github_url", "chunk_type",
             "indexed_at", "source_type", "symbol")


class Store:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.col = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})

    def upsert(self, chunks: list[dict], vectors: list[list[float]]):
        ids = [c["chunk_id"] for c in chunks]
        docs = [c["text"] for c in chunks]
        metas = [{k: c.get(k, "") for k in META_KEYS} for c in chunks]
        self.col.upsert(ids=ids, embeddings=vectors, documents=docs, metadatas=metas)

    def delete_file(self, repo: str, file_path: str):
        self.col.delete(where={"$and": [{"repo": repo}, {"file_path": file_path}]})

    def delete_by_library(self, library: str):
        """Remove every chunk for a library (used by full refresh)."""
        self.col.delete(where={"library": library})

    def delete_by_file(self, library: str, file_path: str):
        """Remove every chunk for one file in a library (used by incremental refresh)."""
        self.col.delete(where={"$and": [{"library": library},
                                        {"file_path": file_path}]})

    def count_library(self, library: str) -> int:
        return len(self.col.get(where={"library": library}, include=[])["ids"])

    def query(self, vector: list[float], k: int, libraries: list[str] | None = None):
        where = None
        if libraries:
            where = ({"library": libraries[0]} if len(libraries) == 1
                     else {"library": {"$in": libraries}})
        res = self.col.query(query_embeddings=[vector], n_results=k, where=where)
        hits = []
        for cid, doc, meta, dist in zip(res["ids"][0],
                                        res["documents"][0],
                                        res["metadatas"][0],
                                        res["distances"][0]):
            hits.append({"id": cid, "text": doc, "meta": meta, "distance": dist})
        return hits

    def get_library_docs(self, library: str) -> list[tuple]:
        """All (chunk_id, text, metadata) for a library — used to build the BM25 index."""
        res = self.col.get(where={"library": library},
                           include=["documents", "metadatas"])
        return list(zip(res["ids"], res["documents"], res["metadatas"]))

    def get_by_ids(self, ids: list[str]) -> list[dict]:
        """Fetch chunk records by id (for BM25-only candidates). distance is unknown."""
        if not ids:
            return []
        res = self.col.get(ids=ids, include=["documents", "metadatas"])
        return [{"id": cid, "text": doc, "meta": meta, "distance": None}
                for cid, doc, meta in zip(res["ids"], res["documents"],
                                          res["metadatas"])]

    def get_by_symbol(self, symbol: str, library: str | None = None) -> list[dict]:
        """Exact-match lookup of an API symbol. Returns hits with distance 0.0."""
        where = ({"$and": [{"symbol": symbol}, {"library": library}]}
                 if library else {"symbol": symbol})
        res = self.col.get(where=where, include=["documents", "metadatas"])
        return [{"id": cid, "text": doc, "meta": meta, "distance": 0.0}
                for cid, doc, meta in zip(res["ids"], res["documents"],
                                          res["metadatas"])]

    def count(self) -> int:
        return self.col.count()
