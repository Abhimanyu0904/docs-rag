"""Local Okapi BM25 lexical retrieval — stdlib only, no extra dependencies.

A per-library inverted index persisted as JSON under .indexes/bm25/<library>.json.
BM25 complements dense embeddings: it recovers exact terms, API/class names, file
names, and rare tokens that a 384-dim bi-encoder can blur. Built at index/refresh time,
loaded (and cached) at query time. Chunk text/metadata stay in Chroma — the BM25 index
only maps chunk_id -> score.
"""
import re
import json
import math
from dataclasses import dataclass
from functools import lru_cache

from configs.settings import ROOT, BM25_K1, BM25_B

BM25_DIR = ROOT / ".indexes" / "bm25"

# Split camelCase boundaries (FastAPI -> Fast API, torch.Tensor -> torch.Tensor) so the
# query and the docs tokenize the same way.
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_STOP = {"the", "a", "an", "of", "to", "in", "is", "and", "or", "for", "on", "with",
         "how", "do", "does", "i", "this", "that", "it", "as", "by", "be", "are",
         "at", "from", "use", "using", "can", "you", "your", "what", "when", "if"}


def tokenize(text: str) -> list[str]:
    """Lowercase, split camelCase + on non-alphanumerics, drop stopwords/very-short.

    'torch.Tensor.to' -> [torch, tensor, to]; 'from_pretrained' -> [from? dropped, pretrained];
    'FastAPI' -> [fast, api]; 'LoRA' -> [lo, ra]. Query and docs share this, so exact
    fragments still match.
    """
    text = _CAMEL.sub(" ", text)
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if len(t) >= 2 and t not in _STOP]


@dataclass
class BM25Document:
    chunk_id: str
    text: str
    library: str = ""
    path: str = ""
    title: str = ""
    symbol: str = ""


@dataclass
class BM25Hit:
    chunk_id: str
    score: float


class BM25Index:
    def __init__(self, chunk_ids, doc_len, postings, avgdl,
                 k1: float = BM25_K1, b: float = BM25_B):
        self.chunk_ids = chunk_ids        # doc_idx -> chunk_id
        self.doc_len = doc_len            # doc_idx -> token count
        self.postings = postings          # term -> [[doc_idx, tf], ...]
        self.avgdl = avgdl
        self.N = len(chunk_ids)
        self.k1, self.b = k1, b

    @classmethod
    def build(cls, docs: list[BM25Document],
              k1: float = BM25_K1, b: float = BM25_B) -> "BM25Index":
        chunk_ids, doc_len, postings = [], [], {}
        for idx, d in enumerate(docs):
            toks = tokenize(d.text)
            chunk_ids.append(d.chunk_id)
            doc_len.append(len(toks))
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items():
                postings.setdefault(t, []).append([idx, c])
        avgdl = (sum(doc_len) / len(doc_len)) if doc_len else 0.0
        return cls(chunk_ids, doc_len, postings, avgdl, k1, b)

    def search(self, query: str, top_k: int) -> list[BM25Hit]:
        terms = tokenize(query)
        scores: dict[int, float] = {}
        for t in set(terms):
            plist = self.postings.get(t)
            if not plist:
                continue
            df = len(plist)
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            for idx, tf in plist:
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl
                                        if self.avgdl else 1)
                scores[idx] = scores.get(idx, 0.0) + idf * (tf * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [BM25Hit(self.chunk_ids[i], round(s, 4)) for i, s in ranked]

    def to_dict(self) -> dict:
        return {"k1": self.k1, "b": self.b, "avgdl": self.avgdl,
                "chunk_ids": self.chunk_ids, "doc_len": self.doc_len,
                "postings": self.postings}

    @classmethod
    def from_dict(cls, d: dict) -> "BM25Index":
        return cls(d["chunk_ids"], d["doc_len"], d["postings"], d["avgdl"],
                   d.get("k1", BM25_K1), d.get("b", BM25_B))


def index_path(library: str):
    return BM25_DIR / f"{library}.json"


def save(library: str, idx: BM25Index) -> None:
    BM25_DIR.mkdir(parents=True, exist_ok=True)
    index_path(library).write_text(json.dumps(idx.to_dict()))


@lru_cache(maxsize=16)
def _load_cached(library: str, mtime: float) -> BM25Index | None:
    # mtime is part of the cache key, so a rebuild (new mtime) invalidates the cache.
    p = index_path(library)
    if not p.exists():
        return None
    return BM25Index.from_dict(json.loads(p.read_text()))


def load(library: str) -> BM25Index | None:
    p = index_path(library)
    if not p.exists():
        return None
    return _load_cached(library, p.stat().st_mtime)


def search(query: str, library: str, top_k: int) -> list[BM25Hit]:
    idx = load(library)
    return idx.search(query, top_k) if idx else []


def rebuild_library_bm25(library: str, store) -> int:
    """(Re)build the BM25 index for one library from the chunks in the store."""
    rows = store.get_library_docs(library)
    docs = [BM25Document(chunk_id=cid, text=doc, library=library,
                         path=meta.get("file_path", ""),
                         title=meta.get("heading_path", ""),
                         symbol=meta.get("symbol", "") or "")
            for cid, doc, meta in rows]
    if not docs:
        index_path(library).unlink(missing_ok=True)
        return 0
    save(library, BM25Index.build(docs))
    return len(docs)
