"""Local embeddings via sentence-transformers (no API key needed)."""
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from configs.settings import EMBED_MODEL


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str], is_query: bool = False) -> list[list[float]]:
    # bge models recommend a query prefix for retrieval queries.
    if is_query:
        texts = [f"Represent this sentence for searching relevant passages: {t}"
                 for t in texts]
    vecs = _model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vecs.tolist()
