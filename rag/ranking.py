"""Cross-encoder reranking with a conservative retrieval blend (local, no API).

The bi-encoder (bge-small) embeds query and passages separately — good recall,
imprecise ordering. A cross-encoder reads (query, passage) together and scores
relevance directly. But pure cross-encoder ordering can bury a page that vector
search ranked #1 under a semantically-plausible-but-less-canonical page.

So:
- the **gate** ("I don't know") uses the raw cross-encoder score — the best signal
  for whether a passage is on-topic at all (unchanged, calibrated to RERANK_MIN_SCORE);
- the **ordering** blends three normalized signals — cross-encoder, dense (vector), and
  BM25 (lexical) — plus a small file-name boost, so a strong dense/BM25 #1 isn't buried;
- exact API-symbol matches (keep_ids) stay pinned ahead of everything — the user named
  that symbol, so it is the answer.

`_blend_order` is pure (no model) and unit-tested directly.
"""
import re
import math
from functools import lru_cache

from sentence_transformers import CrossEncoder
from configs.settings import (RERANK_MODEL, RERANK_WEIGHT, DENSE_WEIGHT,
                              BM25_WEIGHT, PATH_BOOST, SYMBOL_BOOST)


@lru_cache(maxsize=1)
def _model() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _minmax(vals: list[float]) -> list[float]:
    """Scale to [0,1]. All-equal -> 1.0 (neutral, no spurious separation)."""
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [1.0] * len(vals)
    return [(v - lo) / (hi - lo) for v in vals]


def _dense_value(h: dict):
    """Dense score for a hit: explicit dense_score, else 1-distance, else None."""
    if h.get("dense_score") is not None:
        return h["dense_score"]
    d = h.get("distance")
    return (1.0 - d) if d is not None else None


def _norm_field(values: list) -> list[float]:
    """Min-max normalize, treating missing (None) as the lowest (0.0)."""
    present = [v for v in values if v is not None]
    if not present:
        return [0.0] * len(values)
    lo, hi = min(present), max(present)
    out = []
    for v in values:
        if v is None:
            out.append(0.0)
        elif hi - lo < 1e-9:
            out.append(1.0)
        else:
            out.append((v - lo) / (hi - lo))
    return out


def _path_boost(query: str, file_path: str) -> float:
    """Small bump if a file-name token (len>=4) appears in the query.

    e.g. query 'use the PyTorch DataLoader' boosts data.md ('data' in 'dataloader');
    'how does autograd work' boosts notes/autograd.md.
    """
    stem = file_path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    q = query.lower()
    toks = [t for t in re.split(r"[._\-]+", stem) if len(t) >= 4]
    return PATH_BOOST if any(t in q for t in toks) else 0.0


def _symbol_boost(query: str, symbol: str | None) -> float:
    """Bump an API chunk when the query names its function/class.

    Prose queries like 'how do I clip gradients' name no dotted symbol, so the
    exact-symbol pin never fires and the terse docstring loses rank-1 to prose.
    Leaf of 'torch.nn.utils.clip_grad_norm_' is [clip, grad, norm]; a query word
    that prefix-matches a token (either direction, len>=3) counts, so 'clip
    gradients' matches clip + grad(ients). Full boost when the query names the
    whole symbol (all tokens) or at least two of them; half for a single token.
    """
    if not symbol:
        return 0.0
    leaf = symbol.rsplit(".", 1)[-1].lower()
    toks = [t for t in re.split(r"[._\-]+", leaf) if len(t) >= 3]
    if not toks:
        return 0.0
    qwords = [w for w in re.split(r"\W+", query.lower()) if len(w) >= 3]
    matched = sum(1 for t in toks
                  if any(w.startswith(t) or t.startswith(w) for w in qwords))
    if matched == len(toks) or matched >= 2:
        return SYMBOL_BOOST
    return SYMBOL_BOOST * 0.5 if matched == 1 else 0.0


def _blend_order(query: str, hits: list[dict], top_k: int, min_score: float,
                 keep_ids: set | None = None) -> list[dict]:
    """Gate on cross-encoder score, order by blended score. Pure (no model)."""
    if not hits:
        return []
    keep_ids = keep_ids or set()
    # Gate FIRST, then normalize over the on-topic survivors only — so off-topic BM25-only
    # candidates dragged into the pool can't skew the score normalization.
    exact = [h for h in hits if h["id"] in keep_ids]
    rest = [h for h in hits
            if h["id"] not in keep_ids and h.get("rerank_score", 0.0) >= min_score]
    survivors = exact + rest
    if not survivors:
        return []
    norm_rerank = _minmax([h.get("rerank_score", 0.0) for h in survivors])
    norm_dense = _norm_field([_dense_value(h) for h in survivors])
    norm_bm25 = _norm_field([h.get("bm25_score") for h in survivors])
    for h, nr, nd, nb in zip(survivors, norm_rerank, norm_dense, norm_bm25):
        h["blended_score"] = round(
            RERANK_WEIGHT * nr + DENSE_WEIGHT * nd + BM25_WEIGHT * nb
            + _path_boost(query, h["meta"].get("file_path", ""))
            + _symbol_boost(query, h["meta"].get("symbol")), 4)

    exact.sort(key=lambda h: h["blended_score"], reverse=True)
    rest.sort(key=lambda h: h["blended_score"], reverse=True)
    return (exact + rest)[:top_k]


def rerank(query: str, hits: list[dict], top_k: int, min_score: float,
           keep_ids: set | None = None) -> list[dict]:
    """Score with the cross-encoder, then gate + blend-order. Returns top_k hits."""
    if not hits:
        return []
    scores = _model().predict([(query, h["text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["rerank_score"] = round(_sigmoid(float(s)), 4)
    return _blend_order(query, hits, top_k, min_score, keep_ids)
