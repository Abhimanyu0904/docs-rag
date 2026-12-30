"""Central config. Everything local — no API keys required."""
from pathlib import Path

# Project root (this file is in configs/)
ROOT = Path(__file__).resolve().parent.parent

REPOS_YAML = ROOT / "configs" / "repos.yaml"

# Where Chroma persists its data
CHROMA_DIR = ROOT / ".chroma"
COLLECTION = "docs"

# Local embedding model (downloads once, ~130MB). 384-dim.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

# Ollama generation model (must be present in `ollama list`)
LLM_MODEL = "qwen2.5:14b"
# Keep the model resident between queries so it isn't reloaded (Ollama unloads
# after 5min idle by default). Biggest repeat-query latency win.
OLLAMA_KEEP_ALIVE = "30m"
# Cap the context window. The model defaults to 16k; our prompt is well under 4k,
# so a smaller window shrinks the KV cache (less memory pressure, faster).
NUM_CTX = 8192
# Cap each excerpt's length in the prompt. Smaller prompt -> faster prompt-eval
# (time to first token). Signatures + key params live in the first ~1500 chars.
PROMPT_EXCERPT_CHARS = 1500

# Chunking
MAX_CHUNK_CHARS = 2400      # ~600 tokens. Hard cap before force-splitting.
MIN_CHUNK_CHARS = 80        # drop trivially tiny chunks
API_MAX_CHARS = 4000        # API docstrings (e.g. nn.Conv2d) run long; allow more

# Retrieval
TOP_K = 6                   # chunks fed to the LLM (after reranking)
# Chroma cosine "distance" = 1 - similarity. Used only as a fallback if the
# reranker is unavailable. On-topic ~0.17-0.26; off-topic ~0.40+.
MAX_DISTANCE = 0.35

# Reranking (cross-encoder). The bi-encoder (bge-small) is recall-oriented but
# ranks imprecisely; a cross-encoder scores (query, passage) jointly for precision.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small, fast, local
RERANK_CANDIDATES = 20      # how many vector hits to rerank (fewer = faster, ~same quality)
# sigmoid(logit) gate; below this -> "I don't know". Calibrated from score
# distributions: legitimate queries score >= ~0.97, clearly off-topic <= ~0.10,
# and adversarial lexical collisions (e.g. "divide two numbers" -> torch.div)
# land ~0.6-0.77. 0.80 rejects those while leaving a wide margin under real queries.
RERANK_MIN_SCORE = 0.80

# Hybrid retrieval: dense (vector) ∪ BM25 (lexical). BM25 rescues exact terms / API /
# class / file names / rare tokens that dense embeddings can miss. All local.
HYBRID_RETRIEVAL_ENABLED = True
DENSE_CANDIDATE_K = 30      # dense candidates pulled per query
BM25_CANDIDATE_K = 30       # BM25 candidates pulled per query
BM25_K1 = 1.5              # Okapi BM25 term-frequency saturation
BM25_B = 0.75             # Okapi BM25 length normalization

# Final ordering blends three normalized signals + boosts. The GATE still uses the raw
# cross-encoder score, and exact API-symbol matches stay pinned — so the blend only
# reorders survivors and can't regress the gate or Symbol@1. Cross-encoder dominates;
# dense keeps semantic ordering; BM25 rescues exact/rare-token matches.
# Tuned via the eval: BM25 is a *rescue* signal (small weight) so it recovers exact/rare
# tokens without overriding the semantic ordering that dense+cross-encoder establish.
# A heavier BM25 (0.20) regressed path-MRR by promoting lexically-similar but
# non-canonical pages (e.g. custom-request-and-route.md over first-steps.md).
RERANK_WEIGHT = 0.62        # weight on (normalized) cross-encoder score
DENSE_WEIGHT = 0.30         # weight on (normalized) dense/vector score
BM25_WEIGHT = 0.08          # weight on (normalized) BM25 score (rescue, not dominate)
PATH_BOOST = 0.10           # small bump when a query word matches the file name
SYMBOL_BOOST = 0.12         # bump an API chunk when the query names its function/class

# Answer modes. Simple = fast normal RAG (default path). Thinking = deterministic
# multi-aspect retrieval for complex tasks (still ONE generation call, no LLM judge).
# Auto picks between them by deterministic signals. Bounded so it can't loop.
THINKING_TOP_K = 8          # sources fed to the LLM in thinking mode
MAX_PLANNING_STEPS = 6
MAX_RETRIEVAL_ROUNDS = 2    # initial pass + at most one targeted "fill gaps" pass
MAX_TOTAL_TOOL_CALLS = 8
TRACES_LOG = ROOT / "logs" / "traces.jsonl"
