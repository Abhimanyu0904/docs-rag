# Docs RAG — local, citation-first

A fully **local** RAG assistant over library documentation, sourced from each
library's GitHub repo. It indexes **PyTorch, FastAPI, and PEFT** docs from local
clones and answers questions with commit-pinned GitHub citations — plus a
deterministic **dependency-troubleshooting** layer: which release introduced an
API, what a given version requires, and whether your installed environment
satisfies it. All local, no API keys.

No API keys required:
- **Embeddings:** `BAAI/bge-small-en-v1.5` via sentence-transformers (local)
- **Retrieval:** hybrid — dense (Chroma) ∪ BM25 (local lexical) candidate pool
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) — gates off-topic results; ordering blends cross-encoder + dense + BM25 scores so a strong #1 isn't buried
- **Vector DB:** Chroma, embedded on disk (`.chroma/`, no Docker)
- **LLM:** Ollama (`qwen2.5:14b`) for grounded generation

## Setup

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
# Ollama must be running with the model pulled:
ollama pull qwen2.5:14b
```

The PyTorch repo must be cloned at `./pytorch` (already done).

If Ollama isn't running, the deterministic routes (metadata, version, dependency,
environment, compat, missing-module) still work, and doc questions degrade
gracefully: you get a clear "start Ollama" message plus the retrieved sources
instead of an error.

## Index

```bash
venv/bin/python -m scripts.index_repo
```

Reads `configs/repos.yaml`, discovers `.md`/`.rst` under `docs/source`,
cleans MyST/rST, chunks by heading, embeds, and stores in Chroma. Each chunk
carries: library, repo, branch, commit hash, file path, heading path, and a
pinned GitHub URL.

## Ask

CLI:
```bash
venv/bin/python -m scripts.ask "what is the correct way to save and load a pytorch model?"
```

API:
```bash
venv/bin/uvicorn app.api:app --reload
# POST /ask {"question": "..."}   GET /health
```

## Metadata / version awareness

The assistant answers repo and environment questions deterministically (no LLM,
no vector guess) by reading `.metadata/repos.json` and the installed package:

```bash
venv/bin/python -m scripts.check_metadata
venv/bin/python -m scripts.ask "what commit are the pytorch docs indexed from?"
venv/bin/python -m scripts.ask "what version of pytorch is this indexed repo?"
venv/bin/python -m scripts.ask "what is the current pytorch version i am using?"
```

It distinguishes three things: the **indexed repo** version (Git clone at
`./pytorch`), the **installed package** version (`torch` in this venv), and the
**latest public release** (not fetched — local only).

## Dependency troubleshooting

The biggest use case: the version/compatibility questions that LLMs guess at.
These are answered **deterministically** from the cloned repos' git history and
packaging files — no LLM, no hallucinated version numbers — and routed
automatically (no flag needed), so the web UI and CLI answer them the same way.

**1. Which release introduced an API?** (`rag/version_archaeology.py`) — binary-
searches the repo's stable release tags for the absent→present transition of a
symbol, detecting it from the module's own `def`/`class`/`__all__` rather than
docs, so it's accurate across libraries. Ambiguous short names return "not found"
instead of a wrong guess.

```bash
venv/bin/python -m scripts.which_version torch.compile     # → introduced in v2.0.0
venv/bin/python -m scripts.which_version peft LoraConfig
venv/bin/python -m scripts.ask "which version of pytorch added torch.compile?"
```

**2. What does a version require?** (`rag/dependency_info.py`) — reads declared
runtime dependencies from `pyproject.toml` (`[project].dependencies`) or
`setup.py` (`install_requires`) at the matching release tag via `git show`.

```bash
venv/bin/python -m scripts.deps peft                 # all runtime deps at latest
venv/bin/python -m scripts.deps peft torch 0.10      # does peft 0.10 need torch? which?
venv/bin/python -m scripts.ask "does fastapi depend on pydantic?"
```

**3. Will it work in *my* environment?** — compares a library's requirements at a
version against what's actually installed here (`importlib.metadata` + `packaging`
for correct specifier evaluation), reporting exactly what's missing or out of
range.

```bash
venv/bin/python -m scripts.check_env peft
# → "not fully compatible (8/10): accelerate not installed (needs accelerate>=0.21.0)"
venv/bin/python -m scripts.ask "is my environment compatible with peft?"
```

**4. Which version should I use?** — the "go through the versions and pick one"
answer: scans the library's releases (newest first) and returns the newest one
whose declared requirement on a dependency accepts a given version (defaulting to
what's installed).

```bash
venv/bin/python -m scripts.deps compat peft torch        # newest peft for my torch
venv/bin/python -m scripts.deps compat peft torch 1.10   # ...for torch 1.10
venv/bin/python -m scripts.ask "which version of peft works with torch 2.5?"
```

**Paste the error.** Tracebacks route straight to the right lookup:

```bash
venv/bin/python -m scripts.ask "AttributeError: module 'torch' has no attribute 'compile'"
# → torch.compile first appears in pytorch v2.0.0 …
venv/bin/python -m scripts.ask "ModuleNotFoundError: No module named 'accelerate'"
# → accelerate is a runtime dependency of peft; pip install 'accelerate>=0.21.0'
```

Version/dependency data stays current: `scripts.refresh` now also fetches git
tags, and `scripts.fetch_tags` deepens a shallow clone's tag history on demand.

## Evaluating quality

A golden set (`tests/eval_questions.yaml`) + runner measure the system so changes
can be compared instead of eyeballed:

```bash
venv/bin/python -m scripts.evaluate                   # fast: retrieval, gate, metadata, latency
venv/bin/python -m scripts.evaluate --answers          # + generate & grade RAG answers
venv/bin/python -m scripts.evaluate --answers --judge   # + LLM faithfulness judge
venv/bin/python -m scripts.evaluate --answers --baseline  # + bare-LLM comparison
```

Metrics: Retrieval Hit@k, Symbol@1 (API), gate accuracy (off-topic refusals), mode
routing, answer-contains, faithfulness, freshness, and latency. Results are written
to `tests/eval_results.json`. Run it before/after any retrieval or chunking change.

## Adding & refreshing libraries from the UI

Open **⚙ Manage libraries** in the web UI:

- **Add a library** — type a name (`langchain`, `peft`), an `owner/repo`, or a GitHub URL
  (several at once, space/comma-separated). It clones the repo into `repos/<library>/`,
  auto-detects the docs folder, adds it to `configs/repos.yaml`, and indexes it — live,
  with a progress log. No code or config editing needed.
- **Refresh** — each library shows whether it's up to date or behind GitHub; the Refresh
  button pulls the latest and re-indexes. It's **disabled when already up to date**. This
  is on top of the daily cron (`scripts/daily_refresh.sh`), which covers every library.

(If a name isn't recognised, paste the GitHub URL instead. Auto-detected `display`/`package`
fields in repos.yaml can be tweaked by hand.)

## Multiple libraries

The system indexes any number of GitHub-hosted doc sets, configured in
`configs/repos.yaml`. Currently **PyTorch**, **FastAPI**, and **PEFT**. A query routes to the
right library by aliases (and stays isolated to it); a query that names none searches
all of them. Adding a library is config-only:

```bash
git clone --depth 1 https://github.com/OWNER/REPO.git ./REPO
# add an entry to configs/repos.yaml: library, repo, local_path, doc_paths,
#   aliases, package, display, symbol_prefixes
venv/bin/python -m scripts.index_repo   # indexes repos not already in the collection
```

Each library declares its own `aliases` (for detection), `package` (for installed-
version checks), `display` name, and `symbol_prefixes` (for API-symbol lookup, e.g.
`torch.`). Nothing in the pipeline is hardcoded to a specific library.

## API reference coverage

PyTorch's API docs (signatures + docstrings of `torch.save`, `nn.Conv2d`, …) are
generated from Sphinx autodoc directives, not written as prose. `indexer/api_docs.py`
parses those directives and resolves each symbol against the installed `torch` package
to index the real signature + docstring as `source_type="api"` chunks. Asking about a
specific symbol pins it to the top (exact-symbol boost):

```bash
venv/bin/python -m scripts.ask "what are the parameters of torch.save?"
venv/bin/python -m scripts.ask "what arguments does nn.Conv2d take?"
```

Note: introspection reads the *installed* package version; citations point to the
commit-pinned repo doc page. If a package isn't installed, its symbols are skipped.

## Web UI

A dependency-free single-page UI is served by the API itself:

```bash
venv/bin/uvicorn app.api:app --port 8000     # then open http://localhost:8000/
# if port 8000 is busy: --port 8011
```

It streams answers token-by-token, shows a mode badge (rag / metadata / version /
dependency / environment / compat / missing-module) and the detected
libraries, renders clickable **commit- and line-pinned** GitHub citations, and has a
library filter (All / per-library) plus example chips. Shareable deep links:
`http://localhost:8000/?q=how%20do%20I%20save%20a%20model&lib=pytorch` auto-runs the query.

## Tests

```bash
venv/bin/python -m pytest tests/ -q        # fast unit tests (~6s, no LLM/models)
```

Covers the pure logic (parsing, chunking, line tracking, autodoc extraction, library
routing, git diffing) plus the eval system (metrics, schema, report, comparison).

## Evaluation

A layered, local-first eval system measures the **whole pipeline** — routing, library
detection, retrieval, reranking, citations, grounding, answer quality, and latency —
with deterministic/heuristic checks (no paid APIs).

```bash
# fast: router + retrieval + rerank + citation metrics, NO Ollama, no server
venv/bin/python -m scripts.run_evals --dataset evals/golden.jsonl --no-generate

# quick: + deterministic metadata answers (still no LLM generation)
venv/bin/python -m scripts.run_evals --dataset evals/golden.jsonl --quick

# full: + local LLM generation for RAG answers (slow on a 14B; needs Ollama)
venv/bin/python -m scripts.run_evals --dataset evals/golden.jsonl

# compare a run against the saved baseline and fail on regression
venv/bin/python -m scripts.compare_eval_runs \
  --current reports/evals/latest.json --baseline reports/evals/baseline.json --fail-on-regression
```

- **Dataset:** golden cases live in `evals/golden.jsonl` (one JSON object per line).
- **Reports:** written to `reports/evals/latest.{json,md}` and a timestamped copy in
  `reports/evals/runs/`. The `.md` is Obsidian-friendly (summary, metrics, latency,
  thresholds, failed cases, per-case table, recommendations).
- **Metrics:** Hit@k / MRR / Recall@k (retrieval), Symbol@1 + pre/post-rerank MRR and a
  per-case **rerank effect** (helped/hurt/same), router-intent & library-detection
  accuracy, citation validity, required/forbidden terms, code-block presence, keyword
  grounding, and per-stage latency.
- **Thresholds (MVP):** router intent ≥ 95%, citation validity = 100%, Hit@k ≥ 80%,
  forbidden terms clean, required terms ≥ 80%. Metrics with no applicable cases (e.g.
  citations under `--no-generate`) read as `n/a`, not a failure.
- **Add a case:** append a line to `evals/golden.jsonl` with at least `id`, `question`,
  and the expectations you want checked (`expected_paths_any`, `expected_symbols_any`,
  `required_answer_terms`, `requires_code`, `requires_citation`, `expected_intent`, …).
- **Baseline:** save one with `--baseline-name baseline`; `compare_eval_runs` flags drops
  in pass rate, Hit@k, MRR, citation validity, latency, and any newly-failing cases.

## Latency

The server **pre-warms** the embedder, reranker, and LLM on startup (background thread),
so the first query isn't hit with the ~30-40s model load — give it ~80s after boot. The
LLM is kept resident (`keep_alive`) so repeat queries don't reload it. Each answer shows
**time-to-first-token** and **total** time, and every query is appended to
`logs/queries.log` (one JSON line: ts, question, mode, libraries, ttft_ms, total_ms).

The dominant cost is local 14B generation (~20-26s warm). For a big speedup, switch
`LLM_MODEL` in `configs/settings.py` to a smaller model (e.g. `qwen2.5:7b`) or use a GPU.

## Streaming answers

The CLI streams tokens as they generate (use `--no-stream` to wait for the full
answer). The API exposes both blocking and streaming endpoints:

```bash
venv/bin/python -m scripts.ask "how do I save and load a pytorch model?"
curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \
     -d '{"question":"what does torch.save do?"}'   # Server-Sent Events
```

Citations are **line-level**: each source URL deep-links to the line where the cited
section/symbol begins (`…/blob/<commit>/file.md#L123`).

## Automatic daily refresh

A cron job refreshes the index daily at 03:30 via `scripts/daily_refresh.sh`
(logs to `logs/refresh.log`). Re-install or change the schedule by editing `crontab -e`
(entry marked `# docs-rag-daily-refresh`). On macOS, cron is skipped while the machine
is asleep — a launchd agent is the alternative if you need wake-from-sleep runs.

## Keeping docs up to date

The index is built from the local `./pytorch` clone. Two commands keep it in sync
with the GitHub branch (configured in `configs/repos.yaml`). Everything is local
git — no GitHub API, no keys.

**Check status** (read-only; runs `git fetch`):
```bash
venv/bin/python -m scripts.check_updates
```
Reports the indexed commit, local HEAD, and remote HEAD, and whether the index is
**stale**. "Stale" = the indexed commit differs from local HEAD, **or** local HEAD is
behind the remote branch. You can also just ask:
```bash
venv/bin/python -m scripts.ask "are my pytorch docs up to date?"
```

**Refresh**:
```bash
venv/bin/python -m scripts.refresh                 # default: full re-index if behind
venv/bin/python -m scripts.refresh --incremental    # only re-index changed files
venv/bin/python -m scripts.refresh --no-pull        # index current HEAD, don't touch git
```
Refresh does `git fetch` → `checkout` → `pull --ff-only`, then updates Chroma and
`.metadata/repos.json`.

- **Dirty working tree:** refresh refuses to touch a repo with uncommitted changes
  ("Refusing to update automatically") — your local edits are never discarded.
- **Citations stay commit-pinned:** a full refresh re-pins every chunk's
  `blob/<commit>/<file>` URL to the new commit. (Incremental re-pins changed files;
  unchanged files keep their previous, still-valid pin — use full for uniform pins.)
- **No duplicates:** chunk IDs are deterministic and refresh deletes before re-inserting.

## Answer modes (Auto / Simple / Thinking)

Every query can run in one of three modes (UI dropdown, or `"mode"` in the API; default
**auto**). The local indexed docs stay the source of truth in all modes.

- **Simple** — the fast normal RAG path (symbol + dense + BM25 → rerank → one grounded
  generation). No planning, no extra LLM calls. Best for single-concept / single-symbol
  questions ("What does `torch.save` do?").
- **Thinking** — a deeper, *deterministic* path for complex tasks (comparisons,
  multi-step how-tos, multi-library, debug). It classifies the task, makes a small
  structured **plan** (aspects), retrieves evidence **per aspect** using the existing
  primitives, merges/dedupes, reranks, runs a cheap heuristic **coverage** check (one
  targeted fill pass if an aspect is uncovered), then does a **single** grounded
  generation. No LLM judge, no verification calls, bounded tool budget — so it's slower
  (more retrieval) but not an unbounded agent.
- **Auto** — picks Simple or Thinking from deterministic signals (compare/vs, multi-step
  verbs, multiple libraries/symbols, debug, freshness). No LLM classifier.

Responses include `mode_requested`, `mode_used`, and `task_type`; the streaming `meta`
event carries them too, and the UI shows "Mode used: …". When a deterministic route
(metadata/version/dependency/…) answers directly, `mode_used` is reported as
`deterministic` — neither Simple nor Thinking generation runs. Structured execution **traces**
(plan, tool calls, candidate counts, coverage, selected sources, timings — *not* hidden
reasoning) are appended to `logs/traces.jsonl`. Mode routing is covered by
`evals/mode_routing.jsonl` (`tests/test_modes.py`).

```bash
curl -s -X POST localhost:8011/ask -H 'Content-Type: application/json' \
  -d '{"question":"Compare torch.save and torch.load.","mode":"auto"}'
```

## Conversation memory

Follow-up questions keep context. Ask "How do I move a tensor to the GPU?" then
"what about loading it from a checkpoint?" — the assistant resolves "it" from the prior
turn while **documentation stays the only factual source** (memory never becomes a
citation).

- **Local storage:** conversations live in `.memory/conversations.sqlite3` (stdlib
  SQLite, gitignored). Chroma still holds the docs/embeddings — memory is a separate
  relational store of conversations / messages / source *references* (never copied doc
  text).
- **How it helps:** on a follow-up, a deterministic (no-LLM) rewriter prepends the prior
  topic to the question and uses that **only** for routing/retrieval/rerank; the answer
  still responds to your original wording, and the prompt keeps conversation context in a
  separate, non-citable block.
- **New chat:** click **＋ New chat** (clears the local `conversation_id`). The UI shows
  "💬 Conversation saved locally"; when a follow-up is rewritten it shows how it was
  interpreted.
- **Inspect / delete:** `sqlite3 .memory/conversations.sqlite3 'SELECT * FROM messages;'`,
  or via the API: `GET /conversations`, `GET /conversations/{id}`,
  `DELETE /conversations/{id}`.
- **Privacy:** everything is local; no network. Deletion cascades to messages and
  sources. We store source references/URLs, not full document text, and never
  intentionally store secrets. To disable memory, just don't send a `conversation_id`
  (each query then starts fresh).
- **Migration path:** all access goes through a `ConversationStore` interface
  (`rag/conversation_store.py`); a `PostgresConversationStore` can drop in later with no app
  changes.

## Hybrid retrieval (dense + BM25)

Retrieval combines two local signals:
- **Dense** (Chroma / bge-small) — semantic similarity.
- **BM25** (`rag/bm25.py`, pure stdlib Okapi BM25) — lexical match, so exact terms,
  API/class names, file names, and rare tokens are recoverable.

The candidate pool is `dense_top_k ∪ bm25_top_k`; the reranker then orders by a blend of
normalized cross-encoder + dense + BM25 scores (cross-encoder dominates; BM25 is a small
*rescue* weight so it can't bury semantically-better pages). Exact API-symbol matches stay
pinned, and the off-topic gate still uses the raw cross-encoder score.

BM25 indexes live at `.indexes/bm25/<library>.json` (compact JSON) and are rebuilt
automatically whenever a library is indexed, refreshed, or added via the UI. The eval's
*Hybrid retrieval* report section shows how many candidates came from dense / BM25 / both,
and whether each expected path was found by dense, BM25, or both.

## How it works

```
configs/repos.yaml
        │
  scripts/index_repo.py
        │  indexer/ → parse and chunk → rag/embedder.py → Chroma + BM25
        ▼
   .chroma/ (vectors + metadata)   .indexes/bm25/<library>.json (lexical)
        ▲
        │  rag/retrieval.py  (detect lib → dense ∪ BM25 candidates → rerank → gate)
        │  rag/generation.py (grounded prompt → Ollama → answer + citations)
   scripts/ask.py  /  app/api.py
```

## Project layout

The implementation is intentionally grouped into two main code areas:

| Path | Role |
|------|------|
| `configs/repos.yaml` | which repos/paths to index |
| `configs/settings.py` | models, chunk sizes, thresholds |
| `indexer/` | Git state, discovery, parsing, chunking, API docs, refresh metadata |
| `rag/` | embeddings, Chroma/BM25 search, reranking, generation, metadata answers, memory |
| `evals/` | golden datasets, metrics, runner, reports, baseline comparison |
| `app/api.py` | FastAPI endpoints |
| `pipeline.py` | shared question-answering orchestration |
| `scripts/` | thin command-line entry points |
| `tests/` | behavior-focused tests |

### Where to start reading

For the shortest code tour, read these files in order:

1. `pipeline.py` — decides metadata versus RAG.
2. `rag/retrieval.py` — builds dense + BM25 + exact-symbol candidates.
3. `rag/generation.py` — creates grounded Ollama answers.
4. `scripts/index_repo.py` — coordinates repository indexing.
5. `indexer/parsing.py` and `indexer/chunking.py` — turn documentation into chunks.
6. `app/api.py` — HTTP, streaming, conversations, and background tasks.

## Tuning knobs (`configs/settings.py`)

- `MAX_CHUNK_CHARS` — chunk size (~2400 chars ≈ 600 tokens)
- `TOP_K` — chunks fed to the LLM
- `MAX_DISTANCE` — cosine-distance gate; lower = stricter "I don't know"
- `LLM_MODEL` / `EMBED_MODEL` — swap models
