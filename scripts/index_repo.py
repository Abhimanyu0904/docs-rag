"""Index documentation from configured repos into Chroma.

Reads from already-cloned local repos. Run from project root:
    venv/bin/python -m scripts.index_repo

The per-file / per-repo helpers here are reused by scripts/refresh.py so that
refreshing produces byte-for-byte the same chunks as a fresh index.
"""
import sys
import uuid
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import yaml

# allow running as a module from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import (REPOS_YAML, MAX_CHUNK_CHARS, MIN_CHUNK_CHARS,
                              API_MAX_CHARS, ROOT)
from indexer.git import commit_hash, current_branch
from indexer.discovery import discover
from indexer.parsing import parse_file
from indexer.chunking import chunk_sections
from indexer.api_docs import extract_api_chunks
from indexer.repo_metadata import extract_repo_metadata, metadata_text, github_url
from rag.embedder import embed
from rag.store import Store
from indexer.repo_store import upsert as save_repo_meta

METADATA_FILE_PATH = "__repo_metadata__"


def chunk_id(repo: str, file_path: str, idx: int) -> str:
    raw = f"{repo}:{file_path}:{idx}"
    return uuid.UUID(hashlib.md5(raw.encode()).hexdigest()).hex


def build_file_chunks(repo_cfg: dict, repo_root: Path, rel: str,
                      commit: str, branch: str, indexed_at: str) -> list[dict]:
    """Parse + chunk one doc file. Citations are pinned to `commit`."""
    library, repo = repo_cfg["library"], repo_cfg["repo"]
    ext = Path(rel).suffix.lower()
    text = (repo_root / rel).read_text(encoding="utf-8", errors="ignore")
    title = Path(rel).stem.replace("_", " ").replace(".", " ")
    sections = parse_file(text, ext, title_fallback=title)
    base_meta = {
        "library": library,
        "repo": repo,
        "branch": branch,
        "commit_hash": commit,
        "file_path": rel,
        "indexed_at": indexed_at,
        "source_type": "doc",
    }
    chunks = chunk_sections(sections, base_meta, MAX_CHUNK_CHARS, MIN_CHUNK_CHARS)
    for i, c in enumerate(chunks):
        c["chunk_id"] = chunk_id(repo, rel, i)

    # Real API reference (signatures + docstrings) from autodoc directives.
    api_chunks = extract_api_chunks(text, ext, base_meta, API_MAX_CHARS)
    for c in api_chunks:
        c["chunk_id"] = chunk_id(repo, rel, f"api:{c['symbol']}")

    # Line-level citations: pin each chunk's URL to its source line where known.
    all_chunks = chunks + api_chunks
    for c in all_chunks:
        c["github_url"] = github_url(repo, commit, rel, c.get("start_line"))
    return all_chunks


def build_metadata_chunk(repo_cfg: dict, repo_meta: dict,
                         commit: str, branch: str, indexed_at: str) -> dict:
    """One retrievable chunk describing the repo (helps normal RAG too)."""
    library, repo = repo_cfg["library"], repo_cfg["repo"]
    return {
        "library": library,
        "repo": repo,
        "branch": branch,
        "commit_hash": commit,
        "file_path": METADATA_FILE_PATH,
        "heading_path": "Repository metadata",
        "github_url": repo_meta["repo_url"],
        "indexed_at": indexed_at,
        "source_type": "repo_metadata",
        "chunk_type": "metadata",
        "text": metadata_text(repo_meta),
        "chunk_id": chunk_id(repo, METADATA_FILE_PATH, 0),
    }


def embed_and_upsert(store: Store, chunks: list[dict], batch: int = 128,
                     verbose: bool = True) -> int:
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vecs = embed([c["text"] for c in part])
        store.upsert(part, vecs)
        if verbose:
            print(f"  upserted {min(i + batch, len(chunks))}/{len(chunks)}")
    return len(chunks)


def index_repo(repo_cfg: dict, defaults: dict, store: Store) -> int:
    library = repo_cfg["library"]
    repo_root = (ROOT / repo_cfg["local_path"]).resolve()
    if not repo_root.exists():
        raise SystemExit(f"Local path not found: {repo_root}")

    commit = commit_hash(repo_root)
    branch = repo_cfg.get("branch", current_branch(repo_root))
    indexed_at = datetime.now(timezone.utc).isoformat()

    # Repo-level metadata: persist to JSON store for deterministic lookups.
    repo_meta = extract_repo_metadata(repo_cfg, repo_root)
    save_repo_meta(library, repo_meta)
    print(f"[{library}] metadata -> .metadata/repos.json "
          f"(version.txt={repo_meta.get('version_txt')}, "
          f"tag={repo_meta.get('nearest_tag')})")

    files = discover(repo_root, repo_cfg, defaults)
    print(f"[{library}] {len(files)} doc files @ {commit[:8]} ({branch})")

    all_chunks: list[dict] = []
    for rel in files:
        all_chunks.extend(
            build_file_chunks(repo_cfg, repo_root, rel, commit, branch, indexed_at))
    all_chunks.append(
        build_metadata_chunk(repo_cfg, repo_meta, commit, branch, indexed_at))

    print(f"[{library}] {len(all_chunks)} chunks -> embedding...")
    embed_and_upsert(store, all_chunks)

    # Rebuild the BM25 lexical index for this library from the freshly indexed chunks.
    from rag.bm25 import rebuild_library_bm25
    n = rebuild_library_bm25(library, store)
    print(f"[{library}] BM25 index rebuilt ({n} chunks)")
    return len(all_chunks)


def main():
    cfg = yaml.safe_load(REPOS_YAML.read_text())
    defaults = cfg["defaults"]
    store = Store()
    total = 0
    for repo_cfg in cfg["repos"]:
        total += index_repo(repo_cfg, defaults, store)
    print(f"\nDone. {total} chunks indexed. Collection size: {store.count()}")


if __name__ == "__main__":
    main()
