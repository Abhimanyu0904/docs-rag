"""Refresh the docs index from the latest local+remote git state (no GitHub API).

    venv/bin/python -m scripts.refresh                # full re-index of changed repos
    venv/bin/python -m scripts.refresh --incremental  # only re-index changed files
    venv/bin/python -m scripts.refresh --no-pull       # index current HEAD, don't touch git

Safety: never discards local changes. If the working tree is dirty, the repo is
left untouched and a warning is printed.

Default (full) is the reliable path: it deletes the library's chunks and rebuilds
them, so every citation is pinned to the NEW commit. Incremental is faster but
unchanged files keep their previous (still-valid) commit pin — see docs/upgrade_log.md.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import ROOT
from indexer import git
from indexer.discovery import is_doc_file
from indexer.update_status import load_repos
from indexer.repo_metadata import extract_repo_metadata
from rag.store import Store
from indexer.repo_store import get as get_repo_meta, upsert as save_repo_meta
from scripts.index_repo import (index_repo, build_file_chunks,
                                build_metadata_chunk, embed_and_upsert)


def _update_local_repo(repo_root: Path, remote: str, branch: str) -> tuple[bool, str]:
    """Fetch + fast-forward the working tree to remote/branch. (ok, message)."""
    ok, msg = git.fetch(repo_root, remote, branch)
    if not ok:
        return False, f"git fetch failed: {msg}"
    ok, msg = git.checkout(repo_root, branch)
    if not ok:
        return False, f"git checkout {branch} failed: {msg}"
    ok, msg = git.pull_ff_only(repo_root, remote, branch)
    if not ok:
        return False, (f"git pull --ff-only failed (not a fast-forward). "
                       f"Resolve manually.\n{msg}")
    return True, msg


def _incremental_reindex(repo_cfg, defaults, store, repo_root,
                         old_commit, new_commit, branch, indexed_at) -> bool:
    """Re-index only changed doc files. Returns True if it ran, False to fall back."""
    library = repo_cfg["library"]
    doc_paths = repo_cfg.get("doc_paths")
    changes = git.diff_doc_files(repo_root, old_commit, new_commit, doc_paths)
    doc_changes = [c for c in changes
                   if is_doc_file(c["path"], repo_cfg, defaults)
                   or (c["old_path"] and is_doc_file(c["old_path"], repo_cfg, defaults))]

    print(f"[{library}] incremental: {len(doc_changes)} changed doc file(s)")
    new_chunks = []
    for c in doc_changes:
        st, path, old_path = c["status"], c["path"], c["old_path"]
        if st == "D":
            store.delete_by_file(library, path)
            print(f"  D  {path}")
        elif st == "R":
            store.delete_by_file(library, old_path)
            if is_doc_file(path, repo_cfg, defaults):
                new_chunks += build_file_chunks(repo_cfg, repo_root, path,
                                                new_commit, branch, indexed_at)
            print(f"  R  {old_path} -> {path}")
        else:  # A or M
            store.delete_by_file(library, path)
            new_chunks += build_file_chunks(repo_cfg, repo_root, path,
                                            new_commit, branch, indexed_at)
            print(f"  {st}  {path}")

    # Always refresh repo metadata + its chunk so they point at the new commit.
    repo_meta = extract_repo_metadata(repo_cfg, repo_root)
    save_repo_meta(library, repo_meta)
    store.delete_by_file(library, "__repo_metadata__")
    new_chunks.append(build_metadata_chunk(repo_cfg, repo_meta,
                                           new_commit, branch, indexed_at))

    if new_chunks:
        print(f"[{library}] embedding {len(new_chunks)} new/updated chunk(s)...")
        embed_and_upsert(store, new_chunks)
    # Docs changed -> rebuild the BM25 index for this library.
    from rag.bm25 import rebuild_library_bm25
    rebuild_library_bm25(library, store)
    return True


def refresh_repo(repo_cfg, defaults, store, incremental=False, no_pull=False) -> None:
    library = repo_cfg["library"]
    repo_root = (ROOT / repo_cfg["local_path"]).resolve()
    remote = repo_cfg.get("remote", "origin")
    print(f"=== {library} ({repo_cfg['local_path']}) ===")

    if not repo_root.exists():
        print(f"Local repo not found at {repo_root}. Skipping.\n")
        return

    branch = repo_cfg.get("branch") or git.current_branch(repo_root)
    old_indexed = (get_repo_meta(library) or {}).get("commit")

    # --- update the working tree (safe) ---
    if not no_pull:
        if git.is_dirty(repo_root):
            print("Working tree has uncommitted changes. "
                  "Refusing to update automatically.")
            print(f"Suggest: cd {repo_cfg['local_path']} && git status\n")
            return
        ok, msg = _update_local_repo(repo_root, remote, branch)
        if not ok:
            print(msg + "\n")
            return

    new_head = git.commit_hash(repo_root)
    print(f"Indexed commit: {old_indexed}")
    print(f"Local HEAD now: {new_head}")

    # --- decide what to do ---
    if old_indexed == new_head and store.count_library(library) > 0:
        print("Already up to date. Index matches current commit.\n")
        return

    indexed_at = datetime.now(timezone.utc).isoformat()
    if incremental and old_indexed and old_indexed != new_head:
        _incremental_reindex(repo_cfg, defaults, store, repo_root,
                             old_indexed, new_head, branch, indexed_at)
        print(f"[{library}] incremental refresh complete. "
              f"Library chunks: {store.count_library(library)}\n")
    else:
        # Full re-index (default / fallback): delete then rebuild.
        if incremental and not old_indexed:
            print("No previous indexed commit; doing a full re-index.")
        print(f"[{library}] full re-index...")
        store.delete_by_library(library)
        index_repo(repo_cfg, defaults, store)
        print(f"[{library}] full refresh complete. "
              f"Library chunks: {store.count_library(library)}\n")


def main():
    args = set(sys.argv[1:])
    incremental = "--incremental" in args
    no_pull = "--no-pull" in args
    repos, defaults = load_repos()
    store = Store()
    for repo_cfg in repos:
        refresh_repo(repo_cfg, defaults, store,
                     incremental=incremental, no_pull=no_pull)
    print(f"Collection size: {store.count()}")


if __name__ == "__main__":
    main()
