"""Shared 'is the index up to date?' logic (local git only, no GitHub API).

Used by scripts/check_updates.py and by deterministic metadata freshness answers.
Comparisons:
  indexed_commit vs local HEAD   -> index stale relative to local repo
  local HEAD     vs remote HEAD  -> local repo behind remote
Fully up to date means indexed == local == remote.
"""
from pathlib import Path

import yaml

from configs.settings import REPOS_YAML, ROOT
from indexer import git
from indexer.repo_store import get as get_repo_meta

REFRESH_CMD = "venv/bin/python -m scripts.refresh"
INDEX_CMD = "venv/bin/python -m scripts.index_repo"


def load_repos() -> tuple[list[dict], dict]:
    cfg = yaml.safe_load(REPOS_YAML.read_text())
    return cfg["repos"], cfg.get("defaults", {})


def find_repo(library: str) -> tuple[dict | None, dict]:
    repos, defaults = load_repos()
    for r in repos:
        if r["library"] == library:
            return r, defaults
    return None, defaults


def read_version_txt(repo_root: Path) -> str | None:
    f = repo_root / "version.txt"
    if f.exists():
        try:
            return f.read_text(encoding="utf-8").strip()
        except Exception:
            return None
    return None


def repo_status(repo_cfg: dict, do_fetch: bool = True) -> dict:
    """Compute index/local/remote status for one configured repo."""
    library = repo_cfg["library"]
    repo_root = (ROOT / repo_cfg["local_path"]).resolve()
    remote = repo_cfg.get("remote", "origin")

    indexed = get_repo_meta(library) or {}
    indexed_commit = indexed.get("commit")

    status = {
        "library": library,
        "repo": repo_cfg.get("repo"),
        "repo_path": repo_cfg["local_path"],
        "branch": None,
        "indexed_commit": indexed_commit,
        "indexed_version_txt": indexed.get("version_txt"),
        "indexed_at": indexed.get("indexed_at"),
        "local_head": None,
        "remote_head": None,
        "current_version_txt": None,
        "has_index": bool(indexed_commit),
        "repo_exists": repo_root.exists(),
        "dirty": False,
        "fetch_ok": None,
        "fetch_msg": "",
    }

    if not repo_root.exists():
        status["suggested_action"] = f"Clone the repo to {repo_root} first."
        return status

    branch = repo_cfg.get("branch") or git.current_branch(repo_root)
    status["branch"] = branch
    status["local_head"] = git.commit_hash(repo_root)
    status["current_version_txt"] = read_version_txt(repo_root)
    status["dirty"] = git.is_dirty(repo_root)

    if do_fetch:
        ok, msg = git.fetch(repo_root, remote, branch)
        status["fetch_ok"], status["fetch_msg"] = ok, msg
    status["remote_head"] = git.remote_commit(repo_root, remote, branch)

    # Derived flags.
    index_matches_local = (status["has_index"]
                           and status["indexed_commit"] == status["local_head"])
    local_behind_remote = (bool(status["remote_head"])
                           and status["local_head"] != status["remote_head"])
    status["index_matches_local"] = index_matches_local
    status["local_behind_remote"] = local_behind_remote
    status["index_stale"] = (not status["has_index"]
                             or not index_matches_local
                             or local_behind_remote)

    if not status["has_index"]:
        status["suggested_action"] = f"No index yet. Run: {INDEX_CMD}"
    elif status["index_stale"]:
        status["suggested_action"] = f"Run: {REFRESH_CMD}"
    else:
        status["suggested_action"] = "Up to date. No action needed."
    return status
