"""Report whether the indexed docs are up to date with the local repo and remote.

    venv/bin/python -m scripts.check_updates

Runs `git fetch` per repo (network, but no GitHub API). Never modifies anything.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indexer.update_status import load_repos, repo_status


def _yn(b) -> str:
    return "yes" if b else "no"


def print_status(s: dict) -> None:
    print(f"Library: {s['library']}")
    print(f"Repo path: {s['repo_path']}")
    print(f"Configured branch: {s['branch']}")
    print()

    if not s["repo_exists"]:
        print(f"Local repo not found. {s.get('suggested_action')}")
        print("-" * 60)
        return

    if not s["has_index"]:
        print("No indexed metadata found in .metadata/repos.json.")
        print(f"Local HEAD:  {s['local_head']}")
        print(f"Remote HEAD: {s['remote_head']}")
        print()
        print("Suggested action:")
        print(s["suggested_action"])
        print("-" * 60)
        return

    print(f"Indexed commit: {s['indexed_commit']}")
    print(f"Local HEAD:     {s['local_head']}")
    print(f"Remote HEAD:    {s['remote_head'] or '(unavailable — fetch failed/offline)'}")
    print()
    print(f"Indexed version.txt:       {s['indexed_version_txt']}")
    print(f"Current local version.txt: {s['current_version_txt']}")
    print()
    print(f"Index matches local repo: {_yn(s['index_matches_local'])}")
    print(f"Local repo behind remote: {_yn(s['local_behind_remote'])}")
    print(f"Index stale: {_yn(s['index_stale'])}")
    if s["dirty"]:
        print("Working tree: DIRTY (uncommitted changes present)")
    print()
    print("Suggested action:")
    print(s["suggested_action"])
    print("-" * 60)


def main():
    repos, _ = load_repos()
    for repo_cfg in repos:
        print_status(repo_status(repo_cfg, do_fetch=True))


if __name__ == "__main__":
    main()
