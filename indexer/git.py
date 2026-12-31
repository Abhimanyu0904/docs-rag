"""Local git helpers (no GitHub API). Used for reading state and refreshing.

All update operations are safe: we never discard local changes. Callers must
check is_dirty() before updating a working tree.
"""
import re
import subprocess
from pathlib import Path


def _run(repo_dir, args: list[str]) -> tuple[str | None, bool]:
    """Run a git command; return (stdout, ok). Never raises."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), *args],
            stderr=subprocess.STDOUT,
        ).decode().strip()
        return out, True
    except subprocess.CalledProcessError as e:
        return e.output.decode().strip() if e.output else None, False
    except Exception as e:
        return str(e), False


def commit_hash(repo_dir: str | Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"]
    ).decode().strip()


def current_branch(repo_dir: str | Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"]
    ).decode().strip()


# --- refresh helpers ---------------------------------------------------------

def is_dirty(repo_dir: str | Path) -> bool:
    """True if the working tree has uncommitted changes."""
    out, ok = _run(repo_dir, ["status", "--porcelain"])
    return bool(out) if ok else False


def fetch(repo_dir: str | Path, remote: str = "origin",
          branch: str | None = None) -> tuple[bool, str]:
    """git fetch --tags <remote> [branch]. Returns (ok, message).

    --tags keeps release tags current so version archaeology stays accurate as new
    versions ship (no effect on a still-shallow clone, which has no tag trees)."""
    args = ["fetch", "--tags", remote] + ([branch] if branch else [])
    out, ok = _run(repo_dir, args)
    return ok, (out or "")


def show_file(repo_dir: str | Path, ref: str, path: str) -> str | None:
    """Contents of `path` at `ref` without a checkout (git show ref:path)."""
    out, ok = _run(repo_dir, ["show", f"{ref}:{path}"])
    return out if ok else None


def remote_commit(repo_dir: str | Path, remote: str = "origin",
                  branch: str = "main") -> str | None:
    """HEAD commit of remote/branch as currently known locally (post-fetch)."""
    out, ok = _run(repo_dir, ["rev-parse", f"{remote}/{branch}"])
    return out if ok else None


def checkout(repo_dir: str | Path, branch: str) -> tuple[bool, str]:
    out, ok = _run(repo_dir, ["checkout", branch])
    return ok, (out or "")


def pull_ff_only(repo_dir: str | Path, remote: str = "origin",
                 branch: str = "main") -> tuple[bool, str]:
    """Fast-forward only pull. Fails (cleanly) if a merge would be needed."""
    out, ok = _run(repo_dir, ["pull", "--ff-only", remote, branch])
    return ok, (out or "")


def diff_doc_files(repo_dir: str | Path, old: str, new: str,
                   paths: list[str] | None = None) -> list[dict]:
    """git diff --name-status old new -- <paths>. Returns change records.

    Each record: {"status": "A|M|D|R", "path": <new path>, "old_path": <or None>}
    """
    args = ["diff", "--name-status", old, new]
    if paths:
        args += ["--", *paths]
    out, ok = _run(repo_dir, args)
    if not ok or not out:
        return []
    changes = []
    for line in out.splitlines():
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("R"):  # rename: R100  old  new
            changes.append({"status": "R", "path": parts[2], "old_path": parts[1]})
        elif status.startswith("C"):  # copy -> treat as add of new path
            changes.append({"status": "A", "path": parts[2], "old_path": None})
        else:
            changes.append({"status": status[0], "path": parts[1], "old_path": None})
    return changes


_SEMVER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def stable_release_tags(repo_dir: str | Path) -> list[tuple[tuple[int, int, int], str]]:
    """Stable release tags, ascending. Returns [((major,minor,patch), tag_name), …].

    Pre-releases (rc/alpha/beta/dev, anything with a suffix) are excluded — a user
    asking "which version introduced X" wants a shipped release, not v2.0.0-rc3.
    """
    out, ok = _run(repo_dir, ["tag"])
    if not ok or not out:
        return []
    found = []
    for name in out.splitlines():
        m = _SEMVER.match(name.strip())
        if m:
            found.append(((int(m[1]), int(m[2]), int(m[3])), name.strip()))
    found.sort()
    return found


def grep_count_at(repo_dir: str | Path, ref: str, pattern: str,
                  pathspecs: list[str] | None = None) -> int:
    """How many files match `pattern` (extended regex, case-insensitive) in `ref`'s
    tree. Reads the tree directly — no checkout. Returns 0 on any error/no match."""
    args = ["grep", "-l", "-I", "-i", "-E", pattern, ref]
    if pathspecs:
        args += ["--", *pathspecs]
    out, ok = _run(repo_dir, args)
    if not ok or not out:
        return 0
    return len(out.splitlines())
