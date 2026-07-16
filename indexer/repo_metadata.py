"""Extract repo-level metadata from a local git clone.

Consistent with indexer/git.py (subprocess git). Captures branch,
commit, nearest/exact tag, dirty state, and known version files. No network.
"""
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from indexer.git import commit_hash, current_branch


def github_url(repo: str, commit: str, file_path: str,
               line: int | None = None) -> str:
    """Build a permanent commit- and optionally line-pinned GitHub URL."""
    base = f"https://github.com/{repo}/blob/{commit}/{file_path}"
    return f"{base}#L{line}" if line else base


def _git(repo_dir, args: list[str]) -> tuple[str | None, bool]:
    """Run a git command; return (stdout, ok). Never raises."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), *args],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return out, True
    except Exception:
        return None, False


def _read_version_files(repo_root: Path) -> dict:
    """Read simple version files if present. PyTorch ships version.txt."""
    out = {}
    vtxt = repo_root / "version.txt"
    if vtxt.exists():
        try:
            out["version_txt"] = vtxt.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    # torch/version.py only exists after a build; read __version__ if present.
    vpy = repo_root / "torch" / "version.py"
    if vpy.exists():
        try:
            for line in vpy.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("__version__"):
                    out["version_py"] = line.split("=", 1)[1].strip().strip("'\"")
                    break
        except Exception:
            pass
    return out


def repo_tree_url(repo: str, commit: str) -> str:
    return f"https://github.com/{repo}/tree/{commit}"


def extract_repo_metadata(repo_cfg: dict, repo_root: Path) -> dict:
    """Collect all repo metadata for one library."""
    library = repo_cfg["library"]
    repo = repo_cfg["repo"]

    commit = commit_hash(repo_root)
    branch = repo_cfg.get("branch") or current_branch(repo_root)

    nearest_tag, _ = _git(repo_root, ["describe", "--tags", "--always"])
    exact_tag, on_tag = _git(repo_root, ["describe", "--tags", "--exact-match"])
    if not on_tag:
        exact_tag = None

    porcelain, ok = _git(repo_root, ["status", "--porcelain"])
    dirty = bool(porcelain) if ok else False

    meta = {
        "library": library,
        "repo": repo,
        "local_path": repo_cfg.get("local_path", str(repo_root)),
        "branch": branch,
        "commit": commit,
        "short_commit": commit[:7],
        "nearest_tag": nearest_tag,
        "exact_tag": exact_tag,
        "dirty": dirty,
        "repo_url": repo_tree_url(repo, commit),
        "indexed_at": datetime.now(timezone.utc).isoformat(),
    }
    meta.update(_read_version_files(repo_root))
    return meta


def metadata_text(meta: dict) -> str:
    """Human-readable one-liner, also used as the retrievable repo_metadata chunk."""
    lib = meta["library"]
    bits = [
        f"branch {meta['branch']}",
        f"commit {meta['commit']}",
        f"short commit {meta['short_commit']}",
        f"nearest tag {meta.get('nearest_tag')}",
        f"exact tag {meta.get('exact_tag')}",
        f"dirty working tree {meta['dirty']}",
    ]
    if "version_txt" in meta:
        bits.append(f"version.txt says {meta['version_txt']}")
    if "version_py" in meta:
        bits.append(f"torch/version.py says {meta['version_py']}")
    bits.append(f"indexed at {meta['indexed_at']}")
    return f"{lib} indexed repository metadata: " + ", ".join(bits) + "."
