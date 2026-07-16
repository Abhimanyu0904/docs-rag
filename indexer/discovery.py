"""Find documentation files in a repo according to a repo config."""
from pathlib import Path
from fnmatch import fnmatch


def is_doc_file(rel: str, cfg: dict, defaults: dict) -> bool:
    """Whether a repo-relative path qualifies as an indexable doc file.

    Used both by full discovery and by incremental refresh (to filter a
    git diff down to docs we actually index).
    """
    exts = set(cfg.get("include_exts", defaults["include_exts"]))
    excludes = cfg.get("exclude_globs", defaults["exclude_globs"])
    doc_paths = cfg.get("doc_paths")

    if Path(rel).suffix.lower() not in exts:
        return False
    if any(fnmatch(rel, g) for g in excludes):
        return False
    if doc_paths and not any(rel.startswith(d.rstrip("/") + "/") or rel == d
                             for d in doc_paths):
        return False
    return True


def discover(repo_root: str | Path, cfg: dict, defaults: dict) -> list[str]:
    """Return doc file paths relative to repo_root."""
    repo_root = Path(repo_root)
    out: list[str] = []
    for p in repo_root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root).as_posix()
        if is_doc_file(rel, cfg, defaults):
            out.append(rel)
    return sorted(out)
