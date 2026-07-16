"""Add a new library from the UI: resolve input -> clone -> detect docs -> config.

Input can be a GitHub URL, an ``owner/repo``, or a known library name. Doc paths
are auto-detected by scanning common documentation directories. Everything stays
local + plain git (no GitHub API).
"""
import re
import subprocess
from pathlib import Path

import yaml

from configs.settings import REPOS_YAML, ROOT
from indexer.git import current_branch, commit_hash

# Curated name -> owner/repo for popular libraries (so users can type a name).
KNOWN = {
    "pytorch": "pytorch/pytorch", "torch": "pytorch/pytorch",
    "fastapi": "fastapi/fastapi",
    "transformers": "huggingface/transformers",
    "huggingface": "huggingface/transformers",
    "peft": "huggingface/peft", "diffusers": "huggingface/diffusers",
    "langchain": "langchain-ai/langchain",
    "pandas": "pandas-dev/pandas", "numpy": "numpy/numpy",
    "scikit-learn": "scikit-learn/scikit-learn", "sklearn": "scikit-learn/scikit-learn",
    "flask": "pallets/flask", "django": "django/django",
    "vue": "vuejs/docs", "vite": "vitejs/vite",
    "pydantic": "pydantic/pydantic", "starlette": "encode/starlette",
}

DOC_CANDIDATES = ["docs/source", "docs/en/docs", "docs/docs", "docs",
                  "doc/source", "doc", "documentation", "website/docs",
                  "source", "guide", "guides"]
DOC_EXTS = {".md", ".rst", ".ipynb", ".mdx"}
SKIP_DIRS = {"_static", "_build", "node_modules", "build", "dist", ".git"}


def resolve_input(text: str) -> dict:
    """Resolve a name / owner-repo / URL to {library, repo}. Raises ValueError."""
    text = text.strip()
    if not text:
        raise ValueError("Empty input.")
    repo = None
    m = re.search(r"github\.com[/:]([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", text)
    if m:
        repo = f"{m.group(1)}/{m.group(2)}"
    elif re.fullmatch(r"[\w.-]+/[\w.-]+", text):
        repo = text
    elif text.lower() in KNOWN:
        repo = KNOWN[text.lower()]
    else:
        raise ValueError(
            f"Don't recognise '{text}'. Paste its GitHub URL "
            f"(e.g. https://github.com/owner/repo).")

    name = repo.split("/")[1]
    library = text.lower() if text.lower() in KNOWN else name.lower()
    library = re.sub(r"[^a-z0-9_-]", "", library) or name.lower()
    return {"library": library, "repo": repo}


def _count_docs(path: Path) -> int:
    n = 0
    for p in path.rglob("*"):
        if (p.is_file() and p.suffix.lower() in DOC_EXTS
                and not any(part in SKIP_DIRS for part in p.parts)):
            n += 1
    return n


def detect_doc_paths(repo_root: Path, min_docs: int = 5) -> list[str]:
    """Pick the documentation directory. [] if none found.

    Candidates are tried most-specific first (docs/source, docs/en/docs, …) and the
    first one with enough doc files wins. Picking the most *specific* dir avoids
    indexing junk in a broad parent — e.g. FastAPI's docs/ holds every translation,
    while docs/en/docs is the English docs we actually want.
    """
    for cand in DOC_CANDIDATES:
        d = repo_root / cand
        if d.is_dir() and _count_docs(d) >= min_docs:
            return [cand]
    return []


def clone_shallow(repo: str, dest: Path) -> None:
    url = f"https://github.com/{repo}.git"
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)],
                   check=True, capture_output=True, text=True, timeout=600)


def add_repo_entry(entry: dict) -> None:
    """Append a repo entry to configs/repos.yaml (preserving the rest)."""
    cfg = yaml.safe_load(REPOS_YAML.read_text())
    cfg.setdefault("repos", []).append(entry)
    REPOS_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))


def existing_libraries() -> set[str]:
    cfg = yaml.safe_load(REPOS_YAML.read_text())
    return {r["library"] for r in cfg.get("repos", [])}


def prepare(text: str, log=lambda m: None) -> dict:
    """Resolve + clone + detect docs + write the repos.yaml entry. Returns the entry.

    Does NOT index — the caller indexes (so it can stream progress separately).
    """
    info = resolve_input(text)
    library, repo = info["library"], info["repo"]
    if library in existing_libraries():
        raise ValueError(f"'{library}' is already added.")

    # Clone under repos/ (NOT the project root) so the directory name can't shadow
    # an importable Python package — e.g. ./peft would shadow `import peft`, which
    # transformers imports optionally, breaking imports.
    local_path = f"repos/{library}"
    dest = (ROOT / local_path).resolve()
    if dest.exists():
        raise ValueError(f"Path {local_path} already exists; pick another or remove it.")
    dest.parent.mkdir(parents=True, exist_ok=True)

    log(f"Cloning {repo} …")
    clone_shallow(repo, dest)
    branch = current_branch(dest)
    commit = commit_hash(dest)
    log(f"Cloned {repo} @ {commit[:8]} ({branch})")

    doc_paths = detect_doc_paths(dest)
    if not doc_paths:
        raise ValueError(
            f"Couldn't find a docs folder in {repo}. "
            f"Add it manually to repos.yaml with a doc_paths entry.")
    log(f"Detected docs in: {doc_paths[0]}")

    entry = {
        "library": library,
        "repo": repo,
        "local_path": local_path,
        "branch": branch,
        "package": library,
        "display": library.capitalize(),
        "doc_paths": doc_paths,
        "aliases": sorted({library, repo.split("/")[1].lower()}),
        "symbol_prefixes": [],
    }
    add_repo_entry(entry)
    log(f"Added '{library}' to repos.yaml")
    return entry
