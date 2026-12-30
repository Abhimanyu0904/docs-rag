"""Version archaeology: which release introduced (or dropped) an API symbol.

The problem this solves is the one LLMs are worst at: version-specific API facts.
A model's knowledge is fuzzy across versions and frozen at a training cutoff, so
"which version added torch.compile?" or "why does my code break on torch 1.13?"
gets a confident guess. We don't guess — we read the actual git tags of the
cloned repo and find the version where the symbol first appears in the docs.

Method: list the stable release tags, then binary-search for the absent->present
transition. That tag is the introduction version. We read each tag's tree
directly (git grep <tag>), so no checkout and no working-tree churn.

Assumption: presence is monotonic (once documented, stays documented). That holds
for the overwhelming majority of symbols. A symbol that was removed or renamed is
surfaced via `present_in_latest=False` so the caller can see it, rather than
silently trusting the binary-search point.
"""
import re

from configs.settings import ROOT
from configs import registry
from indexer import git


def _leaf(symbol: str) -> str:
    return symbol.rsplit(".", 1)[-1]


def _presence_pattern(symbol: str) -> str:
    """POSIX-ERE matching a doc reference to `symbol` at a tag (for `git grep -E`).

    Doc tools reference a symbol in three shapes, and we match all three:
    1. the full dotted path in prose/backticks — ``torch.compile``;
    2. an autodoc directive naming the leaf — ``.. autofunction:: compile``;
    3. a bare leaf on its own line — how Sphinx ``autosummary`` and mkdocstrings
       list APIs (``    scaled_dot_product_attention``).
    Shape 3 catches most PyTorch functions (enumerated in autosummary blocks, not
    documented inline) but is module-blind: a bare ``expm1`` line can't tell
    ``torch.expm1`` from ``torch.special.expm1``. So we only trust it for a
    *distinctive* leaf (compound or long name), which rarely collides across
    modules. A short, common leaf falls back to shapes 1–2, which carry the
    module path; if those don't match we return "not found" rather than guess a
    wrong — and confidently stated — version.
    """
    leaf_raw = _leaf(symbol)
    leaf = re.escape(leaf_raw)
    dotted = re.escape(symbol)
    pat = (rf"{dotted}"
           rf"|auto(function|class|method|data|attribute|exception):: "
           rf"[A-Za-z_.]*{leaf}\b")
    if "_" in leaf_raw or len(leaf_raw) >= 14:
        pat += rf"|^[[:space:]]*{leaf}[[:space:]]*$"
    return pat


def _first_present(repo_dir, tags, pattern, pathspecs) -> int:
    """Index of the first (ascending) tag where `pattern` is present. Binary
    search; returns len(tags) if never present. O(log n) greps."""
    lo, hi = 0, len(tags)
    while lo < hi:
        mid = (lo + hi) // 2
        if git.grep_count_at(repo_dir, tags[mid][1], pattern, pathspecs) > 0:
            hi = mid
        else:
            lo = mid + 1
    return lo


def find_symbol_version(library: str, symbol: str) -> dict:
    """When was `symbol` introduced in `library`, per the local clone's tags."""
    cfg = registry.config_for(library)
    if not cfg:
        return {"status": "error", "message": f"Unknown library '{library}'."}
    repo_dir = (ROOT / cfg["local_path"]).resolve()
    if not (repo_dir / ".git").exists():
        return {"status": "error",
                "message": f"'{library}' is not a local git clone at {repo_dir}."}

    tags = git.stable_release_tags(repo_dir)
    if not tags:
        return {"status": "no_tags", "library": library, "symbol": symbol,
                "message": (f"The local clone of '{library}' has no release tags "
                            "(it was likely cloned shallow). Run "
                            "`scripts.fetch_tags` to enable version lookup.")}

    pattern = _presence_pattern(symbol)
    specs = cfg.get("doc_paths") or None
    idx = _first_present(repo_dir, tags, pattern, specs)
    latest_present = git.grep_count_at(repo_dir, tags[-1][1], pattern, specs) > 0
    span = f"{tags[0][1]}..{tags[-1][1]}"

    if idx == len(tags):
        return {"status": "not_found", "library": library, "symbol": symbol,
                "tags_checked": len(tags), "tags_available": span,
                "message": (f"'{symbol}' is not documented in any released version "
                            f"of {library} ({span}). Check the spelling, or it may "
                            "be an internal/undocumented symbol.")}

    return {"status": "found", "library": library, "symbol": symbol,
            "introduced_in": tags[idx][1],
            "not_in_previous": tags[idx - 1][1] if idx > 0 else None,
            "present_in_latest": latest_present,
            "latest_tag": tags[-1][1],
            "tags_available": span,
            "stable_tags_checked": len(tags),
            "method": "git tag archaeology (documented-symbol presence)"}


def _tag_source(library: str, tag: str | None) -> list[dict]:
    """Cite the release tag on GitHub so the version claim is verifiable."""
    cfg = registry.config_for(library) or {}
    repo = cfg.get("repo")
    if not repo or not tag:
        return []
    return [{"n": 1, "library": library, "file": f"release {tag}",
             "url": f"https://github.com/{repo}/releases/tag/{tag}",
             "heading": "Release tag", "distance": None, "rerank_score": None}]


_STATUS_RANK = {"found": 0, "not_found": 1, "no_tags": 2, "error": 3}


def find_best(symbol: str, libraries: list[str]) -> dict:
    """Try `symbol` across `libraries`, preferring a 'found' over 'not_found' over
    'no_tags'. Used when the question names no library — the one that actually has
    the symbol (and tags) wins."""
    results = [find_symbol_version(lib, symbol) for lib in libraries] or \
              [{"status": "error", "message": "No libraries configured."}]
    return min(results, key=lambda r: _STATUS_RANK.get(r["status"], 9))


def answer_question(question: str, libraries: list[str], symbol: str) -> dict:
    """Deterministic version-lookup answer in the pipeline's {answer, sources} shape.

    `libraries` is the candidate set (explicit if the user named one, else all
    configured libraries so an unqualified symbol still resolves)."""
    result = find_best(symbol, libraries)
    lib = result.get("library", libraries[0] if libraries else None)
    return {"answer": explain(result), "library": lib,
            "sources": _tag_source(lib, result.get("introduced_in")),
            "version_lookup": result}


def explain(result: dict) -> str:
    """Human-readable, grounded one-paragraph answer from find_symbol_version()."""
    s = result.get("status")
    if s in ("error", "no_tags", "not_found"):
        return result["message"]
    sym, lib = result["symbol"], result["library"]
    intro = result["introduced_in"]
    prev = result["not_in_previous"]
    parts = [f"`{sym}` first appears in {lib} **{intro}**"]
    if prev:
        parts.append(f" (not in {prev})")
    parts.append(".")
    if not result["present_in_latest"]:
        parts.append(f" It is **no longer documented** as of the latest release "
                     f"({result['latest_tag']}) — it may have been removed or "
                     f"renamed. Pin a version in the {intro}–earlier range that "
                     "still has it.")
    else:
        parts.append(f" Use **{intro} or newer**.")
    parts.append(f" (Checked {result['stable_tags_checked']} stable tags across "
                 f"{result['tags_available']}, grounded in the repo's git history.)")
    return "".join(parts)
