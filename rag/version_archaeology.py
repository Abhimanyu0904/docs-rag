"""Version archaeology: which release first exposed an API symbol.

The problem this solves is the one LLMs are worst at: version-specific API facts.
A model's knowledge is fuzzy across versions and frozen at a training cutoff, so
"which version added torch.compile?" or "why does my code break on torch 1.13?"
gets a confident guess. We don't guess — we read the actual git tags of the
cloned repo and find the release where the symbol became importable.

Signal: for a dotted symbol ``module.leaf`` we look in the *module file*
(``module/__init__.py`` or ``module.py``) — the place where ``import module.leaf``
actually resolves — for the leaf being defined (``def``/``class``), listed in
``__all__``, or re-exported (``import``). This answers the real question ("what
version lets me use ``module.leaf``?") and is stable against documentation
reorganizations, unlike grepping the docs. A C++/dispatcher op or a method with
no Python definition falls back to a documentation-mention signal.

We binary-search the stable release tags for the absent->present transition and
read each tag's tree directly (git grep <tag>) — no checkout. Presence is assumed
monotonic (once exported, stays); a symbol later removed/renamed is surfaced via
``present_in_latest=False`` rather than silently trusted.

Note: `git grep -E` is POSIX ERE and does NOT support ``\\b`` — word boundaries
here are spelled with explicit non-identifier character classes.
"""
import re
import importlib.metadata as _im

from configs.settings import ROOT
from configs import registry
from indexer import git

# non-identifier (or line end / start) — our \b replacement for POSIX ERE.
_T = r"([^A-Za-z0-9_]|$)"
_L = r"(^|[^A-Za-z0-9_.])"


def _leaf(symbol: str) -> str:
    return symbol.rsplit(".", 1)[-1]


def _module_specs(symbol: str, package: str) -> tuple[str, list[str]]:
    """(leaf, module-file pathspecs). 'torch.nn.functional.x' -> x,
    [torch/nn/functional.py, torch/nn/functional/__init__.py, src/…]. A bare leaf
    (no module) is treated as living in the package's top-level module."""
    parts = symbol.split(".")
    leaf = parts[-1]
    mod_parts = parts[:-1] or [package]
    mod = "/".join(mod_parts)
    specs = []
    for root in ("", "src/"):
        specs += [f"{root}{mod}.py", f"{root}{mod}/__init__.py"]
    return leaf, specs


def _module_pattern(leaf: str) -> str:
    """Leaf is defined / exported / re-imported in a module file. For a
    CamelCase (class-like) public name, any bare reference in the module file
    counts — such names are almost always exported classes, so this also catches
    multi-line parenthesized imports that the single-line `import` branch misses.
    """
    e = re.escape(leaf)
    pat = (rf"(def|class) {e}{_T}"          # defined here
           rf'|["\x27]{e}["\x27]'            # listed in __all__
           rf"|import[^\n]* {e}{_T}")        # single-line re-export
    if leaf[:1].isupper():
        pat += rf"|{_L}{e}{_T}"              # exported class: any bare reference
    return pat


def _docs_pattern(symbol: str) -> str:
    """Fallback for symbols with no Python definition (C++ ops, methods): the
    full dotted path, or a distinctive leaf on its own autosummary line."""
    leaf = _leaf(symbol)
    pat = re.escape(symbol)
    if "_" in leaf or len(leaf) >= 14:
        pat += rf"|^[[:space:]]*{re.escape(leaf)}[[:space:]]*$"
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
    """When did `symbol` become importable in `library`, per the local clone's tags."""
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
                            "`python -m scripts.fetch_tags "
                            f"{library}` to enable version lookup.")}

    package = cfg.get("package", library)
    leaf, specs = _module_specs(symbol, package)
    # Primary: the module file where `module.leaf` resolves.
    idx = _first_present(repo_dir, tags, _module_pattern(leaf), specs)
    method, used_pattern, used_specs = "public API in module file", _module_pattern(leaf), specs
    if idx == len(tags):
        # Fallback: documentation mention (C++ ops, methods, undocumented layout).
        docs_specs = cfg.get("doc_paths") or None
        idx = _first_present(repo_dir, tags, _docs_pattern(symbol), docs_specs)
        method, used_pattern, used_specs = "documentation mention", _docs_pattern(symbol), docs_specs

    span = f"{tags[0][1]}..{tags[-1][1]}"
    if idx == len(tags):
        return {"status": "not_found", "library": library, "symbol": symbol,
                "tags_checked": len(tags), "tags_available": span,
                "message": (f"'{symbol}' is not found in any released version of "
                            f"{library} ({span}). Check the spelling, or it may be "
                            "an internal/undocumented symbol.")}

    latest_present = git.grep_count_at(repo_dir, tags[-1][1],
                                       used_pattern, used_specs) > 0
    pkg = cfg.get("package", library)
    try:
        installed = _im.version(pkg)
    except _im.PackageNotFoundError:
        installed = None
    return {"status": "found", "library": library, "symbol": symbol,
            "introduced_in": tags[idx][1],
            "not_in_previous": tags[idx - 1][1] if idx > 0 else None,
            "present_in_latest": latest_present,
            "latest_tag": tags[-1][1],
            "tags_available": span,
            "stable_tags_checked": len(tags),
            "package": pkg, "installed_version": installed,
            "method": f"git tag archaeology ({method})"}


_STATUS_RANK = {"found": 0, "not_found": 1, "no_tags": 2, "error": 3}


def find_best(symbol: str, libraries: list[str]) -> dict:
    """Try `symbol` across `libraries`, preferring 'found' > 'not_found' >
    'no_tags'. Used when the question names no library — the one that actually has
    the symbol (and tags) wins."""
    results = [find_symbol_version(lib, symbol) for lib in libraries] or \
              [{"status": "error", "message": "No libraries configured."}]
    return min(results, key=lambda r: _STATUS_RANK.get(r["status"], 9))


def _tag_source(library: str, tag: str | None) -> list[dict]:
    """Cite the release tag on GitHub so the version claim is verifiable."""
    cfg = registry.config_for(library) or {}
    repo = cfg.get("repo")
    if not repo or not tag:
        return []
    return [{"n": 1, "library": library, "file": f"release {tag}",
             "url": f"https://github.com/{repo}/releases/tag/{tag}",
             "heading": "Release tag", "distance": None, "rerank_score": None}]


def answer_question(question: str, libraries: list[str], symbol: str,
                    diagnose: bool = False) -> dict:
    """Deterministic version-lookup answer in the pipeline's {answer, sources} shape.

    `libraries` is the candidate set (explicit if the user named one, else all
    configured libraries so an unqualified symbol still resolves). `diagnose` adds
    an installed-version comparison — the actionable part when the question is a
    pasted error ("why does `import X` fail?")."""
    result = find_best(symbol, libraries)
    lib = result.get("library", libraries[0] if libraries else None)
    return {"answer": explain(result, diagnose), "library": lib,
            "sources": _tag_source(lib, result.get("introduced_in")),
            "version_lookup": result}


def _diagnosis(result: dict) -> str:
    """Compare the symbol's introduction to the installed version — the 'so what
    do I do' line for a pasted import/attribute error."""
    pkg, inst, intro = result["package"], result["installed_version"], result["introduced_in"]
    if inst is None:
        return f" The `{pkg}` package isn't installed here, so install {intro} or newer."
    try:
        from packaging.version import Version
        older = Version(_norm(inst)) < Version(_norm(intro))
    except Exception:
        older = None
    if not result["present_in_latest"]:
        return (f" You have {pkg} {inst}; the symbol is gone from the latest release, "
                f"so if yours is newer than when it was dropped, that's the failure — "
                f"pin an older {pkg}.")
    if older:
        return f" You have {pkg} {inst}, which predates it — upgrade to {intro} or newer."
    if older is False:
        return (f" You have {pkg} {inst}, which includes it — so this is usually a typo, "
                f"a wrong import path, or a local module shadowing `{pkg}`.")
    return ""


def _norm(v: str) -> str:
    return v.lstrip("vV").strip()


def explain(result: dict, diagnose: bool = False) -> str:
    """Human-readable, grounded one-paragraph answer from find_symbol_version()."""
    s = result.get("status")
    if s in ("error", "no_tags", "not_found"):
        return result["message"]
    sym, lib = result["symbol"], result["library"]
    intro, prev = result["introduced_in"], result["not_in_previous"]
    parts = [f"`{sym}` first appears in {lib} **{intro}**"]
    if prev:
        parts.append(f" (not in {prev})")
    parts.append(".")
    if not result["present_in_latest"]:
        parts.append(f" It is **no longer present** as of the latest release "
                     f"({result['latest_tag']}) — it may have been removed or "
                     f"renamed; pin a version from {intro} up to before it was dropped.")
    else:
        parts.append(f" Use **{intro} or newer**.")
    if diagnose:
        parts.append(_diagnosis(result))
    parts.append(f" (Checked {result['stable_tags_checked']} stable tags across "
                 f"{result['tags_available']}, grounded in the repo's git history.)")
    return "".join(parts)
