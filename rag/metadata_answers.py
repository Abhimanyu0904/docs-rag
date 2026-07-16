"""Build deterministic answers for repo/version/environment questions.

No LLM, no vector search — reads .metadata/repos.json and (only when the user
asks about their environment) the installed package version.

Intent rules (from retriever.router):
  - repo-only   : installed version is NOT shown.
  - installed   : installed version first, then repo metadata.
  - compare     : both, with an explanation that they can differ.
  - ambiguous   : repo metadata only (this is a docs-RAG over the repo).
"""
import importlib
import importlib.metadata as package_metadata

from configs import registry
from indexer.repo_store import get as get_repo_meta
from rag.routing import is_repo_intent, is_installed_intent, is_compare_intent
from indexer.update_status import find_repo, repo_status, REFRESH_CMD


def installed_version(package: str) -> dict:
    """Return installed package metadata without raising or requiring an import."""
    try:
        version = package_metadata.version(package)
        return {"package": package, "installed": True,
                "version": version, "source": "importlib.metadata"}
    except package_metadata.PackageNotFoundError:
        pass
    except Exception:
        pass

    try:
        module = importlib.import_module(package)
        version = getattr(module, "__version__", None)
        if version:
            return {"package": package, "installed": True,
                    "version": str(version), "source": "module.__version__"}
    except Exception:
        pass

    return {"package": package, "installed": False,
            "version": None, "source": None}


def installed_for_library(library: str) -> dict:
    return installed_version(registry.package_for(library))


def _display(library: str) -> str:
    return registry.display_for(library)


def _repo_lead(meta: dict, library: str) -> str:
    disp = _display(library)
    if meta.get("version_txt"):
        return (f"The indexed {disp} GitHub repo version is "
                f"{meta['version_txt']}, based on version.txt.")
    if meta.get("version_py"):
        return (f"The indexed {disp} GitHub repo version is "
                f"{meta['version_py']}, based on torch/version.py.")
    return (f"The indexed {disp} GitHub repo is at commit "
            f"{meta.get('short_commit')} (no version file found).")


def _repo_block(meta: dict) -> str:
    lines = [
        "Repo metadata:",
        f"- branch: {meta.get('branch')}",
        f"- commit: {meta.get('commit')}",
        f"- nearest tag: {meta.get('nearest_tag')}",
        f"- dirty working tree: {meta.get('dirty')}",
        f"- indexed at: {meta.get('indexed_at')}",
    ]
    return "\n".join(lines)


def _yn(b) -> str:
    return "yes" if b else "no"


def answer_freshness(question: str, library: str) -> dict:
    """Deterministic stale/up-to-date answer (runs a live git fetch)."""
    disp = _display(library)
    repo_cfg, _defaults = find_repo(library)
    if not repo_cfg:
        return {"answer": f"No configured repo found for {library}.",
                "sources": [], "metadata": {}}

    s = repo_status(repo_cfg, do_fetch=True)

    if not s["has_index"]:
        return {
            "answer": (f"Your {disp} docs are not indexed yet.\n\n"
                       f"Run:\n{s['suggested_action']}"),
            "sources": [], "metadata": {"status": s}}

    remote = s["remote_head"] or "(unavailable — fetch failed/offline)"
    verdict = "stale" if s["index_stale"] else "up to date"
    lines = [
        f"Your {disp} docs index is {verdict}.",
        "",
        f"- indexed commit: {s['indexed_commit']}",
        f"- local repo HEAD: {s['local_head']}",
        f"- remote {repo_cfg.get('remote', 'origin')}/{s['branch']} HEAD: {remote}",
        f"- index matches local repo: {_yn(s['index_matches_local'])}",
        f"- local repo behind remote: {_yn(s['local_behind_remote'])}",
        f"- last indexed: {s['indexed_at']}",
    ]
    if s["dirty"]:
        lines.append("- working tree: DIRTY (uncommitted changes)")
    if s["index_stale"]:
        lines += ["", f"Run:\n{REFRESH_CMD}"]

    meta = get_repo_meta(library) or {}
    sources = [{
        "n": 1, "library": library, "file": "__repo_metadata__",
        "url": meta.get("repo_url", ""), "heading": "Repository metadata",
        "distance": 0.0,
    }]
    return {"answer": "\n".join(lines), "sources": sources,
            "metadata": {"status": s}}


def answer_metadata(question: str, library: str) -> dict:
    meta = get_repo_meta(library)
    pkg = registry.package_for(library)

    repo_i = is_repo_intent(question)
    inst_i = is_installed_intent(question)
    cmp_i = is_compare_intent(question)

    repo_only = repo_i and not inst_i and not cmp_i
    show_installed = (not repo_only) and (inst_i or cmp_i)
    installed_first = inst_i and not repo_i  # pure local questions lead with installed

    parts: list[str] = []
    sources: list[dict] = []
    inst = installed_for_library(library) if show_installed else None

    def installed_line() -> str:
        if inst and inst["installed"]:
            return (f"Your installed {library} package version in this "
                    f"environment is: {inst['version']} (via {inst['source']}).")
        return (f"I could not find an installed {pkg} package in this "
                f"Python environment.")

    def repo_section() -> list[str]:
        return [_repo_lead(meta, library), _repo_block(meta)]

    if not meta:
        if show_installed:
            parts.append(installed_line())
        parts.append(
            f"No indexed repository metadata found for {library}. "
            "Run `venv/bin/python -m scripts.index_repo` first."
        )
        return {"answer": "\n\n".join(parts), "sources": sources,
                "metadata": {"repo": None, "installed": inst}}

    # Assemble in the right order.
    if show_installed and installed_first:
        parts.append(installed_line())
        parts.extend(repo_section())
    elif show_installed:
        parts.extend(repo_section())
        parts.append(installed_line())
    else:
        parts.extend(repo_section())

    sources.append({
        "n": 1,
        "library": library,
        "file": "__repo_metadata__",
        "url": meta.get("repo_url", ""),
        "heading": "Repository metadata",
        "distance": 0.0,
    })

    # Explain the distinction only when both are actually shown.
    if show_installed and inst and inst["installed"]:
        parts.append(
            "These can differ because the RAG index is built from the local "
            f"Git repo at {meta.get('local_path')}, while your Python "
            f"environment uses the installed {pkg} package."
        )

    return {"answer": "\n\n".join(parts), "sources": sources,
            "metadata": {"repo": meta, "installed": inst}}
