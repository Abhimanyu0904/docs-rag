"""Dependency requirements: what a library needs at a given version.

Answers the "which versions are compatible?" side of dependency trouble. The
packaging file at each release tag declares the runtime dependencies and their
version bounds, so we read them straight from the clone — grounded, not guessed.
e.g. "what does peft 0.15 require?" -> reads setup.py at v0.15.0:
  torch>=1.13.0, transformers, accelerate>=0.21.0, …

Sources, in order: pyproject.toml ``[project].dependencies`` (PEP 621), then
``setup.py`` ``install_requires=[...]`` (literal list). Dynamic/computed
requirements that aren't a plain list can't be read statically — we say so
rather than report a partial list as complete.
"""
import re
import tomllib

from configs.settings import ROOT
from configs import registry
from indexer import git

_PACKAGING = ["pyproject.toml", "setup.py", "setup.cfg"]


def _norm(v: str) -> str:
    return v.lstrip("vV").strip()


def resolve_tag(repo_dir, version: str | None) -> str | None:
    """Tag to read. None -> latest stable tag (or 'HEAD' if untagged). A version
    like '0.15' or 'v0.15.0' -> the matching tag (highest patch if patch omitted)."""
    tags = git.stable_release_tags(repo_dir)
    if version is None:
        return tags[-1][1] if tags else "HEAD"
    want = tuple(int(x) for x in re.findall(r"\d+", _norm(version)))
    if not want:
        return tags[-1][1] if tags else "HEAD"
    matches = [(ver, name) for ver, name in tags if ver[:len(want)] == want]
    return matches[-1][1] if matches else None


def _parse_pyproject(text: str) -> list[str] | None:
    try:
        data = tomllib.loads(text)
    except Exception:
        return None
    deps = data.get("project", {}).get("dependencies")
    return list(deps) if isinstance(deps, list) else None


def _parse_setup_py(text: str) -> list[str] | None:
    m = re.search(r"install_requires\s*=\s*\[", text)
    if not m:
        return None
    # Capture to the matching close bracket, then pull the quoted strings.
    depth, i = 0, m.end() - 1
    for j in range(m.end() - 1, len(text)):
        if text[j] == "[":
            depth += 1
        elif text[j] == "]":
            depth -= 1
            if depth == 0:
                i = j
                break
    block = text[m.end():i]
    reqs = re.findall(r"""['"]([^'"]+)['"]""", block)
    return reqs or None


def requirements(library: str, version: str | None = None) -> dict:
    """Declared runtime dependencies of `library` at `version` (or latest)."""
    cfg = registry.config_for(library)
    if not cfg:
        return {"status": "error", "message": f"Unknown library '{library}'."}
    repo_dir = (ROOT / cfg["local_path"]).resolve()
    if not (repo_dir / ".git").exists():
        return {"status": "error",
                "message": f"'{library}' is not a local git clone at {repo_dir}."}

    ref = resolve_tag(repo_dir, version)
    if ref is None:
        span = git.stable_release_tags(repo_dir)
        span = f"{span[0][1]}..{span[-1][1]}" if span else "none"
        return {"status": "no_version", "library": library, "version": version,
                "message": (f"No release tag of {library} matches '{version}'. "
                            f"Available: {span}.")}

    for fname in _PACKAGING:
        text = git.show_file(repo_dir, ref, fname)
        if not text:
            continue
        reqs = _parse_pyproject(text) if fname.endswith(".toml") else \
            _parse_setup_py(text) if fname.endswith(".py") else None
        if reqs:
            return {"status": "found", "library": library, "ref": ref,
                    "version": _norm(ref) if ref != "HEAD" else "HEAD",
                    "requirements": reqs, "source_file": fname}

    return {"status": "not_found", "library": library, "ref": ref,
            "message": (f"Could not read a static dependency list for {library} at "
                        f"{ref} (requirements may be computed dynamically).")}


def requires(library: str, dependency: str, version: str | None = None) -> dict:
    """Does `library` (at `version`) depend on `dependency`, and with what bound?"""
    res = requirements(library, version)
    if res["status"] != "found":
        return res
    dep_l = dependency.lower().replace("_", "-")
    for r in res["requirements"]:
        name = re.split(r"[<>=!~\[ ]", r, maxsplit=1)[0].strip().lower().replace("_", "-")
        if name == dep_l:
            return {**res, "match": r, "depends_on": True}
    return {**res, "match": None, "depends_on": False}


def _dep_source(library: str, ref: str | None) -> list[dict]:
    cfg = registry.config_for(library) or {}
    repo = cfg.get("repo")
    if not repo or not ref:
        return []
    tree = "HEAD" if ref == "HEAD" else ref
    return [{"n": 1, "library": library, "file": "packaging metadata",
             "url": f"https://github.com/{repo}/blob/{tree}/", "heading": "Dependencies",
             "distance": None, "rerank_score": None}]


def answer_question(subject: str, dependency: str | None, version: str | None) -> dict:
    """Deterministic dependency answer in the pipeline's {answer, sources} shape."""
    if dependency:
        res = requires(subject, dependency, version)
        res["_dep"] = dependency
    else:
        res = requirements(subject, version)
    return {"answer": explain(res), "library": subject,
            "sources": _dep_source(subject, res.get("ref")), "dependency_lookup": res}


def explain(result: dict) -> str:
    s = result.get("status")
    if s in ("error", "no_version", "not_found"):
        return result["message"]
    lib, ver = result["library"], result["version"]
    if "depends_on" in result:  # requires() result
        dep = result.get("_dep", "that dependency")
        if result["depends_on"]:
            return (f"{lib} {ver} requires `{result['match']}` "
                    f"(from {result['source_file']}).")
        return f"{lib} {ver} does not declare a dependency on `{dep}` ({result['source_file']})."
    reqs = ", ".join(f"`{r}`" for r in result["requirements"])
    return (f"{lib} {ver} declares these runtime dependencies "
            f"({result['source_file']}): {reqs}.")
