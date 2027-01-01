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
import importlib.metadata as _im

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
    return _read_at(repo_dir, library, ref)


def _read_at(repo_dir, library: str, ref: str) -> dict:
    """Parse the declared runtime dependencies from the packaging file at `ref`."""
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


def check_environment(library: str, version: str | None = None) -> dict:
    """Compare `library`@version's declared requirements against what's installed
    in THIS environment — the concrete "will it work for me / what do I need to
    change" answer. Uses `packaging` for correct version-specifier evaluation."""
    base = requirements(library, version)
    if base["status"] != "found":
        return base
    try:
        from packaging.requirements import Requirement
    except Exception:
        return {**base, "status": "no_packaging",
                "message": "The `packaging` library is needed for env checks."}

    checks, compatible = [], True
    for rstr in base["requirements"]:
        try:
            req = Requirement(rstr)
        except Exception:
            checks.append({"req": rstr, "status": "unparsed"})
            continue
        if req.marker and not req.marker.evaluate():
            continue  # conditional on an extra / python version that doesn't apply
        try:
            installed = _im.version(req.name)
        except _im.PackageNotFoundError:
            checks.append({"name": req.name, "req": rstr, "installed": None,
                           "status": "missing"})
            compatible = False
            continue
        spec = str(req.specifier)
        ok = req.specifier.contains(installed, prereleases=True) if spec else True
        checks.append({"name": req.name, "req": rstr, "installed": installed,
                       "status": "ok" if ok else "version_conflict"})
        compatible = compatible and ok
    return {**base, "status": "checked", "compatible": compatible, "checks": checks}


# ponytail: newest-N stable tags, linear scan. Deep history rarely matters for
# "what should I use now" and this bounds git-show calls; raise if it ever does.
_SCAN_LIMIT = 60


def compatible_versions(library: str, dependency: str,
                        dep_version: str | None = None) -> dict:
    """Newest release of `library` whose declared requirement on `dependency`
    accepts `dep_version` (default: the version of `dependency` installed here).
    The "go through the versions and tell me which one to use" answer."""
    cfg = registry.config_for(library)
    if not cfg:
        return {"status": "error", "message": f"Unknown library '{library}'."}
    repo_dir = (ROOT / cfg["local_path"]).resolve()
    if not (repo_dir / ".git").exists():
        return {"status": "error",
                "message": f"'{library}' is not a local git clone at {repo_dir}."}
    try:
        from packaging.requirements import Requirement
    except Exception:
        return {"status": "no_packaging",
                "message": "The `packaging` library is needed for this lookup."}

    src = "given"
    if dep_version is None:
        try:
            dep_version, src = _im.version(dependency), "installed"
        except _im.PackageNotFoundError:
            return {"status": "error", "library": library, "dependency": dependency,
                    "message": (f"`{dependency}` is not installed, so give a version to "
                                f"check, e.g. \"which {library} works with {dependency} 2.0?\".")}

    tags = list(reversed(git.stable_release_tags(repo_dir)))[:_SCAN_LIMIT]  # newest first
    if not tags:
        return {"status": "no_tags", "library": library,
                "message": (f"'{library}' has no release tags; run "
                            f"`python -m scripts.fetch_tags {library}`.")}

    dep_l = dependency.lower().replace("_", "-")
    newest_constraint, constrained_any = None, False
    for _ver, tag in tags:
        res = _read_at(repo_dir, library, tag)
        if res["status"] != "found":
            continue
        spec = None
        for r in res["requirements"]:
            try:
                req = Requirement(r)
            except Exception:
                continue
            if req.name.lower().replace("_", "-") == dep_l:
                spec = req.specifier
                break
        if spec is None:
            continue  # this release doesn't constrain the dependency
        constrained_any = True
        if newest_constraint is None:
            newest_constraint = (res["version"], str(spec) or "(any)")
        if spec.contains(dep_version, prereleases=True):
            return {"status": "found", "library": library, "dependency": dependency,
                    "dep_version": dep_version, "dep_version_source": src,
                    "version": res["version"], "tag": tag,
                    "match": str(spec) or "(any)", "is_latest": tag == tags[0][1],
                    "scan_limit": len(tags)}

    if not constrained_any:
        return {"status": "no_dependency", "library": library, "dependency": dependency,
                "dep_version": dep_version}
    return {"status": "none", "library": library, "dependency": dependency,
            "dep_version": dep_version, "dep_version_source": src,
            "newest_constraint": newest_constraint, "scan_limit": len(tags)}


def dependency_source(module: str, libraries: list[str] | None = None) -> dict:
    """Which indexed library declares `module` as a runtime dependency (and with
    what bound). Answers "ModuleNotFoundError: No module named 'X'" — is X
    something one of my libraries needs, and which version?"""
    mod = module.lower().replace("_", "-")
    libs = libraries or registry.libraries()
    providers = []
    for lib in libs:
        res = requirements(lib)  # latest
        if res["status"] != "found":
            continue
        for r in res["requirements"]:
            name = re.split(r"[<>=!~;\[ (]", r, maxsplit=1)[0].strip().lower().replace("_", "-")
            if name == mod:
                providers.append({"library": lib, "match": r})
                break
    return {"status": "found" if providers else "unknown",
            "module": module, "providers": providers}


def answer_missing_module(module: str) -> dict:
    """Deterministic "No module named X" answer ({answer, sources} shape)."""
    res = dependency_source(module)
    lib = res["providers"][0]["library"] if res["providers"] else None
    ref = requirements(lib).get("ref") if lib else None
    return {"answer": explain(res), "library": lib,
            "sources": _dep_source(lib, ref) if lib else [], "missing_module": res}


def answer_compatible(library: str, dependency: str,
                      dep_version: str | None) -> dict:
    """Deterministic "which version works with" answer ({answer, sources} shape)."""
    res = compatible_versions(library, dependency, dep_version)
    return {"answer": explain(res), "library": library,
            "sources": _dep_source(library, res.get("tag")), "compat_lookup": res}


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


def answer_environment(subject: str, version: str | None) -> dict:
    """Deterministic environment-compatibility answer ({answer, sources} shape)."""
    res = check_environment(subject, version)
    return {"answer": explain(res), "library": subject,
            "sources": _dep_source(subject, res.get("ref")), "env_check": res}


def explain(result: dict) -> str:
    s = result.get("status")
    if s in ("error", "no_version", "not_found", "no_packaging", "no_tags"):
        return result["message"]
    if "providers" in result:  # dependency_source / missing-module result
        mod = result["module"]
        if not result["providers"]:
            libs = ", ".join(registry.libraries())
            return (f"`{mod}` is not a declared runtime dependency of the indexed "
                    f"libraries ({libs}). It may be an indirect dependency, or its "
                    f"import name may differ from its package name.")
        first = result["providers"][0]
        who = ", ".join(p["library"] for p in result["providers"])
        return (f"`{mod}` is a runtime dependency of **{who}** — it requires "
                f"`{first['match']}`. Install it: `pip install '{first['match']}'`.")
    if s in ("found", "none", "no_dependency") and "dependency" in result:
        lib, dep = result["library"], result["dependency"]
        dv = result.get("dep_version")
        how = "you have installed" if result.get("dep_version_source") == "installed" else "you asked about"
        if s == "no_dependency":
            return (f"{lib} does not declare a dependency on `{dep}` in any recent "
                    f"release, so any version should be fine with your `{dep}`.")
        if s == "none":
            nc = result.get("newest_constraint")
            tail = (f" The newest checked ({nc[0]}) requires `{dep}{nc[1]}`." if nc else "")
            return (f"No release of {lib} in the {result['scan_limit']} most recent "
                    f"checked accepts `{dep}` {dv} (the version {how}).{tail} "
                    f"Use an older {lib}, or a different {dep}.")
        where = "the latest release" if result["is_latest"] else \
            f"the newest compatible release (newer {lib} needs a newer `{dep}`)"
        return (f"Use {lib} **{result['version']}** with `{dep}` {dv} (the version "
                f"{how}) — it requires `{dep}{result['match']}`. That's {where}.")
    if s == "checked":
        lib, ver = result["library"], result["version"]
        issues = [c for c in result["checks"] if c["status"] != "ok"]
        if result["compatible"]:
            names = ", ".join(f"{c['name']} {c['installed']}" for c in result["checks"]
                              if c["status"] == "ok")
            return (f"Your environment is compatible with {lib} {ver}. "
                    f"All {len(result['checks'])} runtime dependencies are satisfied"
                    + (f" ({names})." if names else "."))
        lines = []
        for c in issues:
            if c["status"] == "missing":
                lines.append(f"- {c['name']}: not installed (needs `{c['req']}`)")
            elif c["status"] == "version_conflict":
                lines.append(f"- {c['name']}: {c['installed']} installed, "
                             f"but {lib} {ver} needs `{c['req']}`")
            else:
                lines.append(f"- {c['req']}: could not parse")
        ok_n = sum(1 for c in result["checks"] if c["status"] == "ok")
        return (f"Your environment is **not** fully compatible with {lib} {ver} "
                f"({ok_n}/{len(result['checks'])} satisfied). Issues:\n"
                + "\n".join(lines))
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
