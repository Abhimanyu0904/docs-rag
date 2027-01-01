"""Dependency requirements: parsing + version resolution + routing."""
import pytest

from rag import dependency_info as di
from rag.routing import (is_dependency_question, parse_dependency_query,
                         is_environment_check, parse_compat_query, predicted_mode)
from indexer import git
from configs.settings import ROOT
from configs import registry


def test_parse_setup_py_install_requires():
    text = 'setup(\n  install_requires=[\n    "torch>=1.13.0",\n    "tqdm",\n  ],\n)\n'
    assert di._parse_setup_py(text) == ["torch>=1.13.0", "tqdm"]


def test_parse_pyproject_dependencies():
    text = '[project]\nname="x"\ndependencies = ["starlette>=0.46.0", "pydantic>=2.9.0"]\n'
    assert di._parse_pyproject(text) == ["starlette>=0.46.0", "pydantic>=2.9.0"]


def test_parse_setup_py_none_when_dynamic():
    assert di._parse_setup_py("setup(install_requires=get_reqs())") is None


# --- routing ---
def test_dependency_question_routes_and_parses():
    assert predicted_mode("What does peft depend on?") == "dependency"
    q = parse_dependency_query("Does peft work with torch?")
    assert q["subject"] == "peft" and q["dependency"] == "torch"


def test_version_in_dependency_query_is_extracted():
    q = parse_dependency_query("does peft 0.10.0 require torch")
    assert q["subject"] == "peft" and q["dependency"] == "torch" and q["version"] == "0.10.0"


def test_plain_requirements_has_no_dependency():
    q = parse_dependency_query("what are the dependencies of fastapi")
    assert q["subject"] == "fastapi" and q["dependency"] is None


def test_installed_version_question_not_treated_as_dependency():
    # "which version am I using" is metadata, not a deps query.
    assert predicted_mode("which version of pytorch am I using?") == "metadata"


# --- integration (needs tags) ---
def _has_tags(lib):
    cfg = registry.config_for(lib)
    if not cfg:
        return False
    d = (ROOT / cfg["local_path"]).resolve()
    return (d / ".git").exists() and bool(git.stable_release_tags(d))


@pytest.mark.skipif(not _has_tags("peft"), reason="peft tags not present")
def test_peft_requires_torch():
    r = di.requires("peft", "torch")
    assert r["status"] == "found" and r["depends_on"] and r["match"].startswith("torch")


@pytest.mark.skipif(not _has_tags("peft"), reason="peft tags not present")
def test_version_specific_requirements_differ_or_resolve():
    r = di.requirements("peft", "0.10")
    assert r["status"] == "found" and r["version"].startswith("0.10")


# --- environment compatibility ---
def test_environment_check_routes_and_not_metadata():
    assert predicted_mode("Is my environment compatible with peft?") == "environment"
    assert is_environment_check("will fastapi work in my environment")
    # "what version do I have installed" is a metadata question, not an env check.
    assert predicted_mode("what version of torch do I have installed?") == "metadata"


# --- compat: which version of X works with Y ---
def test_compat_routes_without_stealing_dependency_or_version():
    assert predicted_mode("which version of peft works with torch?") == "compat"
    assert predicted_mode("what peft version supports torch 2.0?") == "compat"
    # these must NOT become compat:
    assert predicted_mode("does peft work with torch?") == "dependency"
    assert predicted_mode("is peft compatible with torch?") == "dependency"
    assert predicted_mode("which version of pytorch added torch.compile?") == "version"


def test_parse_compat_query_extracts_subject_dep_version():
    q = parse_compat_query("what peft version supports torch 2.0?")
    assert q == {"subject": "peft", "dependency": "torch", "dep_version": "2.0"}
    q2 = parse_compat_query("which version of peft works with my installed torch?")
    assert q2["subject"] == "peft" and q2["dependency"] == "torch"
    assert parse_compat_query("how do I use torch with peft?") is None


def test_compat_followup_uses_the_new_version_not_the_context():
    # The rewriter prepends the prior turn ("torch 2.5"); the follow-up's 1.10 wins.
    rw = ("In the context of: which version of peft works with torch 2.5 "
          "(libraries: peft), what about torch 1.10?")
    assert parse_compat_query(rw)["dep_version"] == "1.10"


def test_dependency_followup_version_prefers_the_new_one():
    rw = ("In the context of: what does peft 0.10 require (libraries: peft), "
          "what about 0.5?")
    assert parse_dependency_query(rw)["version"] == "0.5"
    # A normal question keeps the first (subject) version.
    assert parse_dependency_query("what does peft 0.10 require?")["version"] == "0.10"


def test_compatible_versions_picks_newest_satisfying(monkeypatch):
    # Three fake releases with rising torch floors; target 1.10 → newest match is 0.1.
    fake = {
        "0.3.0": ["torch>=2.0"],
        "0.2.0": ["torch>=1.13"],
        "0.1.0": ["torch>=1.9"],
    }
    tags = [((0, 1, 0), "v0.1.0"), ((0, 2, 0), "v0.2.0"), ((0, 3, 0), "v0.3.0")]
    monkeypatch.setattr(di.git, "stable_release_tags", lambda d: tags)
    monkeypatch.setattr(di, "_read_at", lambda d, lib, ref: {
        "status": "found", "library": lib, "ref": ref,
        "version": ref.lstrip("v"), "requirements": fake[ref.lstrip("v")],
        "source_file": "setup.py"})
    r = di.compatible_versions("peft", "torch", "1.10")  # peft clone provides .git
    assert r["status"] == "found" and r["version"] == "0.1.0" and r["match"] == ">=1.9"
    # target 2.5 satisfies the newest (0.3.0, torch>=2.0)
    assert di.compatible_versions("peft", "torch", "2.5")["version"] == "0.3.0"
    # target 1.0 satisfies none → status "none"
    assert di.compatible_versions("peft", "torch", "1.0")["status"] == "none"


# --- missing module: "No module named X" ---
def test_missing_module_routes_and_resolves():
    assert predicted_mode("ModuleNotFoundError: No module named 'accelerate'") == "missing_module"
    # a real error-attribute question is NOT a missing-module question
    assert predicted_mode("module 'torch' has no attribute 'compile'") == "version"


def test_dependency_source_finds_provider(monkeypatch):
    monkeypatch.setattr(di.registry, "libraries", lambda: ["peft", "fastapi"])
    monkeypatch.setattr(di, "requirements", lambda lib, v=None: {
        "peft": {"status": "found", "requirements": ["torch>=1.13.0", "accelerate>=0.21.0"]},
        "fastapi": {"status": "found", "requirements": ["starlette>=0.40"]},
    }[lib])
    r = di.dependency_source("accelerate")
    assert r["status"] == "found"
    assert [p["library"] for p in r["providers"]] == ["peft"]
    assert r["providers"][0]["match"] == "accelerate>=0.21.0"
    assert di.dependency_source("requests")["status"] == "unknown"


def test_check_environment_evaluates_specifiers(monkeypatch):
    # A library whose only dep is satisfied by the installed 'packaging'.
    monkeypatch.setattr(di, "requirements", lambda lib, v=None: {
        "status": "found", "library": lib, "version": "1.0", "ref": "v1.0",
        "requirements": ["packaging>=1.0", "definitely-not-installed-xyz>=1.0"],
        "source_file": "setup.py"})
    r = di.check_environment("x")
    assert r["status"] == "checked" and r["compatible"] is False
    by = {c.get("name"): c["status"] for c in r["checks"]}
    assert by["packaging"] == "ok"
    assert by["definitely-not-installed-xyz"] == "missing"
