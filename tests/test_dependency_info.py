"""Dependency requirements: parsing + version resolution + routing."""
import pytest

from rag import dependency_info as di
from rag.routing import (is_dependency_question, parse_dependency_query,
                         is_environment_check, predicted_mode)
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
