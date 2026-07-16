"""Add-library: input resolution + doc-path auto-detection."""
import pytest

from configs.settings import ROOT
from indexer.add_library import resolve_input, detect_doc_paths


def test_resolve_known_name():
    assert resolve_input("langchain") == {"library": "langchain",
                                          "repo": "langchain-ai/langchain"}
    assert resolve_input("vue")["repo"] == "vuejs/docs"        # name != repo name


def test_resolve_owner_repo_and_url():
    assert resolve_input("pallets/flask") == {"library": "flask",
                                              "repo": "pallets/flask"}
    assert resolve_input("https://github.com/pallets/flask") == {
        "library": "flask", "repo": "pallets/flask"}
    assert resolve_input("https://github.com/pallets/flask.git")["repo"] == "pallets/flask"


def test_resolve_unknown_raises():
    with pytest.raises(ValueError):
        resolve_input("not-a-real-library-xyz")


def test_detect_doc_paths_prefers_specific_dir():
    # Existing clones: most-specific candidate wins (not the broad docs/ parent).
    pt = ROOT / "pytorch"
    fa = ROOT / "fastapi"
    if pt.exists():
        assert detect_doc_paths(pt) == ["docs/source"]
    if fa.exists():
        assert detect_doc_paths(fa) == ["docs/en/docs"]   # not docs/ (translations)


def test_detect_doc_paths_empty_when_none(tmp_path):
    assert detect_doc_paths(tmp_path) == []
