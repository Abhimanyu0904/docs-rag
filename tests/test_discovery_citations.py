"""Doc-file filtering and citation URL building (pure functions)."""
from indexer.discovery import is_doc_file
from indexer.repo_metadata import github_url

CFG = {"doc_paths": ["docs/source"]}
DEFAULTS = {"include_exts": [".md", ".rst", ".ipynb"],
            "exclude_globs": ["**/_static/**", "**/.ipynb_checkpoints/**"]}


def test_is_doc_file_accepts_valid_docs():
    assert is_doc_file("docs/source/amp.md", CFG, DEFAULTS)
    assert is_doc_file("docs/source/notes/x.rst", CFG, DEFAULTS)
    assert is_doc_file("docs/source/tutorial.ipynb", CFG, DEFAULTS)


def test_is_doc_file_rejects_wrong_ext():
    assert not is_doc_file("docs/source/logo.png", CFG, DEFAULTS)
    assert not is_doc_file("docs/source/conf.py", CFG, DEFAULTS)


def test_is_doc_file_respects_doc_paths():
    assert not is_doc_file("test/other.md", CFG, DEFAULTS)
    assert not is_doc_file("README.md", CFG, DEFAULTS)


def test_is_doc_file_respects_excludes():
    assert not is_doc_file("docs/source/_static/x.md", CFG, DEFAULTS)
    assert not is_doc_file("docs/source/.ipynb_checkpoints/x.ipynb", CFG, DEFAULTS)


def test_github_url_without_line():
    u = github_url("pytorch/pytorch", "abc123", "docs/source/amp.md")
    assert u == "https://github.com/pytorch/pytorch/blob/abc123/docs/source/amp.md"
    assert "#L" not in u


def test_github_url_with_line():
    u = github_url("pytorch/pytorch", "abc123", "docs/source/amp.md", line=79)
    assert u.endswith("/docs/source/amp.md#L79")
