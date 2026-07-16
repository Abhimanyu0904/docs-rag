"""Local git helpers. Runs against the real ./pytorch clone when present."""
import subprocess

import pytest

from configs.settings import ROOT
from indexer import git

PYTORCH = ROOT / "pytorch"
pytestmark = pytest.mark.skipif(not PYTORCH.exists(),
                                reason="./pytorch clone not present")


def test_commit_hash_and_branch():
    h = git.commit_hash(PYTORCH)
    assert isinstance(h, str) and len(h) == 40
    assert git.current_branch(PYTORCH)


def test_is_dirty_returns_bool():
    assert isinstance(git.is_dirty(PYTORCH), bool)


def test_diff_doc_files_parses_changes():
    new = git.commit_hash(PYTORCH)
    old = subprocess.check_output(
        ["git", "-C", str(PYTORCH), "rev-parse", "HEAD~200"]).decode().strip()
    changes = git.diff_doc_files(PYTORCH, old, new, ["docs/source"])
    assert isinstance(changes, list)
    for c in changes:
        assert set(c) == {"status", "path", "old_path"}
        assert c["status"] in {"A", "M", "D", "R"}
        assert c["path"].startswith("docs/source")


def test_diff_doc_files_empty_for_same_commit():
    h = git.commit_hash(PYTORCH)
    assert git.diff_doc_files(PYTORCH, h, h, ["docs/source"]) == []
