"""Version archaeology: binary-search introduction finder + precision gate."""
from pathlib import Path

import pytest

from rag import version_archaeology as va
from indexer import git
from configs.settings import ROOT
from configs import registry


def test_presence_pattern_gates_bare_leaf_by_distinctiveness():
    # Distinctive (underscored) leaf -> module-blind bare-leaf branch allowed.
    assert "^[[:space:]]*" in va._presence_pattern(
        "torch.nn.functional.scaled_dot_product_attention")
    # Short, common leaf -> no bare-leaf branch (would collide across modules).
    assert "^[[:space:]]*" not in va._presence_pattern("torch.special.expm1")
    # The dotted path is always matchable.
    assert "torch\\.special\\.expm1" in va._presence_pattern("torch.special.expm1")


def test_binary_search_finds_first_present_tag(monkeypatch):
    tags = [((i, 0, 0), f"v{i}.0.0") for i in range(10)]  # v0..v9 ascending

    # Simulate a symbol introduced at v4: present from index 4 onward.
    def fake_grep(repo_dir, ref, pattern, pathspecs):
        return 1 if int(ref[1:].split(".")[0]) >= 4 else 0

    monkeypatch.setattr(git, "grep_count_at", fake_grep)
    assert va._first_present("x", tags, "pat", None) == 4


def test_binary_search_never_present_returns_len(monkeypatch):
    tags = [((i, 0, 0), f"v{i}.0.0") for i in range(5)]
    monkeypatch.setattr(git, "grep_count_at", lambda *a, **k: 0)
    assert va._first_present("x", tags, "pat", None) == len(tags)


def test_unknown_library_errors():
    r = va.find_symbol_version("not_a_library", "foo.bar")
    assert r["status"] == "error"


def test_no_tags_message(monkeypatch, tmp_path):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(registry, "config_for",
                        lambda lib: {"library": lib, "local_path": str(tmp_path)})
    monkeypatch.setattr(va, "ROOT", Path("/"))
    monkeypatch.setattr(git, "stable_release_tags", lambda d: [])
    r = va.find_symbol_version("peft", "peft.LoraConfig")
    assert r["status"] == "no_tags"


# --- integration: real pytorch clone, skipped if absent ---
_PT = (ROOT / "pytorch" / ".git").exists()


@pytest.mark.skipif(not _PT, reason="pytorch clone with tags not present")
def test_torch_compile_introduced_in_2_0():
    r = va.find_symbol_version("pytorch", "torch.compile")
    assert r["status"] == "found" and r["introduced_in"] == "v2.0.0"


@pytest.mark.skipif(not _PT, reason="pytorch clone with tags not present")
def test_nonexistent_symbol_not_found():
    r = va.find_symbol_version("pytorch", "torch.frobnicate_nonexistent_xyz")
    assert r["status"] == "not_found"
