"""Version archaeology: binary-search introduction finder + precision gate."""
from pathlib import Path

import pytest

from rag import version_archaeology as va
from rag.routing import extract_symbol
from indexer import git
from configs.settings import ROOT
from configs import registry


def test_diagnosis_compares_installed_to_introduced():
    base = {"package": "torch", "introduced_in": "v2.0.0", "present_in_latest": True}
    assert "predates" in va._diagnosis({**base, "installed_version": "1.13.0"})
    assert "includes it" in va._diagnosis({**base, "installed_version": "2.5.0"})
    assert "isn't installed" in va._diagnosis({**base, "installed_version": None})
    removed = {"package": "torch", "introduced_in": "v2.0.0",
               "present_in_latest": False, "installed_version": "2.5.0"}
    assert "gone from the latest" in va._diagnosis(removed)


def test_extract_symbol_qualifies_with_module_named_in_error():
    # A pasted traceback names the module — keep it, don't drop to a bare word.
    assert extract_symbol(
        "AttributeError: module 'torch' has no attribute 'compile'") == "torch.compile"
    assert extract_symbol(
        "ImportError: cannot import name 'LoraConfig' from 'peft'") == "peft.LoraConfig"
    # No module in the error -> bare name (qualified later via library prefixes).
    assert extract_symbol("has no attribute 'symeig'", "pytorch") == "torch.symeig"


def test_extract_symbol_followup_prefers_the_new_symbol():
    # Rewrite prepends the prior symbol; the follow-up's symbol (last) wins.
    rw = ("In the context of: which version introduced torch.compile "
          "(libraries: pytorch), what about torch.save?")
    assert extract_symbol(rw) == "torch.save"
    # A normal single question still picks the most specific (longest) symbol.
    assert extract_symbol("when was torch.nn.functional.scaled_dot_product_attention "
                          "added?") == "torch.nn.functional.scaled_dot_product_attention"


def test_module_specs_targets_the_resolving_module_file():
    leaf, specs = va._module_specs(
        "torch.nn.functional.scaled_dot_product_attention", "torch")
    assert leaf == "scaled_dot_product_attention"
    assert "torch/nn/functional.py" in specs
    assert "torch/nn/functional/__init__.py" in specs
    # A bare leaf resolves against the package's top-level module.
    leaf, specs = va._module_specs("APIRouter", "fastapi")
    assert leaf == "APIRouter"
    assert "fastapi/__init__.py" in specs and "src/fastapi/__init__.py" in specs


def test_module_pattern_trusts_bare_ref_only_for_classlike_names():
    # CamelCase class -> any bare reference in the module file counts (catches
    # multi-line parenthesized re-exports).
    assert "|(^|[^A-Za-z0-9_.])LoraConfig" in va._module_pattern("LoraConfig")
    # lowercase function -> must be def/class/export, no bare-reference branch.
    assert "(^|[^A-Za-z0-9_.])compile" not in va._module_pattern("compile")
    assert "(def|class) compile" in va._module_pattern("compile")


def test_patterns_have_no_backslash_b():
    # git grep -E (POSIX ERE) does not support \b; a stray one matches nothing.
    assert r"\b" not in va._module_pattern("scaled_dot_product_attention")
    assert r"\b" not in va._docs_pattern("torch.compile")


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


# --- integration: real clones, skipped unless the clone has release tags ---
def _has_tags(lib):
    cfg = registry.config_for(lib)
    if not cfg:
        return False
    d = (ROOT / cfg["local_path"]).resolve()
    return (d / ".git").exists() and bool(git.stable_release_tags(d))


@pytest.mark.skipif(not _has_tags("pytorch"), reason="pytorch tags not present")
def test_torch_compile_introduced_in_2_0():
    r = va.find_symbol_version("pytorch", "torch.compile")
    assert r["status"] == "found" and r["introduced_in"] == "v2.0.0"


@pytest.mark.skipif(not _has_tags("pytorch"), reason="pytorch tags not present")
def test_nonexistent_symbol_not_found():
    r = va.find_symbol_version("pytorch", "torch.frobnicate_nonexistent_xyz")
    assert r["status"] == "not_found"


@pytest.mark.skipif(not _has_tags("peft"), reason="peft tags not present")
def test_peft_lora_config_is_early_top_level_export():
    # LoraConfig has been importable as peft.LoraConfig since the first release.
    r = va.find_symbol_version("peft", "peft.LoraConfig")
    assert r["status"] == "found" and r["introduced_in"].endswith("0.0.1")
