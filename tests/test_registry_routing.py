"""Registry (data-driven library config) + query routing logic.

These read the real configs/repos.yaml (committed config: pytorch + fastapi).
"""
from configs import registry
from rag.retrieval import detect_libraries, _symbol_candidates
from rag import routing


# --- registry ---

def test_registry_libraries_present():
    libs = registry.libraries()
    assert "pytorch" in libs and "fastapi" in libs


def test_registry_per_library_fields():
    assert registry.package_for("pytorch") == "torch"
    assert registry.display_for("pytorch") == "PyTorch"
    assert registry.symbol_prefixes("pytorch") == ["torch."]
    assert registry.symbol_prefixes("fastapi") == []          # no autodoc symbols
    assert registry.display_for("fastapi") == "FastAPI"


def test_aliases_include_library_name():
    amap = registry.aliases_map()
    assert "torch" in amap["pytorch"] and "pytorch" in amap["pytorch"]
    assert "fastapi" in amap["fastapi"]


# --- library detection / routing ---

def test_detect_libraries_routes_correctly():
    assert detect_libraries("how do I save a pytorch model?") == ["pytorch"]
    assert detect_libraries("fastapi dependency injection") == ["fastapi"]
    assert detect_libraries("what is uvicorn?") == ["fastapi"]
    assert detect_libraries("how do I write unit tests?") == []   # -> search all
    # PEFT is named by its expansion and its signature method, not just "peft".
    assert detect_libraries("wrap a model for parameter-efficient fine-tuning") == ["peft"]
    assert detect_libraries("create a LoRA adapter") == ["peft"]


def test_symbol_candidates_with_prefixes():
    cands = _symbol_candidates("torch.save and nn.Conv2d", ["torch."])
    assert "torch.save" in cands
    assert "nn.Conv2d" in cands
    assert "torch.nn.Conv2d" in cands           # prefix-expanded


# --- metadata vs rag routing ---

def test_metadata_question_detection():
    assert routing.is_metadata_question("what commit are the docs from?")
    assert routing.is_metadata_question("what version of pytorch is installed?")
    assert not routing.is_metadata_question("how do I save and load a model?")


def test_repo_vs_installed_vs_compare_intent():
    assert routing.is_repo_intent("what version is in the github repo?")
    assert not routing.is_installed_intent("what version is in the github repo?")
    assert routing.is_installed_intent("what pytorch version am I using locally?")
    assert routing.is_compare_intent("is the repo the same as my installed version?")


def test_freshness_question_detection():
    assert routing.is_freshness_question("are my docs up to date?")
    assert routing.is_freshness_question("is my index stale?")
    assert not routing.is_freshness_question("what commit are the docs from?")


def test_library_for_question_uses_aliases():
    assert routing.library_for_question("what version of fastapi is indexed?") == "fastapi"
