"""Autodoc extraction: directive parsing, currentmodule, autosummary, line numbers.

Uses stdlib symbols (json, os) so the test needs no torch and stays fast.
"""
from indexer.api_docs import extract_symbols, resolve, api_text


def test_autofunction_with_currentmodule_across_blocks():
    # currentmodule and autofunction in SEPARATE eval-rst blocks (PyTorch's style).
    text = ("```{eval-rst}\n.. currentmodule:: json\n```\n\n"
            "```{eval-rst}\n.. autofunction:: dumps\n```\n")
    syms = extract_symbols(text, ".md")
    quals = {s["qualname"] for s in syms}
    assert "json.dumps" in quals
    # exact file line of the directive (line 6) -> for line-level citations
    line = next(s["line"] for s in syms if s["qualname"] == "json.dumps")
    assert line == 6


def test_autosummary_list_parsing():
    text = ("```{eval-rst}\n.. currentmodule:: os\n\n"
            ".. autosummary::\n    :toctree: generated\n\n"
            "    getcwd\n    getpid\n```\n")
    quals = {s["qualname"] for s in extract_symbols(text, ".md")}
    assert "os.getcwd" in quals
    assert "os.getpid" in quals


def test_resolve_real_and_missing():
    assert resolve("json.dumps") is not None
    assert resolve("os.path.join") is not None
    assert resolve("definitely.not.a.real.symbol") is None


def test_api_text_has_signature_and_doc():
    obj = resolve("json.dumps")
    txt = api_text("json.dumps", obj, 4000)
    assert txt.startswith("json.dumps(")        # signature line
    assert "Serialize" in txt or "JSON" in txt   # docstring body


def test_rst_file_whole_is_scanned():
    text = ".. currentmodule:: json\n\n.. autofunction:: loads\n"
    quals = {s["qualname"] for s in extract_symbols(text, ".rst")}
    assert "json.loads" in quals
