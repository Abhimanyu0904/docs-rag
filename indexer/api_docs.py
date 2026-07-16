"""Extract real API reference content from Sphinx autodoc directives.

PyTorch's API docs (signatures + docstrings of torch.save, nn.Conv2d, ...) are
generated at build time from directives like `.. autofunction:: save` inside
``{eval-rst}`` blocks. Plain markdown parsing drops them, so the index would have
the guides but none of the actual API reference.

This module finds those directives, resolves each symbol against the *installed*
package via introspection (no Sphinx build needed), and returns API chunks made of
the real signature + docstring. Citations point to the doc page that declares the
symbol (commit-pinned).

Note: introspection reads the installed package (e.g. torch 2.12.0). For stable
APIs this matches the repo docs closely; the citation is still the repo doc file.
"""
import re
import inspect
import importlib
import warnings
from functools import lru_cache

# directive -> symbol name (autofunction/autoclass/automethod/autodata/autoattribute)
_NAMED = re.compile(r"^\.\.\s+(auto(?:function|class|method|data|attribute))::\s+([\w\.~]+)")
# context setters
_CTX = re.compile(r"^\.\.\s+(?:py:)?(?:currentmodule|module|automodule)::\s+([\w\.]+)")
# autosummary block start
_AUTOSUMMARY = re.compile(r"^\.\.\s+autosummary::")
# any other directive line (ends a list / option lines)
_DIRECTIVE = re.compile(r"^\.\.\s+[\w:]+::")
_OPTION = re.compile(r"^\s*:[\w-]+:")          # :toctree: generated, :members:, ...
_FENCE = re.compile(r"^(```|~~~)")


def _rst_blocks(text: str, ext: str) -> list[tuple[int, str]]:
    """Return (first_content_file_line, rST text) blocks to scan.

    For .rst the whole file is rST; for .md only the ``{eval-rst}`` fenced blocks.
    Line numbers are 1-based file lines, so directive citations are exact.
    """
    if ext == ".rst":
        return [(1, text)]
    blocks, buf, in_block, base = [], [], False, 0
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if not in_block and s.startswith("```{eval-rst}"):
            in_block, buf, base = True, [], i + 2  # content starts next line
            continue
        if in_block and _FENCE.match(s):
            blocks.append((base, "\n".join(buf)))
            in_block = False
            continue
        if in_block:
            buf.append(line)
    if in_block and buf:
        blocks.append((base, "\n".join(buf)))
    return blocks


def extract_symbols(text: str, ext: str) -> list[dict]:
    """Return [{"qualname", "line"}] for symbols declared by autodoc directives.

    `line` is the 1-based file line of the declaring directive (for citations).
    """
    symbols: list[dict] = []
    seen: set[str] = set()

    def add(name: str, current_module: str | None, line: int):
        name = name.lstrip("~").strip()
        if not name:
            return
        # autodoc names are relative to the current module unless already dotted
        # into an importable path. Try qualified first, then bare.
        candidates = []
        if current_module and not name.startswith(current_module + "."):
            candidates.append(f"{current_module}.{name}")
        candidates.append(name)
        for q in candidates:
            if q not in seen:
                seen.add(q)
                symbols.append({"qualname": q, "line": line})

    # currentmodule persists across {eval-rst} blocks within a page (Sphinx does
    # not reset it per directive), so track it across the whole file.
    current_module = None
    for base_line, block in _rst_blocks(text, ext):
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            file_line = base_line + i
            line = lines[i]
            m = _CTX.match(line.strip())
            if m:
                current_module = m.group(1)
                i += 1
                continue
            m = _NAMED.match(line.strip())
            if m:
                add(m.group(2), current_module, file_line)
                i += 1
                continue
            if _AUTOSUMMARY.match(line.strip()):
                summary_line = file_line
                i += 1
                while i < len(lines):
                    ln = lines[i]
                    if ln.strip() == "":
                        i += 1
                        continue
                    if not ln[:1].isspace():        # back to column 0 -> block ended
                        break
                    if not _OPTION.match(ln):        # skip :toctree:/:nosignatures:
                        add(ln.strip(), current_module, summary_line)
                    i += 1
                continue
            i += 1
    return symbols


@lru_cache(maxsize=4096)
def resolve(qualname: str):
    """Resolve a dotted name to a live object via import + getattr. None on failure."""
    parts = qualname.split(".")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for split in range(len(parts) - 1, 0, -1):
            modname = ".".join(parts[:split])
            attrs = parts[split:]
            try:
                obj = importlib.import_module(modname)
            except Exception:
                continue
            try:
                for a in attrs:
                    obj = getattr(obj, a)
                return obj
            except Exception:
                continue
    return None


def _signature(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (ValueError, TypeError):
        return ""


def api_text(qualname: str, obj, max_chars: int) -> str | None:
    """Build 'symbol(signature)\\n\\ndocstring' text. None if nothing useful."""
    doc = inspect.getdoc(obj) or ""
    sig = _signature(obj)
    if not doc and not sig:
        return None
    header = f"{qualname}{sig}" if sig else qualname
    body = doc.strip()
    if len(body) > max_chars:
        body = body[:max_chars].rsplit("\n", 1)[0] + "\n…(docstring truncated)"
    return f"{header}\n\n{body}" if body else header


def extract_api_chunks(text: str, ext: str, base_meta: dict,
                       max_chars: int) -> list[dict]:
    """Return API chunks (one per resolvable documented symbol) for one doc file."""
    chunks = []
    for sym in extract_symbols(text, ext):
        qualname = sym["qualname"]
        obj = resolve(qualname)
        if obj is None:
            continue
        body = api_text(qualname, obj, max_chars)
        if not body:
            continue
        chunks.append({
            **base_meta,
            "heading_path": f"API Reference > {qualname}",
            "symbol": qualname,
            "start_line": sym["line"],
            "text": body,
            "chunk_type": "api",
            "source_type": "api",
        })
    return chunks
