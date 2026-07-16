"""Parse + clean doc files into heading-aware sections.

Handles MyST-flavored markdown (what PyTorch uses), basic reStructuredText, and
Jupyter notebooks. Each section keeps its heading hierarchy (so chunks stay
self-describing) and the source line where it starts (for line-level citations).
"""
import re
import json
import frontmatter

# {role}`target` -> target   (e.g. {class}`torch.amp` -> torch.amp)
_ROLE = re.compile(r"\{[a-zA-Z]+\}`([^`]+)`")
# MyST line comment:  % something
_MYST_COMMENT = re.compile(r"^\s*%.*$")
# ATX heading:  ## Title
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
# Admonition fences:  :::{warning}  ...  :::
_ADMON_OPEN = re.compile(r"^:::+\{([a-zA-Z]+)\}\s*$")
_ADMON_CLOSE = re.compile(r"^:::+\s*$")


def _clean_markdown(body: str) -> list[tuple[int, str]]:
    """Cleaned (1-based body line number, text) pairs; drops autodoc noise."""
    lines = body.splitlines()
    out: list[tuple[int, str]] = []
    i = 0
    in_code = False
    code_fence = ""
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Drop {eval-rst} blocks entirely (Sphinx autodoc directives, no prose).
        if not in_code and stripped.startswith("```{eval-rst}"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                i += 1
            i += 1  # skip closing ```
            continue

        # Track normal code fences so we never edit code content.
        if not in_code and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_code = True
            code_fence = stripped[:3]
            line = re.sub(r"^(\s*)(```|~~~)\{[^}]*\}", r"\1\2", line)
            out.append((i + 1, line))
            i += 1
            continue
        if in_code:
            out.append((i + 1, line))
            if stripped.startswith(code_fence):
                in_code = False
            i += 1
            continue

        # --- outside code below: safe to rewrite ---
        if _MYST_COMMENT.match(line):
            i += 1
            continue
        m = _ADMON_OPEN.match(stripped)
        if m:
            out.append((i + 1, f"**{m.group(1).capitalize()}:**"))
            i += 1
            continue
        if _ADMON_CLOSE.match(stripped):
            i += 1
            continue

        out.append((i + 1, _ROLE.sub(r"\1", line)))
        i += 1
    return out


def _clean_rst(body: str) -> list[tuple[int, str]]:
    """Light rST cleanup: drop directive lines, keep prose + literal blocks."""
    out = []
    for i, line in enumerate(body.splitlines()):
        s = line.strip()
        if s.startswith(".. ") and "::" in s:   # directive, e.g. ".. automodule::"
            continue
        if s.startswith(":") and s.endswith(":") and len(s) < 30:  # field list noise
            continue
        out.append((i + 1, line))
    return out


def _notebook_to_markdown(text: str) -> str:
    """Flatten a .ipynb into markdown: md cells as-is, code cells as fences."""
    try:
        nb = json.loads(text)
    except Exception:
        return ""
    parts = []
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        src = src.strip()
        if not src:
            continue
        if cell.get("cell_type") == "markdown":
            parts.append(src)
        elif cell.get("cell_type") == "code":
            parts.append(f"```python\n{src}\n```")
    return "\n\n".join(parts)


def _sectionize(numbered: list[tuple[int, str]], offset: int,
                with_lines: bool) -> list[dict]:
    """Group cleaned (lineno, text) lines into heading-bounded sections."""
    sections: list[dict] = []
    stack: list[str] = []
    cur = {"heading_path": [], "body": "", "start_line": None}
    in_code = False
    for lineno, line in numbered:
        src_line = (offset + lineno) if with_lines else None
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            in_code = not in_code
        m = _HEADING.match(line) if not in_code else None
        if m:
            if cur["body"].strip():
                sections.append(cur)
            level, title = len(m.group(1)), m.group(2).strip()
            stack = stack[: level - 1] + [title]
            cur = {"heading_path": list(stack), "body": "", "start_line": src_line}
        else:
            if cur["start_line"] is None and s and with_lines:
                cur["start_line"] = src_line
            cur["body"] += line + "\n"
    if cur["body"].strip():
        sections.append(cur)
    return sections


def parse_file(text: str, ext: str, title_fallback: str) -> list[dict]:
    """Split a doc file into sections.

    Returns: [{"heading_path": [..], "body": str, "start_line": int|None}, ...]
    """
    if ext == ".ipynb":
        # Notebook line numbers don't map to a readable anchor -> no line cites.
        numbered = _clean_markdown(_notebook_to_markdown(text))
        sections = _sectionize(numbered, offset=0, with_lines=False)
    else:
        post = frontmatter.loads(text)
        body = post.content
        # Frontmatter shifts line numbers; find where the body starts in the file.
        idx = text.find(body) if body else -1
        offset = text[:idx].count("\n") if idx > 0 else 0
        cleaner = _clean_rst if ext == ".rst" else _clean_markdown
        numbered = cleaner(body)
        sections = _sectionize(numbered, offset=offset, with_lines=True)

    # If a file had no headings at all, give it the filename as a title.
    if sections and not any(sec["heading_path"] for sec in sections):
        for sec in sections:
            sec["heading_path"] = [title_fallback]
    return sections
