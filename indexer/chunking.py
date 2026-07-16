"""Turn parsed sections into embedding-ready chunks with metadata.

Heading-aware: each chunk is prefixed with its heading path so it is
self-describing. Code fences are never split in half.
"""
import re

_FENCE = re.compile(r"^(```|~~~)")


def _split_blocks(body: str) -> list[str]:
    """Split body into blocks (paragraphs / whole code fences)."""
    blocks, buf, in_code = [], [], False
    for line in body.splitlines():
        if _FENCE.match(line.strip()):
            if not in_code:                 # opening fence: flush prose buffer
                if buf:
                    blocks.append("\n".join(buf).strip())
                    buf = []
                in_code = True
                buf.append(line)
            else:                           # closing fence: flush whole code block
                buf.append(line)
                blocks.append("\n".join(buf))
                buf = []
                in_code = False
            continue
        if in_code:
            buf.append(line)
        elif line.strip() == "":
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
        else:
            buf.append(line)
    if buf:
        blocks.append("\n".join(buf).strip() if not in_code else "\n".join(buf))
    return [b for b in blocks if b.strip()]


def _pack(blocks: list[str], max_chars: int) -> list[str]:
    """Greedily pack blocks into chunks under max_chars (never splitting a block)."""
    chunks, cur = [], ""
    for b in blocks:
        if cur and len(cur) + len(b) + 2 > max_chars:
            chunks.append(cur.strip())
            cur = b
        else:
            cur = f"{cur}\n\n{b}" if cur else b
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def chunk_sections(sections, base_meta: dict, max_chars: int, min_chars: int) -> list[dict]:
    chunks = []
    for sec in sections:
        head = " > ".join(sec["heading_path"])
        blocks = _split_blocks(sec["body"])
        for piece in _pack(blocks, max_chars):
            if len(piece) < min_chars and "```" not in piece:
                continue
            text = f"{head}\n\n{piece}" if head else piece
            chunks.append({
                **base_meta,
                "heading_path": head,
                "start_line": sec.get("start_line"),
                "text": text,
                "chunk_type": "code" if "```" in piece else "prose",
            })
    return chunks
