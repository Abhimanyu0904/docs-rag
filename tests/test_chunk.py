"""Chunking: metadata propagation, code-fence integrity, heading prefix."""
from indexer.chunking import chunk_sections, _split_blocks


def test_chunk_carries_metadata_and_start_line():
    sections = [{"heading_path": ["A", "B"], "body": "Some prose here.",
                 "start_line": 12}]
    chunks = chunk_sections(sections, {"library": "pytorch"}, 2400, 10)
    assert len(chunks) == 1
    c = chunks[0]
    assert c["library"] == "pytorch"
    assert c["heading_path"] == "A > B"
    assert c["start_line"] == 12
    assert c["text"].startswith("A > B")        # heading-prefixed
    assert c["chunk_type"] == "prose"


def test_code_chunk_type_detected():
    sections = [{"heading_path": ["X"], "body": "```py\nprint(1)\n```",
                 "start_line": 1}]
    chunks = chunk_sections(sections, {}, 2400, 5)
    assert any(c["chunk_type"] == "code" and "```" in c["text"] for c in chunks)


def test_split_blocks_keeps_code_fence_whole():
    body = "Intro paragraph.\n\n```python\nline1\nline2\nline3\n```\n\nOutro."
    blocks = _split_blocks(body)
    code = [b for b in blocks if b.startswith("```")]
    assert len(code) == 1
    assert "line1" in code[0] and "line2" in code[0] and "line3" in code[0]


def test_tiny_prose_chunks_dropped():
    sections = [{"heading_path": ["H"], "body": "hi", "start_line": 1}]
    # min_chars high -> the trivial 'hi' chunk is dropped (no code fence)
    chunks = chunk_sections(sections, {}, 2400, 50)
    assert chunks == []
