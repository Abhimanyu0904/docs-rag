"""Parsing: heading sections, source-line tracking, notebooks, code-fence safety."""
import json

from indexer.parsing import parse_file


def test_markdown_sections_and_line_numbers():
    text = "# Title\n\nIntro para.\n\n## Sub\n\nSecond para.\n"
    secs = parse_file(text, ".md", "fallback")
    assert [s["heading_path"] for s in secs] == [["Title"], ["Title", "Sub"]]
    assert secs[0]["start_line"] == 1      # "# Title"
    assert secs[1]["start_line"] == 5      # "## Sub"
    assert "Intro para." in secs[0]["body"]


def test_frontmatter_offsets_line_numbers():
    text = "---\ntitle: X\n---\n# Heading\n\nBody.\n"
    secs = parse_file(text, ".md", "fb")
    # "# Heading" is the 4th physical line of the file.
    assert secs[0]["heading_path"] == ["Heading"]
    assert secs[0]["start_line"] == 4


def test_eval_rst_block_dropped_from_prose():
    text = "# H\n\n```{eval-rst}\n.. autofunction:: torch.save\n```\n\nReal prose.\n"
    secs = parse_file(text, ".md", "fb")
    body = secs[0]["body"]
    assert "Real prose." in body
    assert "autofunction" not in body       # autodoc noise stripped


def test_heading_inside_code_fence_is_not_a_heading():
    text = "# Real\n\n```\n# not a heading\n```\n"
    secs = parse_file(text, ".md", "fb")
    assert len(secs) == 1
    assert "# not a heading" in secs[0]["body"]


def test_notebook_flattening():
    nb = {"cells": [
        {"cell_type": "markdown", "source": ["# Quickstart\n", "\n", "Trains a model."]},
        {"cell_type": "code", "source": ["import torch\n", "x = 1"]},
    ]}
    secs = parse_file(json.dumps(nb), ".ipynb", "fb")
    assert secs[0]["heading_path"] == ["Quickstart"]
    assert secs[0]["start_line"] is None     # notebooks get no line anchor
    body = secs[0]["body"]
    assert "Trains a model." in body
    assert "```python" in body and "import torch" in body


def test_file_with_no_headings_uses_fallback_title():
    secs = parse_file("Just some text, no headings here.\n", ".md", "myfile")
    assert secs and all(s["heading_path"] == ["myfile"] for s in secs)
