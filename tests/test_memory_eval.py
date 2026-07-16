"""Memory eval: replay multi-turn cases and check the follow-up rewrite (no LLM).

For each case we simulate the turns through the rewrite logic and assert that turns
marked `requires_rewrite` are rewritten and carry their `required_rewritten_terms`.
This is the MVP memory eval — it validates the deterministic rewriting that drives
retrieval on follow-ups, without running generation.
"""
import json
from pathlib import Path

import pytest

from configs.settings import ROOT
from rag.conversation_context import rewrite_followup_question
from rag.conversation_store import Message

DATASET = ROOT / "evals" / "memory.jsonl"


def _cases():
    return [json.loads(l) for l in DATASET.read_text().splitlines() if l.strip()]


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["id"])
def test_memory_followup_rewrite(case):
    history: list[Message] = []
    for turn in case["turns"]:
        libs = turn.get("expected_libraries", [])
        rw = rewrite_followup_question(turn["question"], history, libs)
        if turn.get("requires_rewrite"):
            assert rw["was_rewritten"], f"{case['id']}: expected rewrite"
            rqt = rw["rewritten_question"].lower()
            for term in turn.get("required_rewritten_terms", []):
                assert term.lower() in rqt, f"{case['id']}: '{term}' missing in rewrite"
        # record the (original) turn into history for the next follow-up
        history.append(Message("x", "c", "user", turn["question"], None, "t"))
        history.append(Message("x", "c", "assistant", "(answer)", "rag", "t"))


def test_memory_dataset_loads():
    cases = _cases()
    assert len(cases) >= 2
    assert all("turns" in c and len(c["turns"]) >= 2 for c in cases)
