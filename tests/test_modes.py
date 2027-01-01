"""Answer modes: validation, deterministic auto-routing, planning, coverage, traces, API.

No Ollama: routing/planning/coverage/traces are deterministic; API tests use the
metadata path (no LLM). The thinking-retrieval test loads local models but not the LLM.
"""
import json

import pytest
from fastapi.testclient import TestClient

from configs.settings import ROOT
from rag.modes import validate_mode, choose_mode, classify_task_type, decide_mode
from rag.planner import make_plan
from rag.agent import check_coverage
from rag import traces

ROUTING = ROOT / "evals" / "mode_routing.jsonl"


# --- validation + routing ---

def test_validate_mode():
    assert validate_mode("auto") == "auto"
    assert validate_mode(None) == "auto"
    assert validate_mode("Simple") == "simple"
    with pytest.raises(ValueError):
        validate_mode("bogus")


@pytest.mark.parametrize("case", [json.loads(l) for l in ROUTING.read_text().splitlines() if l.strip()],
                         ids=lambda c: c["id"])
def test_auto_routing(case):
    assert choose_mode(case["question"])["mode_used"] == case["expected_mode"]


def test_explicit_mode_overrides_router():
    d = decide_mode("Compare torch.save and torch.load.", "simple")
    assert d["mode_used"] == "simple" and d["reason"] == "explicit"


# --- planning ---

def test_planner_comparison_has_per_aspect_steps():
    p = make_plan("Compare torch.save and torch.load.", "comparison", ["pytorch"])
    labels = [a["label"] for a in p["aspects"]]
    assert "torch.save" in labels and "torch.load" in labels
    assert sum(1 for s in p["steps"] if s["tool"] == "get_symbol_docs") >= 2
    assert p["steps"][-1]["tool"] == "generate_answer"


def test_planner_multistep_one_aspect_per_action():
    p = make_plan("How do I train, save, and reload a PEFT adapter?",
                  "multi_step_how_to", ["peft"])
    assert len(p["aspects"]) >= 3


# --- coverage ---

def test_check_coverage_marks_missing():
    aspects = [{"label": "torch.save", "symbol": "torch.save"},
               {"label": "when to use each", "symbol": None}]
    sources = [{"id": "c1", "text": "torch.save writes a file", "meta": {"symbol": "torch.save"}}]
    cov = check_coverage(aspects, sources)
    assert "torch.save" in cov["covered"]
    assert "when to use each" in cov["missing"]
    assert cov["evidence_by_aspect"]["torch.save"] == ["c1"]


# --- traces ---

def test_simple_and_thinking_trace_shapes(tmp_path, monkeypatch):
    monkeypatch.setattr(traces, "TRACES_LOG", tmp_path / "traces.jsonl")
    pool = [{"id": "a", "source": "dense", "rerank_score": 0.9, "meta": {}},
            {"id": "b", "source": "bm25", "rerank_score": 0.7, "meta": {}}]
    st = traces.simple_trace("q", ["pytorch"], ["torch.save"], pool, pool[:1], 1200.0)
    assert st["mode"] == "simple" and st["candidate_counts"]["merged"] == 2
    assert st["max_rerank_score"] == 0.9
    traces.write_trace(st)
    assert (tmp_path / "traces.jsonl").read_text().strip()           # written
    tt = traces.thinking_trace("q", "comparison", {"aspects": []}, [], {}, pool, 5000.0)
    assert tt["mode"] == "thinking" and "trace_id" in tt
    assert "candidate_counts" in traces.summary(st)


# --- thinking retrieval (local models, no LLM) ---

def test_thinking_short_circuits_every_deterministic_route(monkeypatch):
    """Thinking must honor ALL deterministic routes, not just metadata/freshness —
    a multi-library question like "is peft compatible with torch" is routed to
    Thinking by decide_mode but must still answer deterministically (regression)."""
    from rag import agent
    import pipeline
    monkeypatch.setattr(pipeline, "_deterministic",
                        lambda q, libs: ("peft", {"mode": "dependency", "answer": "x",
                                                  "sources": [], "library": "peft"}))
    res = agent.thinking_answer("is peft compatible with torch?", store=None)
    assert res["mode"] == "dependency" and res["task_type"] == "dependency"


@pytest.mark.skipif(not (ROOT / ".chroma").exists(), reason="no chroma index")
def test_thinking_retrieval_runs_per_aspect():
    from rag.store import Store
    from rag.agent import _retrieve_thinking
    store = Store()
    if store.count() == 0:
        pytest.skip("empty index")
    r = _retrieve_thinking("Compare torch.save and torch.load.", store,
                           "Compare torch.save and torch.load.", ["pytorch"])
    assert r["task_type"] == "comparison"
    assert len(r["plan"]["aspects"]) >= 2
    assert len(r["tool_calls"]) >= 2                                 # one per aspect
    assert "required_aspects" in r["coverage"]


# --- API ---

@pytest.fixture
def client(tmp_path, monkeypatch):
    import app.api as api
    from rag.conversation_store import SQLiteConversationStore
    monkeypatch.setattr(api, "mem", SQLiteConversationStore(tmp_path / "m.sqlite3"))
    monkeypatch.setattr(api, "QUERY_LOG", tmp_path / "q.log")
    return TestClient(api.app)


def test_api_rejects_invalid_mode(client):
    r = client.post("/ask", json={"question": "hi", "mode": "bogus"})
    assert r.status_code == 422


_HAS_META = (ROOT / ".metadata" / "repos.json").exists()


@pytest.mark.skipif(not _HAS_META, reason="no repos.json")
def test_api_response_includes_mode_fields(client):
    # A metadata question is answered deterministically — report that, not the
    # router's moot simple/thinking choice.
    r = client.post("/ask", json={"question": "what commit are the pytorch docs from?",
                                  "mode": "auto"}).json()
    assert r["mode_requested"] == "auto"
    assert r["mode_used"] == "deterministic"
    assert r["task_type"] == "metadata"


def test_api_deterministic_route_wins_over_thinking(client):
    # "is peft compatible with torch" is multi-library, so decide_mode sends it to
    # thinking — but the dependency route must still win over the HTTP path. The
    # route is set before any git lookup, so this holds without a peft clone.
    r = client.post("/ask", json={"question": "is peft compatible with torch?",
                                  "mode": "auto"}).json()
    assert r["mode"] == "dependency"


@pytest.mark.skipif(not _HAS_META, reason="no repos.json")
def test_stream_meta_includes_mode_used(client):
    # Deterministic (metadata) even though mode=simple was requested.
    with client.stream("POST", "/ask/stream",
                       json={"question": "what branch is indexed?", "mode": "simple"}) as s:
        metas = [json.loads(line[6:]) for line in s.iter_lines()
                 if line.startswith("data: ") and '"meta"' in line]
    assert metas and metas[0]["mode_used"] == "deterministic"
