"""API memory wiring. Uses metadata questions (deterministic, NO Ollama) + CRUD.

The metadata path (e.g. "what commit…") is answered without the LLM, so the full
conversation flow (auto-create, save user+assistant, persist sources, log fields,
rewrite metadata) is exercised without requiring Ollama.
"""
import json

import pytest
from fastapi.testclient import TestClient

import app.api as api
from rag.conversation_store import SQLiteConversationStore
from configs.settings import ROOT

_HAS_META = (ROOT / ".metadata" / "repos.json").exists()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "mem", SQLiteConversationStore(tmp_path / "m.sqlite3"))
    monkeypatch.setattr(api, "QUERY_LOG", tmp_path / "queries.log")
    return TestClient(api.app)


def test_conversation_crud_endpoints(client):
    cid = client.post("/conversations").json()["id"]
    assert any(c["id"] == cid for c in client.get("/conversations").json()["conversations"])
    assert client.get(f"/conversations/{cid}").json()["conversation"]["id"] == cid
    assert client.delete(f"/conversations/{cid}").json()["deleted"] == cid
    assert client.get(f"/conversations/{cid}").status_code == 404


def test_prepare_memory_creates_conversation_and_saves_user(client):
    q = api.Query(question="what is a tensor in pytorch?")
    m = api._prepare_memory(q)
    assert m["conversation_id"]
    msgs = api.mem.get_messages(m["conversation_id"])
    assert msgs and msgs[-1].role == "user"


def test_prepare_memory_rewrites_followup(client):
    conv = api.mem.create_conversation()
    api.mem.add_message(conv.id, "user", "How do I save a PyTorch model checkpoint?")
    api.mem.add_message(conv.id, "assistant", "Use torch.save().", "rag")
    q = api.Query(question="how do I load it again?", conversation_id=conv.id)
    m = api._prepare_memory(q)
    assert m["rewrite"]["was_rewritten"] is True
    assert "checkpoint" in m["retrieval_question"].lower()
    assert m["conversation_context"].startswith("Previous conversation:")


@pytest.mark.skipif(not _HAS_META, reason="no .metadata/repos.json")
def test_ask_metadata_persists_and_logs(client):
    r = client.post("/ask", json={"question": "what commit are the pytorch docs from?"})
    body = r.json()
    assert body["mode"] == "metadata"
    cid = body["conversation_id"]
    assert cid and body["was_rewritten"] is False
    # user + assistant messages persisted, assistant has its source
    conv = client.get(f"/conversations/{cid}").json()
    roles = [m["role"] for m in conv["messages"]]
    assert roles == ["user", "assistant"]
    assert conv["messages"][1]["sources"]                     # source reference saved
    # query log includes conversation_id
    line = json.loads((api.QUERY_LOG).read_text().splitlines()[-1])
    assert line["conversation_id"] == cid and "was_rewritten" in line


@pytest.mark.skipif(not _HAS_META, reason="no .metadata/repos.json")
def test_ask_reuses_existing_conversation(client):
    cid = client.post("/conversations").json()["id"]
    r = client.post("/ask", json={"question": "what branch is indexed?",
                                  "conversation_id": cid})
    assert r.json()["conversation_id"] == cid
