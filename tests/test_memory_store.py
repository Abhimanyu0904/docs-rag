"""SQLite conversation store: schema, CRUD, sources, recency, deletion."""
from rag.conversation_store import SQLiteConversationStore


def _store(tmp_path):
    return SQLiteConversationStore(tmp_path / "conv.sqlite3")


def test_schema_initializes_and_create_conversation(tmp_path):
    s = _store(tmp_path)
    c = s.create_conversation()
    assert c.id and c.created_at == c.updated_at
    assert s.get_conversation(c.id).id == c.id


def test_messages_and_title_from_first_user_message(tmp_path):
    s = _store(tmp_path)
    c = s.create_conversation()
    s.add_message(c.id, "user", "How do I save a PyTorch model?")
    s.add_message(c.id, "assistant", "Use torch.save(...).", mode="rag")
    msgs = s.get_messages(c.id)
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert s.get_conversation(c.id).title.startswith("How do I save")   # auto title


def test_recent_messages_limit_and_order(tmp_path):
    s = _store(tmp_path)
    c = s.create_conversation()
    for i in range(10):
        s.add_message(c.id, "user", f"q{i}")
    recent = s.get_recent_messages(c.id, limit=4)
    assert len(recent) == 4
    assert [m.content for m in recent] == ["q6", "q7", "q8", "q9"]      # chronological tail


def test_message_sources_roundtrip(tmp_path):
    s = _store(tmp_path)
    c = s.create_conversation()
    m = s.add_message(c.id, "assistant", "answer", mode="rag")
    s.add_message_sources(m.id, [
        {"n": 1, "library": "pytorch", "file": "docs/source/notes/serialization.md",
         "url": "https://github.com/x", "heading": "Saving", "symbol": None},
    ])
    srcs = s.get_message_sources(m.id)
    assert len(srcs) == 1
    assert srcs[0].library == "pytorch"
    assert srcs[0].file_path.endswith("serialization.md")
    assert srcs[0].citation_number == 1


def test_list_and_delete_conversation(tmp_path):
    s = _store(tmp_path)
    c = s.create_conversation()
    m = s.add_message(c.id, "assistant", "a", mode="rag")
    s.add_message_sources(m.id, [{"n": 1, "library": "pytorch", "file": "f.md"}])
    assert any(x.id == c.id for x in s.list_conversations())
    s.delete_conversation(c.id)
    assert s.get_conversation(c.id) is None
    assert s.get_messages(c.id) == []
    assert s.get_message_sources(m.id) == []                            # sources cascaded
