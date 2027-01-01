"""FastAPI server + web UI for the Docs RAG system.
    venv/bin/uvicorn app.api:app --port 8000   ->  http://localhost:8000/

Endpoints:
  GET  /                web UI
  GET  /health          chunk count
  GET  /libraries       configured libraries (+ chunk counts)
  GET  /updates         per-library freshness (runs git fetch)
  POST /ask /ask/stream  question answering (blocking / SSE)
  POST /refresh          background: pull + re-index a library (or all)
  POST /libraries/add    background: clone + auto-config + index a new library
  GET  /task             status of the running background task
"""
import re
import json
import time
import threading
import contextlib
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

from fastapi import HTTPException

from configs import registry
from configs.settings import ROOT, LLM_MODEL, OLLAMA_KEEP_ALIVE
from rag.store import Store
from typing import Literal
from pipeline import answer, answer_stream
from rag.retrieval import detect_libraries
from indexer import add_library
from indexer.update_status import load_repos, repo_status
from scripts.refresh import refresh_repo
from scripts.index_repo import index_repo
from rag.conversation_store import get_store
from rag.conversation_context import (build_conversation_context,
                                      rewrite_followup_question)
from dataclasses import asdict

STATIC = Path(__file__).resolve().parent / "static"
QUERY_LOG = ROOT / "logs" / "queries.log"

store = Store()
mem = get_store()


# --------------------------------------------------------------------------- #
# background task manager (single slot — indexing is CPU-heavy, run one a time)
# --------------------------------------------------------------------------- #
_task = {"running": False, "kind": None, "label": None, "status": "idle",
         "log": [], "error": None}
_task_lock = threading.Lock()


def _task_log(msg: str):
    _task["log"].append(msg)


class _LogStream:
    """Turn print() output (from refresh/index) into task-log lines."""
    def __init__(self):
        self.buf = ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                _task_log(line.rstrip())

    def flush(self):
        pass


def start_task(kind: str, label: str, work) -> bool:
    """Start `work(log)` in a daemon thread. Returns False if one is already running."""
    with _task_lock:
        if _task["running"]:
            return False
        _task.update(running=True, kind=kind, label=label, status="running",
                     log=[], error=None)

    def run():
        try:
            with contextlib.redirect_stdout(_LogStream()):
                work(_task_log)
            _task["status"] = "done"
        except Exception as e:
            _task["error"] = str(e)
            _task["status"] = "error"
            _task_log(f"ERROR: {e}")
        finally:
            _task["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return True


# --------------------------------------------------------------------------- #
# startup pre-warm
# --------------------------------------------------------------------------- #
def _warm():
    try:
        from rag.retrieval import retrieve
        retrieve("warmup", store)
    except Exception:
        pass
    try:
        import ollama
        ollama.chat(model=LLM_MODEL, keep_alive=OLLAMA_KEEP_ALIVE,
                    messages=[{"role": "user", "content": "hi"}],
                    options={"num_predict": 1})
    except Exception:
        pass


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warm, daemon=True).start()
    yield


app = FastAPI(title="Docs RAG", lifespan=lifespan)


class Query(BaseModel):
    question: str
    libraries: list[str] | None = None
    mode: Literal["auto", "simple", "thinking"] = "auto"   # invalid -> 422
    conversation_id: str | None = None


def _prepare_memory(q: Query) -> dict:
    """Ensure a conversation, save the user turn, rewrite follow-ups, build context.

    Returns: conversation_id, retrieval_question, conversation_context, rewrite (meta).
    The user message is saved BEFORE answering; the assistant message is saved after.
    """
    conv_id = q.conversation_id
    if not conv_id or mem.get_conversation(conv_id) is None:
        conv_id = mem.create_conversation().id

    history = mem.get_recent_messages(conv_id, limit=8)     # prior turns (before this one)
    libs = q.libraries or detect_libraries(q.question)
    rewrite = rewrite_followup_question(q.question, history, libs)
    context = build_conversation_context(history) if history else ""

    mem.add_message(conv_id, "user", q.question)            # persist the user turn
    return {"conversation_id": conv_id,
            "retrieval_question": rewrite["rewritten_question"],
            "conversation_context": context, "rewrite": rewrite}


def _save_assistant(conv_id: str, answer: str, mode: str | None, sources: list[dict]):
    msg = mem.add_message(conv_id, "assistant", answer, mode)
    mem.add_message_sources(msg.id, sources)


class AddRequest(BaseModel):
    input: str            # name, owner/repo, or GitHub URL (space/comma separated ok)


class RefreshRequest(BaseModel):
    library: str | None = None    # None -> refresh all


def log_query(rec: dict):
    rec = {"ts": datetime.now(timezone.utc).isoformat(), **rec}
    try:
        QUERY_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(QUERY_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# read endpoints
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


def _ollama_status() -> str:
    """Is the local LLM reachable? Short timeout so /health never hangs."""
    try:
        import ollama
        ollama.Client(timeout=2.0).list()
        return "up"
    except Exception:
        return "down"


@app.get("/health")
def health():
    return {"status": "ok", "chunks": store.count(), "ollama": _ollama_status()}


@app.get("/libraries")
def libraries():
    return {"libraries": [{"name": l, "display": registry.display_for(l),
                           "chunks": store.count_library(l)}
                          for l in registry.libraries()]}


@app.get("/updates")
def updates():
    """Per-library freshness (runs git fetch). Drives the Refresh button state."""
    repos, _ = load_repos()
    out = []
    for cfg in repos:
        s = repo_status(cfg, do_fetch=True)
        out.append({
            "library": cfg["library"],
            "display": registry.display_for(cfg["library"]),
            "indexed_commit": (s.get("indexed_commit") or "")[:8],
            "local_head": (s.get("local_head") or "")[:8],
            "remote_head": (s.get("remote_head") or "")[:8] or None,
            "stale": bool(s.get("index_stale")),
            "behind": bool(s.get("local_behind_remote")),
            "dirty": bool(s.get("dirty")),
        })
    return {"updates": out}


@app.get("/task")
def task():
    return _task


# --------------------------------------------------------------------------- #
# question answering
# --------------------------------------------------------------------------- #
@app.post("/ask")
def ask(q: Query):
    m = _prepare_memory(q)
    t0 = time.perf_counter()
    res = answer(q.question, store, mode=q.mode, libraries=q.libraries,
                 retrieval_question=m["retrieval_question"],
                 conversation_context=m["conversation_context"])
    total_ms = round((time.perf_counter() - t0) * 1000)
    _save_assistant(m["conversation_id"], res["answer"], res.get("mode"),
                    res.get("sources", []))
    res["total_ms"] = total_ms
    res["conversation_id"] = m["conversation_id"]
    res["was_rewritten"] = m["rewrite"]["was_rewritten"]
    res["rewritten_question"] = (m["rewrite"]["rewritten_question"]
                                 if m["rewrite"]["was_rewritten"] else None)
    log_query({"question": q.question, "mode": res.get("mode"),
               "mode_used": res.get("mode_used"), "task_type": res.get("task_type"),
               "libraries": res.get("detected_libraries"), "ttft_ms": None,
               "total_ms": total_ms, "n_sources": len(res.get("sources", [])),
               "stream": False, "conversation_id": m["conversation_id"],
               "was_rewritten": m["rewrite"]["was_rewritten"]})
    return res


@app.post("/ask/stream")
def ask_stream(q: Query):
    m = _prepare_memory(q)

    def gen():
        t0 = time.perf_counter()
        ttft_ms = None
        route_mode, mode_used, task_type, n_sources = None, q.mode, None, 0
        answer_acc, sources, trace_summary = "", [], None
        for event in answer_stream(
                q.question, store, mode=q.mode, libraries=q.libraries,
                retrieval_question=m["retrieval_question"],
                conversation_context=m["conversation_context"]):
            if event["type"] == "meta":
                route_mode = event["mode"]
                mode_used = event.get("mode_used", mode_used)
                task_type = event.get("task_type")
            elif event["type"] == "token":
                answer_acc += event["text"]
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000)
            elif event["type"] == "sources":
                sources = event["sources"]
                n_sources = len(sources)
            elif event["type"] == "trace":
                trace_summary = event.get("trace_summary")
            yield f"data: {json.dumps(event)}\n\n"

        total_ms = round((time.perf_counter() - t0) * 1000)
        _save_assistant(m["conversation_id"], answer_acc, route_mode, sources)
        final = {"type": "timing", "ttft_ms": ttft_ms, "total_ms": total_ms,
                 "mode_requested": q.mode, "mode_used": mode_used,
                 "task_type": task_type, "trace_summary": trace_summary,
                 "conversation_id": m["conversation_id"],
                 "was_rewritten": m["rewrite"]["was_rewritten"],
                 "rewritten_question": (m["rewrite"]["rewritten_question"]
                                        if m["rewrite"]["was_rewritten"] else None),
                 "citations_valid": True}
        yield f"data: {json.dumps(final)}\n\n"
        log_query({"question": q.question, "mode": route_mode, "mode_used": mode_used,
                   "task_type": task_type, "libraries": q.libraries, "ttft_ms": ttft_ms,
                   "total_ms": total_ms, "n_sources": n_sources, "stream": True,
                   "conversation_id": m["conversation_id"],
                   "was_rewritten": m["rewrite"]["was_rewritten"]})
    return StreamingResponse(gen(), media_type="text/event-stream")


# --------------------------------------------------------------------------- #
# conversations
# --------------------------------------------------------------------------- #
@app.post("/conversations")
def create_conversation():
    return asdict(mem.create_conversation())


@app.get("/conversations")
def list_conversations(limit: int = 50):
    return {"conversations": [asdict(c) for c in mem.list_conversations(limit)]}


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conv = mem.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    msgs = mem.get_messages(conversation_id)
    return {"conversation": asdict(conv),
            "messages": [{"id": x.id, "role": x.role, "content": x.content,
                          "mode": x.mode, "created_at": x.created_at,
                          "sources": [asdict(s) for s in mem.get_message_sources(x.id)]}
                         for x in msgs]}


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    mem.delete_conversation(conversation_id)
    return {"deleted": conversation_id}


# --------------------------------------------------------------------------- #
# mutating endpoints (background tasks)
# --------------------------------------------------------------------------- #
@app.post("/refresh")
def refresh(req: RefreshRequest):
    repos, defaults = load_repos()
    targets = [r for r in repos if req.library in (None, r["library"])]
    if not targets:
        return {"started": False, "error": f"unknown library '{req.library}'"}
    label = req.library or "all libraries"

    def work(log):
        for cfg in targets:
            refresh_repo(cfg, defaults, store)
        registry.reload()

    started = start_task("refresh", label, work)
    return {"started": started, "busy": not started}


@app.post("/libraries/add")
def add_lib(req: AddRequest):
    items = [t for t in re.split(r"[,\s]+", req.input.strip()) if t]
    if not items:
        return {"started": False, "error": "empty input"}

    def work(log):
        repos_defaults = load_repos()[1]
        for item in items:
            try:
                entry = add_library.prepare(item, log)
                registry.reload()
                cfg = next(r for r in load_repos()[0]
                           if r["library"] == entry["library"])
                index_repo(cfg, repos_defaults, store)
                log(f"✓ '{entry['library']}' added and indexed.")
            except Exception as e:
                log(f"✗ {item}: {e}")

    started = start_task("add", ", ".join(items), work)
    return {"started": started, "busy": not started}
