"""Structured execution traces (NOT chain-of-thought). Appended to logs/traces.jsonl.

We log only structured metadata: detected libraries/symbols, candidate counts, selected
source ids, plan, tool calls, coverage, timings. No hidden model reasoning.
"""
import json
import uuid
from datetime import datetime, timezone

from configs.settings import TRACES_LOG


def new_trace_id() -> str:
    return uuid.uuid4().hex


def write_trace(trace: dict) -> None:
    rec = {"ts": datetime.now(timezone.utc).isoformat(), **trace}
    try:
        TRACES_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(TRACES_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def _src_ids(hits: list[dict]) -> list[str]:
    return [h.get("id") for h in hits if h.get("id")]


def candidate_counts(pool: list[dict]) -> dict:
    out = {"symbol": 0, "dense": 0, "bm25": 0, "both": 0, "merged": len(pool)}
    for h in pool:
        s = h.get("source")
        if s in out:
            out[s] += 1
    return out


def simple_trace(question: str, libraries, symbols, pool, selected, latency_ms) -> dict:
    return {
        "mode": "simple",
        "trace_id": new_trace_id(),
        "question": question,
        "libraries": libraries,
        "symbols_detected": symbols,
        "candidate_counts": candidate_counts(pool),
        "selected_source_ids": _src_ids(selected),
        "max_rerank_score": max((h.get("rerank_score") or 0.0 for h in selected),
                                default=None),
        "latency_ms": round(latency_ms, 1),
    }


def thinking_trace(question, task_type, plan, tool_calls, coverage, selected,
                   latency_ms) -> dict:
    return {
        "mode": "thinking",
        "trace_id": new_trace_id(),
        "question": question,
        "task_type": task_type,
        "plan": plan,
        "tool_calls": tool_calls,
        "coverage": coverage,
        "selected_source_ids": _src_ids(selected),
        "latency_ms": round(latency_ms, 1),
    }


def summary(trace: dict) -> dict:
    """Compact, UI-safe subset for the API response (developer panel)."""
    keep = ("mode", "trace_id", "task_type", "libraries", "symbols_detected",
            "candidate_counts", "coverage", "latency_ms")
    out = {k: trace[k] for k in keep if k in trace}
    if "plan" in trace:
        out["aspects"] = [a.get("label") for a in trace["plan"].get("aspects", [])]
    out["n_sources"] = len(trace.get("selected_source_ids", []))
    return out
