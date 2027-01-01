"""Generate a grounded answer via local Ollama, with citations."""
import ollama
from configs.settings import (LLM_MODEL, OLLAMA_KEEP_ALIVE, PROMPT_EXCERPT_CHARS,
                              NUM_CTX)

SYSTEM = """You are a documentation assistant for software libraries.
Answer ONLY using the provided documentation excerpts.

Rules:
- Use only facts present in the excerpts. Do not use outside knowledge.
- If the excerpts do not contain the answer, reply exactly:
  "I couldn't find this in the indexed documentation."
- Cite every claim with its excerpt number like [1], [2].
- Prefer the highest-ranked excerpt when excerpts conflict.
- When the question asks how to do something and the excerpts contain code, include a
  short code example drawn from them (in a fenced code block) and name the key function
  or class by its exact name. Never invent code that is not grounded in the excerpts.
- If you add reasoning not stated in the docs, label it "(general note, not from docs)".
- Conversation context, when present, is ONLY for resolving pronouns, ellipsis, or
  follow-up references in the question. Do not treat it as documentation and never cite
  it. Cite only the documentation excerpts.
- Be concise."""

USER_TMPL = """{context}Question: {question}

Documentation excerpts, the only factual source you may cite:
{excerpts}

Answer with inline [n] citations:"""

NOT_FOUND = "I couldn't find this in the indexed documentation."
NO_SUPPORT = (NOT_FOUND +
              " The retrieved documentation did not contain enough support "
              "for this.")
LLM_UNREACHABLE = (
    "⚠️ The local LLM (Ollama) isn't reachable, so I can't generate a written "
    "answer right now. Start it with `ollama serve` and make sure the model is "
    f"pulled (`ollama pull {LLM_MODEL}`). Retrieval still works — the most relevant "
    "documentation is listed below.")


def _chat(user: str, stream: bool):
    return ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": user}],
        options={"temperature": 0.1, "num_ctx": NUM_CTX},
        keep_alive=OLLAMA_KEEP_ALIVE, stream=stream,
    )


def build_context_block(conversation_context: str) -> str:
    """Wrap recent dialogue as a clearly-separated, non-citable context block."""
    if not conversation_context:
        return ""
    return ("Conversation context (for interpreting the follow-up only — do NOT cite it):\n"
            f"{conversation_context}\n\n")


def build_excerpts(hits: list[dict], max_chars: int | None = None) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        text = h["text"]
        if max_chars and len(text) > max_chars:
            text = text[:max_chars].rsplit("\n", 1)[0] + "\n…"
        blocks.append(
            f"[{i}] (library={m['library']}, file={m['file_path']})\n"
            f"{text}"
        )
    return "\n\n".join(blocks)


def _is_not_found(text: str) -> bool:
    head = text.strip().lower()[:60]
    return head.startswith("i couldn't find") or head.startswith("i could not find")


def _sources(hits: list[dict]) -> list[dict]:
    out = []
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        dist = h.get("distance")
        out.append({
            "n": i,
            "library": m.get("library"),
            "file": m.get("file_path"),
            "url": m.get("github_url"),
            "heading": m.get("heading_path", ""),
            # BM25-only hits have no dense distance — keep it None instead of crashing.
            "distance": round(dist, 4) if dist is not None else None,
            "rerank_score": h.get("rerank_score"),
        })
    return out


def answer(question: str, hits: list[dict], context: str = "") -> dict:
    if not hits:
        return {"answer": NOT_FOUND, "sources": []}

    user = USER_TMPL.format(context=build_context_block(context), question=question,
                            excerpts=build_excerpts(hits, PROMPT_EXCERPT_CHARS))
    try:
        resp = _chat(user, stream=False)
    except Exception:  # Ollama down/unreachable — degrade to retrieval, don't crash.
        return {"answer": LLM_UNREACHABLE, "sources": _sources(hits), "llm_error": True}
    text = resp["message"]["content"].strip()

    # If the model couldn't answer, don't attach citations that don't support it.
    if _is_not_found(text):
        return {"answer": NO_SUPPORT, "sources": []}

    return {"answer": text, "sources": _sources(hits)}


def stream_answer(question: str, hits: list[dict], context: str = ""):
    """Yield answer events: {"type":"token","text":..} then {"type":"sources",..}.

    Sources are emitted last and suppressed if the model couldn't answer, so we
    never attach citations that don't support the answer (same rule as answer()).
    """
    if not hits:
        yield {"type": "token", "text": NOT_FOUND}
        yield {"type": "sources", "sources": []}
        return

    user = USER_TMPL.format(context=build_context_block(context), question=question,
                            excerpts=build_excerpts(hits, PROMPT_EXCERPT_CHARS))
    acc = ""
    try:
        for part in _chat(user, stream=True):
            tok = part.get("message", {}).get("content", "")
            if tok:
                acc += tok
                yield {"type": "token", "text": tok}
    except Exception:  # Ollama down/unreachable (possibly mid-stream) — degrade.
        yield {"type": "token", "text": ("\n\n" if acc else "") + LLM_UNREACHABLE}
        yield {"type": "sources", "sources": _sources(hits)}
        return
    sources = [] if _is_not_found(acc) else _sources(hits)
    yield {"type": "sources", "sources": sources}
