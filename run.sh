#!/usr/bin/env bash
# Start the Docs RAG web app.
#   ./run.sh           # default port 8011 (8000 is used by another local app)
#   ./run.sh 8013      # custom port
#   PORT=8013 ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

PORT="${1:-${PORT:-8011}}"

# Ollama is needed for RAG generation. Metadata questions + evals work without it.
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "⚠️  Ollama not reachable on :11434 — RAG answers need it (metadata Qs still work)."
  echo "    Start it:  ollama serve   (model:  ollama pull qwen2.5:14b)"
fi

if lsof -ti:"$PORT" >/dev/null 2>&1; then
  echo "✗ Port $PORT is already in use. Try a different one, e.g.  ./run.sh 8013"
  exit 1
fi

echo "▶ Docs RAG → http://localhost:$PORT/"
echo "  (first query takes ~80s while the embedder/reranker/LLM pre-warm)"
exec venv/bin/uvicorn app.api:app --host 127.0.0.1 --port "$PORT"
