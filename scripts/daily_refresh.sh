#!/usr/bin/env bash
# Daily docs refresh for the Docs RAG project. Intended to be run by cron.
# Safe: scripts.refresh only fast-forwards a clean tree and re-indexes if the
# commit changed (otherwise it prints "Already up to date").
set -euo pipefail

PROJECT="/Users/abhimanyu_sharma/Desktop/my_projects/docs_rag_project"
cd "$PROJECT"
mkdir -p logs

{
  echo "===== refresh $(date '+%Y-%m-%d %H:%M:%S') ====="
  "$PROJECT/venv/bin/python" -m scripts.refresh
  echo "----- done $(date '+%Y-%m-%d %H:%M:%S') -----"
  echo
} >> logs/refresh.log 2>&1
