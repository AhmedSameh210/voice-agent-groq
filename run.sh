#!/usr/bin/env bash
# Start the Groq cascade voice agent (FastAPI on :8000).
# The Flask backend (voice-agent-backend, :7861) proxies /ws/groq to this.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "⚠️  .env not found — copy .env.example to .env and set GROQ_API_KEY first."
  exit 1
fi

exec uvicorn src.main:app --host 0.0.0.0 --port "${PORT:-8000}"
