#!/bin/bash

# Ollama model initialization script for Codespace
# This script waits for Ollama to be ready and pulls a lightweight model

set -e

OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
MODEL="${1:-llama3.2:3b}"
MAX_WAIT=60
WAITED=0

echo "Waiting for Ollama service to be ready at $OLLAMA_URL..."
while ! curl -s "$OLLAMA_URL/api/tags" > /dev/null 2>&1; do
  if [ $WAITED -ge $MAX_WAIT ]; then
    echo "ERROR: Ollama service did not start within ${MAX_WAIT}s"
    exit 1
  fi
  echo "Still waiting... ($WAITED/${MAX_WAIT}s)"
  sleep 2
  WAITED=$((WAITED + 2))
done

echo "✓ Ollama service is ready"
echo "Pulling model: $MODEL"
curl -s -X POST "$OLLAMA_URL/api/pull" \
  -H "Content-Type: application/json" \
  -d "{\"name\": \"$MODEL\", \"stream\": false}" | jq . || true

echo "✓ Model ready: $MODEL"
echo "Test with: python qa_cli.py ask 'Beta 分布とは？' --backend ollama --model $MODEL"
