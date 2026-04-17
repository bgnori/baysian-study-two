#!/usr/bin/env bash
set -euo pipefail

# Convenience wrapper so users can run "init-ollama.sh <model>" from repo root.
exec bash .devcontainer/init-ollama.sh "$@"
