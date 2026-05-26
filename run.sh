#!/usr/bin/env bash
# One-command startup for the AuditQA API.
# Usage: ./run.sh
set -euo pipefail

if [ ! -f .env ]; then
  echo "ERROR: .env not found."
  echo ""
  echo "  cp .env.example .env"
  echo "  # open .env and set ANTHROPIC_API_KEY=sk-ant-..."
  echo ""
  exit 1
fi

# Ensure the PDF drop-folder exists before Docker mounts it.
mkdir -p docs

echo ""
echo "Building and starting AuditQA..."
echo "API will be available at http://localhost:8000"
echo "OpenAPI docs at        http://localhost:8000/docs"
echo ""

docker compose up --build
