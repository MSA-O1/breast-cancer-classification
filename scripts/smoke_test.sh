#!/usr/bin/env bash
# Wait for the deployed Space to respond. Needs HF_SPACE ("owner/space-name").
set -euo pipefail
: "${HF_SPACE:?HF_SPACE not set}"
host="$(echo "${HF_SPACE}" | tr '/_' '--' | tr '[:upper:]' '[:lower:]').hf.space"
for i in $(seq 1 30); do
  if curl -fsS "https://${host}/config" | grep -q '"version"'; then
    echo "healthy: https://${host}"; exit 0
  fi
  echo "waiting for Space to build... ($i/30)"; sleep 20
done
echo "Space did not become healthy"; exit 1
