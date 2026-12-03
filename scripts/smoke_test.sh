#!/usr/bin/env bash
# Wait until the Hugging Face Space reports RUNNING, fail fast on build/runtime errors. Needs HF_SPACE.
set -euo pipefail
: "${HF_SPACE:?HF_SPACE not set}"
for i in $(seq 1 40); do
  stage="$(curl -fsS "https://huggingface.co/api/spaces/${HF_SPACE}" | python3 -c "import sys,json;print(json.load(sys.stdin).get('runtime',{}).get('stage',''))")"
  echo "Space stage: ${stage} (${i}/40)"
  case "$stage" in
    RUNNING) echo "healthy: https://huggingface.co/spaces/${HF_SPACE}"; exit 0 ;;
    *_ERROR) echo "Space failed: ${stage}"; exit 1 ;;
  esac
  sleep 15
done
echo "Space did not reach RUNNING in time"; exit 1
