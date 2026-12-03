#!/usr/bin/env bash
# Push the app to a Hugging Face Space (Docker SDK). Needs HF_TOKEN and HF_SPACE ("owner/space-name").
set -euo pipefail
: "${HF_TOKEN:?HF_TOKEN not set}" "${HF_SPACE:?HF_SPACE not set}"

work="$(mktemp -d)"
mkdir "$work/app_repo"
cp -r app src scripts requirements.txt Dockerfile LICENSE "$work/app_repo/"
cat > "$work/app_repo/README.md" <<README
---
title: Breast Cancer Classifier
emoji: 🩺
sdk: docker
app_port: 8501
pinned: false
---
Educational demo of a breast cancer classifier (Wisconsin Diagnostic dataset). Not a medical device.
README
cd "$work/app_repo"
git init -q -b main
git config user.name "ci"
git config user.email "ci@users.noreply.github.com"
git add -A
git commit -q -m "Deploy ${GITHUB_SHA:-local}"
git push -q --force "https://user:${HF_TOKEN}@huggingface.co/spaces/${HF_SPACE}" main
echo "Pushed to https://huggingface.co/spaces/${HF_SPACE}"
