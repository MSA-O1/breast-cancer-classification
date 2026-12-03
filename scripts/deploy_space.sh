#!/usr/bin/env bash
# Push the Gradio app to a Hugging Face Space. Needs HF_TOKEN and HF_SPACE ("owner/space-name").
set -euo pipefail
: "${HF_TOKEN:?HF_TOKEN not set}" "${HF_SPACE:?HF_SPACE not set}"
GRADIO_VERSION="${GRADIO_VERSION:-6.20.0}"

work="$(mktemp -d)"
mkdir "$work/space"
cp -r src scripts LICENSE "$work/space/"
cp app/gradio_app.py "$work/space/app.py"
cp requirements-space.txt "$work/space/requirements.txt"
cat > "$work/space/README.md" <<README
---
title: Breast Cancer Classifier
emoji: 🩺
sdk: gradio
sdk_version: ${GRADIO_VERSION}
app_file: app.py
pinned: false
---
Educational demo of a breast cancer classifier (Wisconsin Diagnostic dataset). Not a medical device.
README
cd "$work/space"
git init -q -b main
git config user.name "ci"
git config user.email "ci@users.noreply.github.com"
git add -A
git commit -q -m "Deploy ${GITHUB_SHA:-local}"
git push -q --force "https://user:${HF_TOKEN}@huggingface.co/spaces/${HF_SPACE}" main
echo "Pushed to https://huggingface.co/spaces/${HF_SPACE}"
