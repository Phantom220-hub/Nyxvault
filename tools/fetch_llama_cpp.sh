#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/llama.cpp"
PIN="b80ec40d090c71399d9eb42eed17f4575ddef97c"

if [[ -d "$DEST/.git" ]]; then
  git -C "$DEST" fetch --depth 1 origin "$PIN"
  git -C "$DEST" checkout --detach "$PIN"
else
  mkdir -p "$(dirname "$DEST")"
  git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "$DEST"
  git -C "$DEST" fetch --depth 1 origin "$PIN"
  git -C "$DEST" checkout --detach "$PIN"
fi

test -f "$DEST/examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
test -f "$DEST/examples/llama.android/lib/src/main/java/com/arm/aichat/InferenceEngine.kt"
echo "llama.cpp pinned at $(git -C "$DEST" rev-parse HEAD)"
