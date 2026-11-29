#!/usr/bin/env bash
set -euo pipefail

MERGED_DIR="${1:-outputs/nyxvault-qwen25-merged}"
OUT_DIR="${2:-outputs/nyxvault-mobile}"
LLAMA_DIR="${3:-third_party/llama.cpp}"

mkdir -p "$OUT_DIR"
if [[ ! -f "$LLAMA_DIR/convert_hf_to_gguf.py" ]]; then
  echo "llama.cpp is missing at $LLAMA_DIR" >&2
  echo "Fetch the pinned source using tools/fetch_llama_cpp.sh first." >&2
  exit 2
fi

python "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_DIR" \
  --outfile "$OUT_DIR/nyxvault-qwen25-f16.gguf" \
  --outtype f16

cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$LLAMA_DIR/build" --config Release --target llama-quantize -j2

QUANTIZER="$LLAMA_DIR/build/bin/llama-quantize"
if [[ ! -x "$QUANTIZER" ]]; then
  QUANTIZER="$LLAMA_DIR/build/bin/Release/llama-quantize"
fi
test -x "$QUANTIZER"

"$QUANTIZER" "$OUT_DIR/nyxvault-qwen25-f16.gguf" \
  "$OUT_DIR/NYXVAULT_Qwen2.5-1.5B-Instruct-Q4_K_M.gguf" Q4_K_M

sha256sum "$OUT_DIR/NYXVAULT_Qwen2.5-1.5B-Instruct-Q4_K_M.gguf" \
  > "$OUT_DIR/SHA256SUMS.txt"

ls -lh "$OUT_DIR"
