#!/usr/bin/env bash
# Build llama.cpp at a pinned commit into .cache/llama.cpp (E01 tooling).
set -euo pipefail
TAG=b13151
SHA=f7c9e791ea1695e3c3ae5912e387d707d37284d3
DIR="${1:-.cache/llama.cpp}"
if [ ! -d "$DIR/.git" ]; then
  git clone --quiet --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$DIR"
fi
got=$(git -C "$DIR" rev-parse HEAD)
if [ "$got" != "$SHA" ]; then
  echo "llama.cpp at $got, expected $SHA ($TAG)" >&2
  exit 1
fi
BIN="$DIR/build/bin"
# The active Xcode linker rejects the newer Command Line Tools SDK; use the Xcode SDK.
SYSROOT=$(xcrun --sdk macosx --show-sdk-path)
if [ ! -x "$BIN/llama-quantize" ] || [ ! -x "$BIN/llama-bench" ] || [ ! -x "$BIN/llama-perplexity" ] || [ ! -x "$BIN/llama-server" ]; then
  cmake -S "$DIR" -B "$DIR/build" -DCMAKE_OSX_SYSROOT="$SYSROOT" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_METAL=ON >/dev/null
  cmake --build "$DIR/build" -j 8 --target llama-quantize llama-bench llama-perplexity llama-server >/dev/null
fi
# llama-score (native/llama_score.cpp): JSONL log-likelihood scorer linked to the same libllama.
SRC="$(cd "$(dirname "$0")/.." && pwd)/native/llama_score.cpp"
if [ ! -x "$BIN/llama-score" ] || [ "$SRC" -nt "$BIN/llama-score" ]; then
  c++ -isysroot "$SYSROOT" -std=c++17 -O2 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" \
    -I"$DIR/vendor" "$SRC" -L"$BIN" -lllama -lggml -lggml-base -Wl,-rpath,"$(cd "$BIN" && pwd)" -o "$BIN/llama-score"
fi
# llama-tok (native/llama_tok.cpp): JSONL tokenizer with raw token bytes (vocabulary only), same libllama.
TSRC="$(cd "$(dirname "$0")/.." && pwd)/native/llama_tok.cpp"
if [ ! -x "$BIN/llama-tok" ] || [ "$TSRC" -nt "$BIN/llama-tok" ]; then
  c++ -isysroot "$SYSROOT" -std=c++17 -O2 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" \
    -I"$DIR/vendor" "$TSRC" -L"$BIN" -lllama -lggml -lggml-base -Wl,-rpath,"$(cd "$BIN" && pwd)" -o "$BIN/llama-tok"
fi
echo "$DIR @ $SHA"
