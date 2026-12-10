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
if [ ! -x "$DIR/build/bin/llama-quantize" ] || [ ! -x "$DIR/build/bin/llama-bench" ] || [ ! -x "$DIR/build/bin/llama-perplexity" ]; then
  # The active Xcode linker rejects the newer Command Line Tools SDK; use the Xcode SDK.
  SYSROOT=$(xcrun --sdk macosx --show-sdk-path)
  cmake -S "$DIR" -B "$DIR/build" -DCMAKE_OSX_SYSROOT="$SYSROOT" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DGGML_METAL=ON >/dev/null
  cmake --build "$DIR/build" -j 8 --target llama-quantize llama-bench llama-perplexity >/dev/null
fi
echo "$DIR @ $SHA"
