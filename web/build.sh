#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUSTFLAGS="-C target-feature=+simd128" cargo build \
  -p mannrs-wasm \
  --target wasm32-unknown-unknown \
  --release

wasm-bindgen \
  --target web \
  --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/mannrs_wasm.wasm

echo "Built WASM bundle in web/pkg/. Serve with: python3 -m http.server -d web 8080"
