#!/usr/bin/env bash
# Compile the C++ engine to WebAssembly for the web page.
# Output: out/engine_web/{flash_engine.mjs,flash_engine.wasm,chotu_wasm.js}. Needs em++ (Emscripten) on PATH.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
O=out/engine_web; mkdir -p $O
em++ -std=c++20 -O3 -msimd128 -ffast-math -fno-exceptions -fno-rtti -Inative \
  native/ctts_engine.cpp native/ctts_capi.cpp -o $O/flash_engine.mjs \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=16777216 \
  '-sEXPORTED_RUNTIME_METHODS=["HEAPU8","HEAP32","HEAPF32","UTF8ToString"]'  # functions: EMSCRIPTEN_KEEPALIVE
cp native/wasm/chotu_wasm.js $O/
ls -l $O
