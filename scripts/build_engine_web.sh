#!/usr/bin/env bash
# Compile the C++ engine to WebAssembly for the web page.
# Output in out/engine_web: flash_engine.{mjs,wasm} for every browser with SIMD, flash_engine_fma.{mjs,wasm} for those that also
# have relaxed SIMD (fused multiply-add, about 1.25 times as fast), and chotu_wasm.js. Needs em++ (Emscripten) on PATH.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
O=out/engine_web; mkdir -p $O
build() { # NAME [FLAG...]
  local name=$1; shift
  em++ -std=c++20 -O3 -msimd128 "$@" -ffast-math -fno-exceptions -fno-rtti -Inative \
    native/ctts_engine.cpp native/ctts_capi.cpp -o $O/$name.mjs \
    -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=16777216 \
    '-sEXPORTED_RUNTIME_METHODS=["HEAPU8","HEAP32","HEAPF32","UTF8ToString"]'  # functions: EMSCRIPTEN_KEEPALIVE
}
build flash_engine & plain=$!
build flash_engine_fma -mrelaxed-simd
wait $plain
cp native/wasm/chotu_wasm.js $O/
ls -l $O
