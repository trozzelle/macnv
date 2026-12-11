#!/usr/bin/env bash
# tests/test_sdk_consumer.sh — Verify relocatable prefix, pkg-config, CMake, Python discovery, and Mach-O headerpad.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
TMP="$(mktemp -d /tmp/macnv_sdk_test.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

PREFIX_A="$TMP/prefix-a"
PREFIX_B="$TMP/relocated-prefix-b"

make -C "$ROOT" install-prefix PREFIX="$PREFIX_A" >/dev/null
mv "$PREFIX_A" "$PREFIX_B"

# 1. Python discovery against relocated prefix
PY_JSON="$(MACNV_HOME="$PREFIX_B" python3 "$PREFIX_B/share/macnv/python/macnv_discover.py" --json)"
python3 - "$PREFIX_B" "$PY_JSON" <<'PYEOF'
import json, sys
prefix, raw = sys.argv[1], sys.argv[2]
d = json.loads(raw)
assert d["installed"] is True, d
assert d["prefix"] == prefix, d
assert d["libs"]["cuda"].startswith(prefix + "/lib/libcuda."), d
assert d["libs"]["wire"].startswith(prefix + "/lib/libmacnv_wire."), d
assert d["nvcc"] == prefix + "/bin/macnv-nvcc", d
PYEOF

# 2. C consumer via pkg-config (no DYLD_LIBRARY_PATH)
cat > "$TMP/consumer.c" <<'EOF'
#include <macnv/cuda_driver.h>
#include <macnv/discover.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  const char *name = NULL;
  assert(cuGetErrorName(CUDA_SUCCESS, &name) == CUDA_SUCCESS);
  assert(name != NULL && strcmp(name, "CUDA_SUCCESS") == 0);
  struct macnv_discovery d;
  assert(macnv_discover(&d) == 0);
  assert(d.cuda_lib[0] != '\0');
  puts("sdk_consumer_ok");
  return 0;
}
EOF

if command -v pkg-config >/dev/null 2>&1; then
  # shellcheck disable=SC2046
  PKG_CONFIG_PATH="$PREFIX_B/lib/pkgconfig" \
    cc -std=c11 -Wall -Wextra -Werror "$TMP/consumer.c" \
    $(PKG_CONFIG_PATH="$PREFIX_B/lib/pkgconfig" pkg-config --cflags --libs macnv-cuda macnv-wire) \
    -o "$TMP/consumer_pc"
  OUT="$(MACNV_HOME="$PREFIX_B" "$TMP/consumer_pc")"
  [[ "$OUT" == "sdk_consumer_ok" ]] || { echo "unexpected pkg-config output: $OUT" >&2; exit 1; }
fi

# 3. CMake consumer
if command -v cmake >/dev/null 2>&1; then
  mkdir -p "$TMP/cmake_proj"
  cp "$TMP/consumer.c" "$TMP/cmake_proj/main.c"
  cat > "$TMP/cmake_proj/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.20)
project(macnv_consumer C)
find_package(macnv REQUIRED)
add_executable(consumer main.c)
target_link_libraries(consumer PRIVATE macnv::cuda macnv::wire)
EOF
  cmake -S "$TMP/cmake_proj" -B "$TMP/cmake_build" -DCMAKE_PREFIX_PATH="$PREFIX_B" >/dev/null
  cmake --build "$TMP/cmake_build" >/dev/null
  OUT="$(MACNV_HOME="$PREFIX_B" "$TMP/cmake_build/consumer")"
  [[ "$OUT" == "sdk_consumer_ok" ]] || { echo "unexpected CMake output: $OUT" >&2; exit 1; }
fi

# 4. macOS Homebrew-style install_name_tool headerpad check
if [[ "$(uname -s)" == "Darwin" ]]; then
  LONG_ID="/opt/homebrew/Cellar/macnv/0.1.0-relocation-check-long-path-padding/libexec/lib/libcuda.dylib"
  cp "$PREFIX_B/lib/libcuda.dylib" "$TMP/libcuda_pad.dylib"
  install_name_tool -id "$LONG_ID" "$TMP/libcuda_pad.dylib"
  cp "$PREFIX_B/lib/libmacnv_wire.dylib" "$TMP/libwire_pad.dylib"
  install_name_tool -id "${LONG_ID/libcuda/libmacnv_wire}" "$TMP/libwire_pad.dylib"
fi

echo "test_sdk_consumer: PASS"
