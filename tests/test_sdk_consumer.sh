#!/usr/bin/env bash
# tests/test_sdk_consumer.sh — Verify relocatable prefix, staged macnv CLI, pkg-config, CMake, Python discovery, and Mach-O headerpad.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
TMP="$(mktemp -d /tmp/macnv_sdk_test.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT
export HOME="$TMP/home" XDG_DATA_HOME="$TMP/data"
unset MACNV_VULKAN_LIB MACNV_VULKAN_ICD
mkdir -p "$HOME"

PREFIX_A="$TMP/prefix-a"
PREFIX_B="$TMP/relocated-prefix-b"

make -C "$ROOT" install-prefix PREFIX="$PREFIX_A" >/dev/null
mv "$PREFIX_A" "$PREFIX_B"
PREFIX_B_REAL="$(cd "$PREFIX_B" && pwd -P)"

# 0. Staged macnv CLI resolves the relocated prefix from its own location
MACNV_B=(env -u MACNV_HOME MACNV_SOCKET="$TMP/offline.sock" "$PREFIX_B/bin/macnv")
STAGED_VERSION="$(cat "$PREFIX_B/share/macnv/VERSION")"
"${MACNV_B[@]}" --version | grep -qF "macnv $STAGED_VERSION" || { echo "FAIL: bin/macnv --version" >&2; exit 1; }
[[ "$("${MACNV_B[@]}" sdk prefix)" == "$PREFIX_B_REAL" ]] || { echo "FAIL: bin/macnv sdk prefix" >&2; exit 1; }
python3 - "$PREFIX_B_REAL" "$STAGED_VERSION" "$("${MACNV_B[@]}" sdk info --json)" "$("${MACNV_B[@]}" app list --json)" <<'PYEOF'
import json, sys
prefix, version, info_raw, apps_raw = sys.argv[1:5]
info = json.loads(info_raw)
assert info["prefix"] == prefix, info
assert info["version"] == version, info
assert info["layout"] == "installed", info
assert info["nvcc"] == prefix + "/bin/macnv-nvcc", info
assert info["libs"]["cudart"] == prefix + "/lib/libcudart.dylib", info
assert info["daemon"]["online"] is False, info
assert info["cuda_sysroot"] is None, info
apps = json.loads(apps_raw)
assert apps["prefix"] == prefix, apps
names = {a["name"]: a for a in apps["apps"]}
assert set(names) == {"llama", "sd", "gaming"}, apps
for name, app in names.items():
    assert app["installed"] is False, app
    assert app["recipe_dir"] == f"{prefix}/libexec/macnv/recipes/{name}", app
PYEOF
for exe in libexec/macnv/macnvd libexec/macnv/macnv-probe libexec/macnv/macnv-fetch-firmware \
  libexec/macnv/recipes/llama/install.sh libexec/macnv/recipes/sd/run.sh \
  libexec/macnv/recipes/gaming/install.sh libexec/macnv/recipes/gaming/bottle.sh; do
  [[ -x "$PREFIX_B/$exe" ]] || { echo "FAIL: missing staged $exe" >&2; exit 1; }
done
if find "$PREFIX_B" \( -path '*/share/macnv/firmware*' -o -path '*/share/macnv/cuda-sysroot*' \) -print | grep -q .; then
  echo "FAIL: staged prefix bundles NVIDIA firmware or CUDA headers" >&2
  exit 1
fi

# 1. Python discovery against relocated prefix
PY_JSON="$(MACNV_HOME="$PREFIX_B" python3 "$PREFIX_B/share/macnv/python/macnv_discover.py" --json)"
python3 - "$PREFIX_B" "$PY_JSON" <<'PYEOF'
import json, sys
prefix, raw = sys.argv[1], sys.argv[2]
d = json.loads(raw)
assert d["installed"] is True, d
assert d["prefix"] == prefix, d
assert d["libs"]["cuda"].startswith(prefix + "/lib/libcuda."), d
assert d["libs"]["cudart"].startswith(prefix + "/lib/libcudart."), d
assert d["libs"]["cublas"].startswith(prefix + "/lib/libcublas."), d
assert d["libs"]["wire"].startswith(prefix + "/lib/libmacnv_wire."), d
assert d["nvcc"] == prefix + "/bin/macnv-nvcc", d
PYEOF

PYTHONPATH="$PREFIX_B/share/macnv/python" python3 - "$TMP" "$PREFIX_B" <<'PYEOF'
import json, os, pathlib, sys
from macnv_discover import discover
root, prefix = map(pathlib.Path, sys.argv[1:])
config = root / "sdk.json"
config.write_text(json.dumps({"prefix":str(prefix)}))
old = discover(user_config_path=str(config),ignore_env=True)
assert old and old.prefix == str(prefix)
lib, icd = root/"custom.dylib", root/"driver.json"
lib.touch()
icd.touch()
config.write_text(json.dumps({"prefix":str(prefix),"libraries":{"vulkan":str(lib)},"vulkan_icd":str(icd)}))
inst = discover(user_config_path=str(config),ignore_env=True)
assert (inst.vulkan_lib,inst.vulkan_icd) == (str(lib),str(icd))
os.environ.update(MACNV_VULKAN_LIB=str(icd),MACNV_VULKAN_ICD=str(lib))
inst = discover(user_config_path=str(config))
assert (inst.vulkan_lib,inst.vulkan_icd) == (str(icd),str(lib))
PYEOF
if [[ -f "$ROOT/build/nvk/install/lib/libvulkan_nouveau.dylib" ]]; then
  vk_icd="$PREFIX_B_REAL/share/vulkan/icd.d/nouveau_icd.json"
  VK_DRIVER_FILES=other VK_ICD_FILENAMES=other "${MACNV_B[@]}" exec vulkan -- \
    python3 - "$vk_icd" "$TMP/offline.sock" <<'PYEOF'
import os, sys
assert os.environ["VK_DRIVER_FILES"] == os.environ["VK_ICD_FILENAMES"] == sys.argv[1]
assert os.environ["MACNV_SOCKET"] == sys.argv[2]
PYEOF
  "${MACNV_B[@]}" sdk register --force
  test -s "$XDG_DATA_HOME/vulkan/icd.d/macnv_nouveau_icd.json"
  "${MACNV_B[@]}" sdk unregister
  test ! -e "$XDG_DATA_HOME/vulkan/icd.d/macnv_nouveau_icd.json"
fi

# 1b. Prebuilt kernels and header fetcher staged in relocated prefix
for k in copy2d.sm_86.cubin copy2d.sm_120.cubin gemm.sm_86.cubin gemm.sm_120.cubin; do
  [[ -f "$PREFIX_B/share/macnv/kernels/$k" ]] || { echo "missing staged kernel: $k" >&2; exit 1; }
done
[[ -x "$PREFIX_B/bin/macnv-fetch-cuda-headers" ]] || { echo "missing macnv-fetch-cuda-headers" >&2; exit 1; }

# 2. C consumer via pkg-config (no DYLD_LIBRARY_PATH)
cat > "$TMP/consumer.c" <<'EOF'
#include <macnv/cuda_driver.h>
#include <macnv/cuda_runtime.h>
#include <macnv/cublas_v2.h>
#include <macnv/discover.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  const char *name = NULL;
  assert(cuGetErrorName(CUDA_SUCCESS, &name) == CUDA_SUCCESS);
  assert(name != NULL && strcmp(name, "CUDA_SUCCESS") == 0);
  assert(strcmp(cudaGetErrorName(cudaSuccess), "cudaSuccess") == 0);
  assert(strcmp(cublasGetStatusName(CUBLAS_STATUS_SUCCESS), "CUBLAS_STATUS_SUCCESS") == 0);
  struct macnv_discovery d;
  assert(macnv_discover(&d) == 0);
  assert(d.cuda_lib[0] != '\0');
  assert(d.cudart_lib[0] != '\0');
  assert(d.cublas_lib[0] != '\0');
  puts("sdk_consumer_ok");
  return 0;
}
EOF

if command -v pkg-config >/dev/null 2>&1; then
  # shellcheck disable=SC2046
  PKG_CONFIG_PATH="$PREFIX_B/lib/pkgconfig" \
    cc -std=c11 -Wall -Wextra -Werror "$TMP/consumer.c" \
    $(PKG_CONFIG_PATH="$PREFIX_B/lib/pkgconfig" pkg-config --cflags --libs macnv-cudart macnv-cublas macnv-cuda macnv-wire) \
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
target_link_libraries(consumer PRIVATE macnv::cudart macnv::cublas macnv::cuda macnv::wire)
EOF
  cmake -S "$TMP/cmake_proj" -B "$TMP/cmake_build" -DCMAKE_PREFIX_PATH="$PREFIX_B" >/dev/null
  cmake --build "$TMP/cmake_build" >/dev/null
  OUT="$(MACNV_HOME="$PREFIX_B" "$TMP/cmake_build/consumer")"
  [[ "$OUT" == "sdk_consumer_ok" ]] || { echo "unexpected CMake output: $OUT" >&2; exit 1; }
fi

# 4. macOS Homebrew-style install_name_tool headerpad & zero-Homebrew-dylib check
if [[ "$(uname -s)" == "Darwin" ]]; then
  for lib in libcuda libcudart libcublas libmacnv_wire libmacnv_metal libmacnv_wsi_metal; do
    LONG_ID="/opt/homebrew/Cellar/macnv/0.1.0-relocation-check-long-path-padding/libexec/lib/${lib}.dylib"
    cp "$PREFIX_B/lib/${lib}.dylib" "$TMP/${lib}_pad.dylib"
    install_name_tool -id "$LONG_ID" "$TMP/${lib}_pad.dylib"
    DEPS="$(otool -L "$PREFIX_B/lib/${lib}.dylib" | tail -n +2)"
    if grep -E '/opt/homebrew|/usr/local/opt|'"$ROOT" <<< "$DEPS" >/dev/null; then
      echo "FAIL: non-relocatable dependency in ${lib}.dylib:" >&2
      echo "$DEPS" >&2
      exit 1
    fi
  done
  if command -v pkg-config >/dev/null 2>&1; then
    PKG_CONFIG_PATH="$PREFIX_B/lib/pkgconfig" pkg-config --exists macnv-metal || {
      echo "FAIL: pkg-config macnv-metal missing" >&2
      exit 1
    }
  fi
  # Verify libcudart and libcublas depend on @rpath/libcuda.dylib and NOT libmacnv_wire.dylib
  for lib in libcudart libcublas; do
    DEPS="$(otool -L "$PREFIX_B/lib/${lib}.dylib" | tail -n +2)"
    grep -q '@rpath/libcuda.dylib' <<< "$DEPS" || { echo "FAIL: ${lib}.dylib missing @rpath/libcuda.dylib" >&2; exit 1; }
    if grep -q 'libmacnv_wire' <<< "$DEPS"; then
      echo "FAIL: ${lib}.dylib must not link libmacnv_wire directly" >&2
      exit 1
    fi
  done
fi
echo "test_sdk_consumer: PASS"
