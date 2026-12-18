#!/usr/bin/env bash
#
# tests/test_recipes_offline.sh — offline contract tests for the isolated app
# recipes (recipes/{llama,sd,gaming}). No network, no GPU, no macnv build: the
# recipes run in --dry-run mode against a mock SDK prefix, run.sh runs against a
# stub `macnv` that records its arguments, the gaming installer runs against
# local fixture archives and stub Wine and CrossOver tools, and bottle.sh runs
# against throwaway CrossOver bottles.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECIPES="$ROOT/recipes"
APPS=(llama sd)

LLAMA_COMMIT="1537a0a8b2f8711d840878b0a0677ab2213c882c"
SD_COMMIT="da1c031c0b1b0d3c4ee1a8fdfaa124be8eb8c723"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/macnv-recipes.XXXXXX")"
TMP="$(cd "$TMP" && pwd)"
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
ok() { pass=$((pass + 1)); printf 'ok   - %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf 'FAIL - %s\n' "$1"; [[ -z "${2:-}" ]] || printf '%s\n' "$2" | sed 's/^/       /'; }

# check <description> <condition...>: pass when the command succeeds.
check() {
  local desc="$1"; shift
  if "$@" >/dev/null 2>&1; then ok "$desc"; else bad "$desc"; fi
}

# Keep every recipe away from the real home directory, SDK prefix, GPU probes
# and tool checkouts.
export HOME="$TMP/home"
mkdir -p "$HOME"
unset MACNV_HOME MACNV_APP_SRC_DIR MACNV_CUDA_ARCH MACNV_NVCC_SSH MACNV_CONTAINER_BIN
unset MACNV_GAMING_DXVK_URL MACNV_GAMING_DXVK_SHA256 MACNV_GAMING_VKD3D_URL MACNV_GAMING_VKD3D_SHA256
unset MACNV_GAMING_VULKAN_HEADERS_URL MACNV_GAMING_VULKAN_HEADERS_SHA256
unset MACNV_GAMING_VULKAN_LOADER_URL MACNV_GAMING_VULKAN_LOADER_SHA256
unset WINEPREFIX WINEDLLOVERRIDES MACNV_WINE_BIN MACNV_CROSSOVER_WINE MACNV_VULKAN_ICD MACNV_SOCKET
unset CX_BOTTLE CX_BOTTLE_PATH CX_LIBVULKAN CX_GRAPHICS_BACKEND CX_ENV VULKAN_SDK
unset SDL_VULKAN_LIBRARY DYLD_FALLBACK_LIBRARY_PATH DXVK_HUD MACOS_MIN_VERSION MACOSX_DEPLOYMENT_TARGET

# --- 1. Syntax, executability, --help -----------------------------------------
for app in "${APPS[@]}"; do
  for script in install.sh run.sh; do
    f="$RECIPES/$app/$script"
    check "$app/$script exists and is executable" test -x "$f"
    check "$app/$script passes bash -n" bash -n "$f"
    out="$("$f" --help 2>&1)"; rc=$?
    if [[ $rc -eq 0 && "$out" == *Usage:* ]]; then ok "$app/$script --help prints usage"; else bad "$app/$script --help prints usage (rc=$rc)" "$out"; fi
    "$f" --definitely-not-an-option >/dev/null 2>&1; rc=$?
    if [[ $rc -eq 2 ]]; then ok "$app/$script rejects unknown options with exit 2"; else bad "$app/$script rejects unknown options with exit 2 (rc=$rc)"; fi
  done
  out="$("$RECIPES/$app/install.sh" --help)"
  for flag in --prefix --arch --dry-run --reconfigure; do
    if [[ "$out" == *"$flag"* ]]; then ok "$app/install.sh --help documents $flag"; else bad "$app/install.sh --help documents $flag"; fi
  done
done
out="$("$RECIPES/llama/install.sh" --help)"
if [[ "$out" == *--cuda-only* ]]; then ok "llama/install.sh --help documents --cuda-only"; else bad "llama/install.sh --help documents --cuda-only"; fi
out="$("$RECIPES/llama/run.sh" --help)"
for word in serve run bench cli --split CUDA0,MTL0; do
  if [[ "$out" == *"$word"* ]]; then ok "llama/run.sh --help documents $word"; else bad "llama/run.sh --help documents $word"; fi
done

# --- 2. Static isolation ---------------------------------------------------------
isolation_re='\.\./\.\./build/|/build/macnv|src/macnv|src/tinynv|scripts/macnv-nvcc'
for app in "${APPS[@]}"; do
  for script in install.sh run.sh; do
    hits="$(grep -nE "$isolation_re" "$RECIPES/$app/$script" || true)"
    if [[ -z "$hits" ]]; then ok "$app/$script never reads the macnv build or source tree"; else bad "$app/$script never reads the macnv build or source tree" "$hits"; fi
  done
  # shellcheck disable=SC2016
  if grep -q 'apps/\$APP/bin' "$RECIPES/$app/install.sh" && grep -q 'exec cuda --' "$RECIPES/$app/run.sh"; then
    ok "$app recipe installs under apps/<app>/bin and runs through macnv exec cuda"
  else
    bad "$app recipe installs under apps/<app>/bin and runs through macnv exec cuda"
  fi
done

foreign_hits="$(grep -rniIE 'macrdna|vulkan|radv' "$RECIPES/llama" "$RECIPES/sd" || true)"
if [[ -z "$foreign_hits" ]]; then ok "CUDA recipes never reference another driver stack"; else bad "CUDA recipes never reference another driver stack" "$foreign_hits"; fi
foreign_hits="$(grep -rniIE 'macrdna|radv|radeon|mlg_|r9700|amdgpu' "$RECIPES/gaming" || true)"
if [[ -z "$foreign_hits" ]]; then ok "gaming recipe never references another driver stack"; else bad "gaming recipe never references another driver stack" "$foreign_hits"; fi
gaming_isolation_re='\.\./\.\./build/|/build/nvk|/build/macnv|build-nvk|src/macnv'
hits="$(grep -nE "$gaming_isolation_re" "$RECIPES"/gaming/*.sh || true)"
if [[ -z "$hits" ]]; then ok "gaming recipe never reads the macnv build or source tree"; else bad "gaming recipe never reads the macnv build or source tree" "$hits"; fi

path_hits="$(grep -rnIE '/Users/|/home/[a-z]' "$RECIPES" || true)"
if [[ -z "$path_hits" ]]; then ok "no local machine paths in recipes/"; else bad "no local machine paths in recipes/" "$path_hits"; fi

# --- 3. Pins -------------------------------------------------------------------------
if grep -q "$LLAMA_COMMIT" "$RECIPES/llama/install.sh" && grep -q 'UPSTREAM_TAG="b11379"' "$RECIPES/llama/install.sh"; then
  ok "llama pins b11379 ($LLAMA_COMMIT)"
else
  bad "llama pins b11379 ($LLAMA_COMMIT)"
fi
if grep -q "UPSTREAM_COMMIT=\"$SD_COMMIT\"" "$RECIPES/sd/install.sh"; then
  ok "sd pins $SD_COMMIT"
else
  bad "sd pins $SD_COMMIT"
fi

# --- 4. --dry-run SDK prerequisite validation -----------------------------------
EMPTY="$TMP/empty-prefix"
MOCK="$TMP/prefix"
mkdir -p "$EMPTY"
mkdir -p "$MOCK/bin" "$MOCK/lib" "$MOCK/share/macnv/cuda-sysroot/include"
for lib in libcuda libcudart libcublas; do : > "$MOCK/lib/$lib.dylib"; done
# macnv-nvcc stub: --print-arch reports $STUB_NVCC_ARCH, or fails like an
# undetectable GPU.
cat > "$MOCK/bin/macnv-nvcc" <<'EOF'
#!/usr/bin/env bash
[[ "${1:-}" == --print-arch && -n "${STUB_NVCC_ARCH:-}" ]] || exit 1
printf '%s\n' "$STUB_NVCC_ARCH"
EOF
chmod +x "$MOCK/bin/macnv-nvcc"

export MACNV_APP_SRC_DIR="$TMP/src-checkout"

expect_commit() { # app
  case "$1" in llama) echo "$LLAMA_COMMIT" ;; sd) echo "$SD_COMMIT" ;; esac
}
expect_binaries() { # app
  case "$1" in
    llama) echo "llama-server llama-cli llama-completion llama-bench test-backend-ops" ;;
    sd) echo "sd-cli sd-server" ;;
  esac
}
SDK_PIECES=(bin/macnv-nvcc lib/libcuda.dylib lib/libcudart.dylib lib/libcublas.dylib share/macnv/cuda-sysroot/include)

# partial_prefix <name> <piece to leave out>: a copy of the mock prefix without one piece.
partial_prefix() {
  local dir="$TMP/partial-$1"
  rm -rf "$dir"
  cp -R "$MOCK" "$dir"
  rm -rf "${dir:?}/$2"
  printf '%s\n' "$dir"
}

for app in "${APPS[@]}"; do
  inst="$RECIPES/$app/install.sh"

  out="$("$inst" --dry-run --prefix "$EMPTY" 2>&1)"; rc=$?
  all_named=1
  for piece in "${SDK_PIECES[@]}"; do [[ "$out" == *"$piece"* ]] || all_named=0; done
  if [[ $rc -eq 1 && $all_named -eq 1 ]]; then
    ok "$app dry-run fails cleanly against an empty prefix and names every missing SDK piece"
  else
    bad "$app dry-run fails cleanly against an empty prefix and names every missing SDK piece (rc=$rc)" "$out"
  fi
  if [[ ! -e "$MACNV_APP_SRC_DIR" && ! -e "$EMPTY/apps" ]]; then ok "$app failed dry-run changes nothing"; else bad "$app failed dry-run changes nothing"; fi

  for piece in "${SDK_PIECES[@]}"; do
    partial="$(partial_prefix "$app-${piece//\//-}" "$piece")"
    out="$("$inst" --dry-run --prefix "$partial" 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$out" == *"$piece"* ]]; then ok "$app dry-run requires $piece"; else bad "$app dry-run requires $piece (rc=$rc)" "$out"; fi
  done
  partial="$(partial_prefix "$app-nvcc-mode" bin/nothing)"
  chmod -x "$partial/bin/macnv-nvcc"
  out="$("$inst" --dry-run --prefix "$partial" 2>&1)"; rc=$?
  if [[ $rc -eq 1 && "$out" == *bin/macnv-nvcc* ]]; then ok "$app dry-run requires an executable macnv-nvcc"; else bad "$app dry-run requires an executable macnv-nvcc (rc=$rc)" "$out"; fi

  out="$("$inst" --dry-run --prefix "$MOCK" 2>&1)"; rc=$?
  if [[ $rc -eq 0 ]]; then ok "$app dry-run succeeds against a mock prefix"; else bad "$app dry-run succeeds against a mock prefix (rc=$rc)" "$out"; fi
  if [[ "$out" == *"$(expect_commit "$app")"* ]]; then ok "$app dry-run prints the pinned commit"; else bad "$app dry-run prints the pinned commit" "$out"; fi
  all_dests=1
  for bin in $(expect_binaries "$app"); do
    [[ "$out" == *"$MOCK/apps/$app/bin/$bin"* ]] || { all_dests=0; bad "$app dry-run prints $MOCK/apps/$app/bin/$bin" "$out"; }
  done
  (( all_dests )) && ok "$app dry-run prints every destination under <prefix>/apps/$app/bin/"
  if [[ "$out" == *"-DCMAKE_CUDA_COMPILER=$MOCK/bin/macnv-nvcc"* &&
        "$out" == *"-DCUDA_cuda_driver_LIBRARY=$MOCK/lib/libcuda.dylib"* &&
        "$out" == *"-DCUDA_cudart_LIBRARY=$MOCK/lib/libcudart.dylib"* &&
        "$out" == *"-DCUDA_cublas_LIBRARY=$MOCK/lib/libcublas.dylib"* &&
        "$out" == *"-DCUDAToolkit_ROOT=$MOCK/share/macnv/cuda-sysroot"* ]]; then
    ok "$app builds with the prefix's macnv-nvcc, libcuda, libcudart, libcublas and CUDA sysroot"
  else
    bad "$app builds with the prefix's macnv-nvcc, libcuda, libcudart, libcublas and CUDA sysroot" "$out"
  fi
  if [[ "$out" == *"-DCMAKE_CUDA_ARCHITECTURES=86 "* && "$out" == *"sm_86 (auto: default)"* ]]; then
    ok "$app auto arch falls back to sm_86"
  else
    bad "$app auto arch falls back to sm_86" "$out"
  fi
  if [[ ! -e "$MACNV_APP_SRC_DIR" && ! -e "$MOCK/apps" && -z "$(ls -A "$HOME")" ]]; then ok "$app dry-run changes nothing"; else bad "$app dry-run changes nothing"; fi
  if [[ "$out" == *"$MACNV_APP_SRC_DIR"* ]]; then ok "$app dry-run honours MACNV_APP_SRC_DIR"; else bad "$app dry-run honours MACNV_APP_SRC_DIR" "$out"; fi

  out="$(MACNV_HOME="$MOCK" "$inst" --dry-run 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"$MOCK/apps/$app/bin"* ]]; then ok "$app dry-run defaults the prefix to MACNV_HOME"; else bad "$app dry-run defaults the prefix to MACNV_HOME (rc=$rc)" "$out"; fi

  out="$("$inst" --dry-run --reconfigure --prefix "$MOCK" 2>&1)"; rc=$?
  if [[ $rc -eq 0 ]]; then ok "$app dry-run accepts --reconfigure"; else bad "$app dry-run accepts --reconfigure (rc=$rc)" "$out"; fi

  out="$(STUB_NVCC_ARCH=sm_89 "$inst" --dry-run --prefix "$MOCK" 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"-DCMAKE_CUDA_ARCHITECTURES=89 "* && "$out" == *"auto: macnv-nvcc --print-arch"* ]]; then
    ok "$app auto arch uses the prefix's macnv-nvcc --print-arch"
  else
    bad "$app auto arch uses the prefix's macnv-nvcc --print-arch (rc=$rc)" "$out"
  fi
  out="$(STUB_NVCC_ARCH=sm_89 "$inst" --dry-run --arch sm_120 --prefix "$MOCK" 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"-DCMAKE_CUDA_ARCHITECTURES=120 "* ]]; then ok "$app --arch sm_120 overrides detection"; else bad "$app --arch sm_120 overrides detection (rc=$rc)" "$out"; fi
  out="$("$inst" --dry-run --arch=sm86 --prefix "$MOCK" 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"-DCMAKE_CUDA_ARCHITECTURES=86 "* ]]; then ok "$app --arch=sm86 is normalized to sm_86"; else bad "$app --arch=sm86 is normalized to sm_86 (rc=$rc)" "$out"; fi
  "$inst" --dry-run --arch gfx1201 --prefix "$MOCK" >/dev/null 2>&1; rc=$?
  if [[ $rc -eq 2 ]]; then ok "$app rejects a malformed --arch with exit 2"; else bad "$app rejects a malformed --arch with exit 2 (rc=$rc)"; fi
done

out="$("$RECIPES/llama/install.sh" --dry-run --cuda-only --prefix "$MOCK" 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *-DGGML_METAL=OFF* && "$out" == *-DGGML_CUDA=ON* ]]; then ok "llama --cuda-only configures -DGGML_METAL=OFF"; else bad "llama --cuda-only configures -DGGML_METAL=OFF (rc=$rc)" "$out"; fi
out="$("$RECIPES/llama/install.sh" --dry-run --prefix "$MOCK" 2>&1)"
if [[ "$out" == *-DGGML_METAL=ON* && "$out" == *-DGGML_CUDA=ON* && "$out" == *-DLLAMA_BUILD_SERVER=ON* && "$out" == *-DLLAMA_BUILD_TESTS=ON* ]]; then
  ok "llama default build enables CUDA, Metal, server and tests"
else
  bad "llama default build enables CUDA, Metal, server and tests" "$out"
fi
out="$("$RECIPES/sd/install.sh" --dry-run --prefix "$MOCK" 2>&1)"
if [[ "$out" == *-DSD_CUDA=ON* && "$out" == *-DSD_METAL=OFF* ]]; then ok "sd builds -DSD_CUDA=ON"; else bad "sd builds -DSD_CUDA=ON" "$out"; fi

# A relative --prefix is resolved against the current directory.
out="$(cd "$TMP" && "$RECIPES/sd/install.sh" --dry-run --prefix prefix 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"$MOCK/apps/sd/bin/sd-cli"* ]]; then ok "relative --prefix is made absolute"; else bad "relative --prefix is made absolute (rc=$rc)" "$out"; fi

# --- 5. run.sh command construction against a stub macnv --------------------------
STUB="$MOCK/bin/macnv"
cat > "$STUB" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$@" > "${STUB_ARGS_FILE:?}"
EOF
chmod +x "$STUB"
for app_bins in "llama:llama-cli llama-completion llama-server llama-bench test-backend-ops" "sd:sd-cli sd-server"; do
  app="${app_bins%%:*}"
  mkdir -p "$MOCK/apps/$app/bin"
  for bin in ${app_bins#*:}; do printf '#!/bin/sh\nexit 0\n' > "$MOCK/apps/$app/bin/$bin"; chmod +x "$MOCK/apps/$app/bin/$bin"; done
done
export STUB_ARGS_FILE="$TMP/stub-args"

# run_case <description> <expected args, one per line> <run.sh args...>
run_case() {
  local desc="$1" expected="$2"; shift 2
  rm -f "$STUB_ARGS_FILE"
  local out rc actual
  out="$("$@" 2>&1)"; rc=$?
  actual="$(cat "$STUB_ARGS_FILE" 2>/dev/null || true)"
  if [[ $rc -eq 0 && "$actual" == "$expected" ]]; then ok "$desc"; else bad "$desc (rc=$rc)" "expected:
$expected
actual:
$actual
$out"; fi
}

L="$MOCK/apps/llama/bin"
run_case "llama bench: CUDA0 preset through macnv exec cuda" \
"exec
cuda
--
$L/llama-bench
-m
m.gguf
-dev
CUDA0
-ngl
99" \
  "$RECIPES/llama/run.sh" --prefix "$MOCK" bench -m m.gguf

run_case "llama serve: --split CUDA0,MTL0 preset adds layer split and tensor split" \
"exec
cuda
--
$L/llama-server
-m
m.gguf
-dev
CUDA0,MTL0
-ngl
99
-sm
layer
-ts
3,1
--port
8080" \
  "$RECIPES/llama/run.sh" --prefix "$MOCK" serve --split --ts 3,1 -m m.gguf -- --port 8080

run_case "llama serve: -dev CUDA0,MTL0 with an explicit -sm row" \
"exec
cuda
--
$L/llama-server
-m
m.gguf
-dev
CUDA0,MTL0
-ngl
40
-sm
row" \
  "$RECIPES/llama/run.sh" --prefix "$MOCK" serve -dev CUDA0,MTL0 -sm row -ngl 40 -m m.gguf

run_case "llama run: pass-through arguments reach llama-completion" \
"exec
cuda
--
$L/llama-completion
-m
m.gguf
-dev
CUDA0
-ngl
99
-p
hello" \
  "$RECIPES/llama/run.sh" --prefix "$MOCK" run -m m.gguf -p hello

run_case "llama cli: llama-cli through macnv exec cuda" \
"exec
cuda
--
$L/llama-cli
-m
m.gguf
-dev
CUDA0
-ngl
99" \
  "$RECIPES/llama/run.sh" --prefix "$MOCK" cli -m m.gguf

run_case "llama bench: --split --ts uses '/' separator for llama-bench" \
"exec
cuda
--
$L/llama-bench
-m
m.gguf
-dev
CUDA0/MTL0
-ngl
99
-sm
layer
-ts
50/50" \
  "$RECIPES/llama/run.sh" --prefix "$MOCK" bench -m m.gguf --split --ts 50,50

run_case "llama test-ops with arguments runs only test-backend-ops" \
"exec
cuda
--
$L/test-backend-ops
test
-o
ADD" \
  "$RECIPES/llama/run.sh" --prefix "$MOCK" test-ops -o ADD

out="$("$RECIPES/llama/run.sh" --prefix "$MOCK" --dry-run test-ops 2>&1)"
if [[ "$(grep -c . <<<"$out")" -eq 2 && "$out" == *"-o ADD"* && "$out" == *"-o MUL_MAT"* ]]; then ok "llama test-ops --dry-run prints ADD and MUL_MAT"; else bad "llama test-ops --dry-run prints ADD and MUL_MAT" "$out"; fi

rm -f "$STUB_ARGS_FILE"
out="$("$RECIPES/llama/run.sh" --prefix "$MOCK" --dry-run serve -m m.gguf 2>&1)"; rc=$?
if [[ $rc -eq 0 && ! -e "$STUB_ARGS_FILE" && "$out" == *"$MOCK/bin/macnv exec cuda -- $L/llama-server"* ]]; then ok "llama --dry-run prints the command without running it"; else bad "llama --dry-run prints the command without running it (rc=$rc)" "$out"; fi

"$RECIPES/llama/run.sh" --prefix "$MOCK" bench >/dev/null 2>&1; rc=$?
if [[ $rc -eq 2 ]]; then ok "llama bench without --model fails with exit 2"; else bad "llama bench without --model fails with exit 2 (rc=$rc)"; fi
"$RECIPES/llama/run.sh" --prefix "$MOCK" >/dev/null 2>&1; rc=$?
if [[ $rc -eq 2 ]]; then ok "llama run.sh without a mode fails with exit 2"; else bad "llama run.sh without a mode fails with exit 2 (rc=$rc)"; fi
out="$("$RECIPES/llama/run.sh" --prefix "$EMPTY" bench -m m.gguf 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"not found"* ]]; then ok "llama run.sh fails cleanly without an installed SDK"; else bad "llama run.sh fails cleanly without an installed SDK (rc=$rc)" "$out"; fi
mkdir -p "$TMP/no-app/bin"; cp "$STUB" "$TMP/no-app/bin/macnv"
out="$("$RECIPES/llama/run.sh" --prefix "$TMP/no-app" bench -m m.gguf 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"app install llama"* ]]; then ok "llama run.sh points at 'macnv app install' when the app is missing"; else bad "llama run.sh points at 'macnv app install' when the app is missing (rc=$rc)" "$out"; fi

run_case "sd run: sd-cli through macnv exec cuda" \
"exec
cuda
--
$MOCK/apps/sd/bin/sd-cli
-p
a cat" \
  "$RECIPES/sd/run.sh" --prefix "$MOCK" run -- -p "a cat"

run_case "sd cli: alias for sd-cli" \
"exec
cuda
--
$MOCK/apps/sd/bin/sd-cli
--help" \
  "$RECIPES/sd/run.sh" --prefix "$MOCK" cli -- --help

run_case "sd serve: sd-server through macnv exec cuda" \
"exec
cuda
--
$MOCK/apps/sd/bin/sd-server" \
  "$RECIPES/sd/run.sh" --prefix "$MOCK" serve

out="$("$RECIPES/sd/run.sh" --prefix "$TMP/no-app" serve 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"app install sd"* ]]; then ok "sd run.sh points at 'macnv app install' when the app is missing"; else bad "sd run.sh points at 'macnv app install' when the app is missing (rc=$rc)" "$out"; fi

# run.sh installed at <prefix>/libexec/macnv/recipes/<app>/ finds its own prefix.
for app in "${APPS[@]}"; do
  mkdir -p "$MOCK/libexec/macnv/recipes"
  cp -R "$RECIPES/$app" "$MOCK/libexec/macnv/recipes/$app"
done
out="$("$MOCK/libexec/macnv/recipes/llama/run.sh" --dry-run bench -m m.gguf 2>&1)"
if [[ "$out" == *"$MOCK/bin/macnv"* && "$out" == *"$L/llama-bench"* ]]; then ok "installed llama run.sh resolves its prefix from its own location"; else bad "installed llama run.sh resolves its prefix from its own location" "$out"; fi
out="$("$MOCK/libexec/macnv/recipes/sd/run.sh" --dry-run run 2>&1)"
if [[ "$out" == *"$MOCK/bin/macnv"* && "$out" == *"$MOCK/apps/sd/bin/sd-cli"* ]]; then ok "installed sd run.sh resolves its prefix from its own location"; else bad "installed sd run.sh resolves its prefix from its own location" "$out"; fi
out="$(MACNV_HOME="$TMP/no-app" "$MOCK/libexec/macnv/recipes/sd/run.sh" --dry-run run 2>&1)"
if [[ "$out" == *"$TMP/no-app/bin/macnv"* ]]; then ok "MACNV_HOME takes precedence over the installed location"; else bad "MACNV_HOME takes precedence over the installed location" "$out"; fi

# --- 6. gaming recipe: static contract ---------------------------------------------
GAMING="$RECIPES/gaming"
GAMING_DXVK_SHA256="7ee0bef415910c943d3bda47d9d6821b9c8ca7a74f1e9f6151707d268cf3ce7f"
GAMING_VKD3D_SHA256="ac70ccfe01d610b51ca67a0a44e4f24f5da29c665facc0c2faf47e0818d23168"
GAMING_VULKAN_VERSION="1.4.363.0"
GAMING_VULKAN_HEADERS_SHA256="4a078be12bef21cfebc09d878b77a63cff9d68f899254a0b00d0e37ef73e7f7e"
GAMING_VULKAN_LOADER_SHA256="941eff558fc74f248745fb7df367640cf89a8457f216dae498a74ae14b6ba6f7"
OVERRIDES="d3d8,d3d9,d3d10core,d3d11,d3d12,d3d12core,dxgi=n,b"

# expect_exit <description> <exit code> <command...>
expect_exit() {
  local desc="$1" want="$2" rc; shift 2
  "$@" >/dev/null 2>&1; rc=$?
  if [[ $rc -eq $want ]]; then ok "$desc"; else bad "$desc (rc=$rc, want $want)"; fi
}

for script in install.sh run.sh bottle.sh; do
  f="$GAMING/$script"
  check "gaming/$script exists and is executable" test -x "$f"
  check "gaming/$script passes bash -n under /bin/bash" /bin/bash -n "$f"
  out="$("$f" --help 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *Usage:* ]]; then ok "gaming/$script --help prints usage"; else bad "gaming/$script --help prints usage (rc=$rc)" "$out"; fi
  expect_exit "gaming/$script rejects unknown options with exit 2" 2 "$f" --definitely-not-an-option
done
check "gaming/README.md exists" test -f "$GAMING/README.md"
out="$("$GAMING/install.sh" --help)"
for word in --prefix --dry-run --reconfigure --no-vulkan-loader cmake MACNV_GAMING_DXVK_URL MACNV_GAMING_DXVK_SHA256 \
  MACNV_GAMING_VKD3D_URL MACNV_GAMING_VKD3D_SHA256 MACNV_GAMING_VULKAN_HEADERS_URL MACNV_GAMING_VULKAN_HEADERS_SHA256 \
  MACNV_GAMING_VULKAN_LOADER_URL MACNV_GAMING_VULKAN_LOADER_SHA256; do
  if [[ "$out" == *"$word"* ]]; then ok "gaming/install.sh --help documents $word"; else bad "gaming/install.sh --help documents $word"; fi
done
out="$("$GAMING/run.sh" --help)"
for word in --prefix --dry-run --crossover --bottle --wine --dxvk-hud bottle; do
  if [[ "$out" == *"$word"* ]]; then ok "gaming/run.sh --help documents $word"; else bad "gaming/run.sh --help documents $word"; fi
done
out="$("$GAMING/bottle.sh" --help)"
for word in list status enable disable --dry-run --force --hud --socket CX_BOTTLE_PATH; do
  if [[ "$out" == *"$word"* ]]; then ok "gaming/bottle.sh --help documents $word"; else bad "gaming/bottle.sh --help documents $word"; fi
done

# Pins and the universal loader build flags.
# shellcheck disable=SC2016
for pin in 'DXVK_VERSION="2.6.1"' 'VKD3D_VERSION="2.14.1"' "VULKAN_LOADER_VERSION=\"$GAMING_VULKAN_VERSION\"" \
  "$GAMING_DXVK_SHA256" "$GAMING_VKD3D_SHA256" "$GAMING_VULKAN_HEADERS_SHA256" "$GAMING_VULKAN_LOADER_SHA256" \
  'CMAKE_OSX_ARCHITECTURES="arm64;x86_64"' 'CMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_MIN_VERSION"' ':-15.0}}'; do
  if grep -qF -- "$pin" "$GAMING/install.sh"; then ok "gaming/install.sh pins $pin"; else bad "gaming/install.sh pins $pin"; fi
done

# --- 6a. gaming install.sh --dry-run and prefix validation -------------------------------
new_sdk() {
  mkdir -p "$1/lib" "$1/share/vulkan/icd.d" "$1/bin"
  : > "$1/lib/libvulkan_nouveau.dylib"
  : > "$1/share/vulkan/icd.d/macnv_nouveau_icd.json"
}
GP="$TMP/gaming-dry"
new_sdk "$GP"
out="$("$GAMING/install.sh" --prefix "$GP" --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"v2.6.1"* && "$out" == *"v2.14.1"* && "$out" == *"sha256 $GAMING_DXVK_SHA256"* &&
      "$out" == *"sha256 $GAMING_VKD3D_SHA256"* && "$out" == *"Vulkan-Loader/archive/refs/tags/vulkan-sdk-$GAMING_VULKAN_VERSION.tar.gz"* &&
      "$out" == *"sha256 $GAMING_VULKAN_LOADER_SHA256"* && "$out" == *"install bin:  $GP/apps/gaming/bin/macnv-wine"* &&
      "$out" == *"install lib:  $GP/apps/gaming/lib/libvulkan.1.dylib"* ]]; then
  ok "gaming install.sh --dry-run prints the pinned plan under <prefix>/apps/gaming"
else
  bad "gaming install.sh --dry-run prints the pinned plan under <prefix>/apps/gaming (rc=$rc)" "$out"
fi
if [[ ! -e "$GP/apps" ]]; then ok "gaming install.sh --dry-run changes nothing"; else bad "gaming install.sh --dry-run changes nothing"; fi
if [[ "$out" == *"no x86_64 slice for: libvulkan_nouveau"* ]]; then ok "gaming install.sh warns when libvulkan_nouveau.dylib has no x86_64 slice"; else bad "gaming install.sh warns when libvulkan_nouveau.dylib has no x86_64 slice" "$out"; fi
out="$("$GAMING/install.sh" --prefix "$GP" --no-vulkan-loader --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" != *"vulkan-loader"* && "$out" != *"install lib"* ]]; then ok "gaming install.sh --dry-run --no-vulkan-loader leaves the loader out of the plan"; else bad "gaming install.sh --dry-run --no-vulkan-loader leaves the loader out of the plan (rc=$rc)" "$out"; fi

if command -v cc >/dev/null 2>&1 && command -v lipo >/dev/null 2>&1 &&
   echo 'int nvk_stub(void){return 0;}' | cc -arch arm64 -arch x86_64 -dynamiclib -x c - -o "$GP/lib/libvulkan_nouveau.dylib" 2>/dev/null; then
  out="$("$GAMING/install.sh" --prefix "$GP" --dry-run 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"nvk arches:"*"x86_64"* && "$out" != *"no x86_64 slice for: libvulkan_nouveau"* ]]; then
    ok "gaming install.sh recognizes a universal libvulkan_nouveau.dylib"
  else
    bad "gaming install.sh recognizes a universal libvulkan_nouveau.dylib (rc=$rc)" "$out"
  fi
else
  skip "gaming install.sh universal driver detection (no universal toolchain)"
fi

GP_NODRV="$TMP/gaming-no-driver"
new_sdk "$GP_NODRV"; rm -f "$GP_NODRV/lib/libvulkan_nouveau.dylib"
out="$("$GAMING/install.sh" --prefix "$GP_NODRV" --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *libvulkan_nouveau.dylib* && ! -e "$GP_NODRV/apps" ]]; then ok "gaming install.sh requires lib/libvulkan_nouveau.dylib"; else bad "gaming install.sh requires lib/libvulkan_nouveau.dylib (rc=$rc)" "$out"; fi
GP_NOICD="$TMP/gaming-no-icd"
new_sdk "$GP_NOICD"; rm -f "$GP_NOICD/share/vulkan/icd.d/macnv_nouveau_icd.json"
out="$("$GAMING/install.sh" --prefix "$GP_NOICD" --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *macnv_nouveau_icd.json* && ! -e "$GP_NOICD/apps" ]]; then ok "gaming install.sh requires share/vulkan/icd.d/macnv_nouveau_icd.json"; else bad "gaming install.sh requires share/vulkan/icd.d/macnv_nouveau_icd.json (rc=$rc)" "$out"; fi
: > "$GP_NOICD/share/vulkan/icd.d/nouveau_icd.json"
out="$("$GAMING/install.sh" --prefix "$GP_NOICD" --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"$GP_NOICD/share/vulkan/icd.d/nouveau_icd.json"* ]]; then ok "gaming install.sh accepts the staged nouveau_icd.json"; else bad "gaming install.sh accepts the staged nouveau_icd.json (rc=$rc)" "$out"; fi

for var in MACNV_GAMING_DXVK_SHA256 MACNV_GAMING_VKD3D_SHA256 MACNV_GAMING_VULKAN_HEADERS_SHA256 MACNV_GAMING_VULKAN_LOADER_SHA256; do
  expect_exit "gaming install.sh rejects a malformed $var with exit 2" 2 \
    env "$var=not-a-digest" "$GAMING/install.sh" --prefix "$GP" --no-vulkan-loader --dry-run
done
out="$(cd "$TMP" && "$GAMING/install.sh" --prefix gaming-dry --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"$GP/apps/gaming/bin/macnv-wine"* ]]; then ok "gaming install.sh makes a relative --prefix absolute"; else bad "gaming install.sh makes a relative --prefix absolute (rc=$rc)" "$out"; fi
out="$(MACNV_HOME="$GP" "$GAMING/install.sh" --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"$GP/apps/gaming/bin/macnv-wine"* ]]; then ok "gaming install.sh defaults the prefix to MACNV_HOME"; else bad "gaming install.sh defaults the prefix to MACNV_HOME (rc=$rc)" "$out"; fi

# --- 6b. gaming install.sh against fixture archives ------------------------------------------
# Archives with the layout of the pinned releases, served through file:// URLs and checked
# against their own SHA-256: no network.
if command -v zstd >/dev/null 2>&1 && command -v shasum >/dev/null 2>&1 && command -v curl >/dev/null 2>&1; then
  FX="$TMP/gaming-fixture"
  mkdir -p "$FX/src/dxvk-2.6.1/x64" "$FX/src/dxvk-2.6.1/x32" "$FX/src/vkd3d-proton-2.14.1/x64" "$FX/src/vkd3d-proton-2.14.1/x86" "$FX/tmp"
  for dll in d3d8 d3d9 d3d10core d3d11 dxgi; do
    printf 'dxvk-x64-%s\n' "$dll" > "$FX/src/dxvk-2.6.1/x64/$dll.dll"
    printf 'dxvk-x32-%s\n' "$dll" > "$FX/src/dxvk-2.6.1/x32/$dll.dll"
  done
  for dll in d3d12 d3d12core; do
    printf 'vkd3d-x64-%s\n' "$dll" > "$FX/src/vkd3d-proton-2.14.1/x64/$dll.dll"
    printf 'vkd3d-x86-%s\n' "$dll" > "$FX/src/vkd3d-proton-2.14.1/x86/$dll.dll"
  done
  COPYFILE_DISABLE=1 tar -czf "$FX/dxvk.tar.gz" -C "$FX/src" dxvk-2.6.1
  COPYFILE_DISABLE=1 tar -cf - -C "$FX/src" vkd3d-proton-2.14.1 | zstd -q -o "$FX/vkd3d.tar.zst"
  # An archive with the right SHA-256 but without d3d11.dll, and one that is not an archive.
  mkdir -p "$FX/src-bad/dxvk-2.6.1/x64"
  printf 'x\n' > "$FX/src-bad/dxvk-2.6.1/x64/dxgi.dll"
  COPYFILE_DISABLE=1 tar -czf "$FX/dxvk-nolayout.tar.gz" -C "$FX/src-bad" dxvk-2.6.1
  printf 'this is not a tarball\n' > "$FX/dxvk-garbage.tar.gz"
  sha_of() { shasum -a 256 "$1" | awk '{print $1}'; }
  fx_dxvk_url="file://$FX/dxvk.tar.gz"
  fx_dxvk_sha="$(sha_of "$FX/dxvk.tar.gz")"
  fx_vkd3d_url="file://$FX/vkd3d.tar.zst"
  fx_vkd3d_sha="$(sha_of "$FX/vkd3d.tar.zst")"
  # Vulkan-Headers and Vulkan-Loader stand-ins: one header, and a loader that builds
  # loader/libvulkan.1.dylib, both with the top-level directory of a GitHub tag archive.
  fx_vk_headers_url="" fx_vk_loader_url="" fx_vk_headers_sha="" fx_vk_loader_sha=""
  have_vk_tools=1
  for vk_tool in cmake lipo install_name_tool codesign cc; do command -v "$vk_tool" >/dev/null 2>&1 || have_vk_tools=0; done
  if (( have_vk_tools )); then
    mkdir -p "$FX/src/Vulkan-Headers-stub/include/vulkan" "$FX/src/Vulkan-Loader-stub/loader"
    printf '#define VK_HEADER_VERSION 1\n' > "$FX/src/Vulkan-Headers-stub/include/vulkan/vulkan.h"
    cat > "$FX/src/Vulkan-Headers-stub/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.10)
project(VulkanHeadersStub NONE)
option(VULKAN_HEADERS_ENABLE_TESTS "unused" OFF)
option(VULKAN_HEADERS_ENABLE_MODULE "unused" OFF)
install(FILES include/vulkan/vulkan.h DESTINATION include/vulkan)
EOF
    cat > "$FX/src/Vulkan-Loader-stub/loader/stub.c" <<'EOF'
#include <stddef.h>
void *vkGetInstanceProcAddr(void *instance, const char *name) { (void)instance; (void)name; return NULL; }
void *vkGetDeviceProcAddr(void *device, const char *name) { (void)device; (void)name; return NULL; }
EOF
    cat > "$FX/src/Vulkan-Loader-stub/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.10)
project(VulkanLoaderStub C)
option(BUILD_TESTS "unused" OFF)
option(LOADER_USE_UNSAFE_FILE_SEARCH "unused" OFF)
add_library(vulkan SHARED loader/stub.c)
set_target_properties(vulkan PROPERTIES VERSION 1 SOVERSION 1
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/loader")
EOF
    COPYFILE_DISABLE=1 tar -czf "$FX/vulkan-headers.tar.gz" -C "$FX/src" Vulkan-Headers-stub
    COPYFILE_DISABLE=1 tar -czf "$FX/vulkan-loader.tar.gz" -C "$FX/src" Vulkan-Loader-stub
    fx_vk_headers_url="file://$FX/vulkan-headers.tar.gz"; fx_vk_headers_sha="$(sha_of "$FX/vulkan-headers.tar.gz")"
    fx_vk_loader_url="file://$FX/vulkan-loader.tar.gz"; fx_vk_loader_sha="$(sha_of "$FX/vulkan-loader.tar.gz")"
  fi
  fx_cache="$FX/cache"

  # gaming_install <prefix> [install.sh args...]: the installer under the stock /bin/bash
  # against the fixtures; scratch builds go to $FX/tmp.
  gaming_install() {
    local prefix="$1"; shift
    local headers_url="${fx_vk_headers_url:-file://$FX/missing-headers.tar.gz}" loader_url="${fx_vk_loader_url:-file://$FX/missing-loader.tar.gz}"
    TMPDIR="$FX/tmp" MACNV_GAMING_DXVK_URL="$fx_dxvk_url" MACNV_GAMING_DXVK_SHA256="$fx_dxvk_sha" \
      MACNV_GAMING_VKD3D_URL="$fx_vkd3d_url" MACNV_GAMING_VKD3D_SHA256="$fx_vkd3d_sha" \
      MACNV_GAMING_VULKAN_HEADERS_URL="$headers_url" MACNV_GAMING_VULKAN_HEADERS_SHA256="${fx_vk_headers_sha:-$(printf '0%.0s' $(seq 1 64))}" \
      MACNV_GAMING_VULKAN_LOADER_URL="$loader_url" MACNV_GAMING_VULKAN_LOADER_SHA256="${fx_vk_loader_sha:-$(printf '0%.0s' $(seq 1 64))}" \
      MACNV_APP_SRC_DIR="$fx_cache" /bin/bash "${GAMING_INSTALL_SCRIPT:-$GAMING/install.sh}" --prefix "$prefix" "$@"
  }
  # scratch_dirs: the installer's own scratch directories left in $FX/tmp (the compiler
  # leaves temporary directories of its own there).
  scratch_dirs() { find "$FX/tmp" -maxdepth 1 -name 'macnv-vkloader.*'; }
  # tree_state <prefix>: every file and link under <prefix>/apps with its digest or target.
  tree_state() { (cd "$1/apps" && find . \( -type f -o -type l \) | sort | while read -r f; do if [[ -L "$f" ]]; then echo "$f -> $(readlink "$f")"; else echo "$f $(sha_of "$f")"; fi; done); }

  FP="$TMP/gaming-sdk"
  new_sdk "$FP"
  out="$(gaming_install "$FP" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 0 && -x "$FP/apps/gaming/bin/macnv-wine" && "$out" == *"dxvk-2.6.1.tar.gz (SHA-256 verified)"* &&
        "$out" == *"vkd3d-proton-2.14.1.tar.zst (SHA-256 verified)"* ]]; then
    ok "gaming install.sh --no-vulkan-loader installs the launcher from SHA-256 verified archives"
  else
    bad "gaming install.sh --no-vulkan-loader installs the launcher from SHA-256 verified archives (rc=$rc)" "$out"
  fi
  dll_ok=1
  for entry in dxvk/x64/d3d11:dxvk-x64-d3d11 dxvk/x32/dxgi:dxvk-x32-dxgi vkd3d-proton/x64/d3d12:vkd3d-x64-d3d12 vkd3d-proton/x86/d3d12core:vkd3d-x86-d3d12core; do
    [[ "$(cat "$FP/apps/gaming/${entry%%:*}.dll" 2>/dev/null)" == "${entry#*:}" ]] || dll_ok=0
  done
  if (( dll_ok )); then ok "gaming install.sh stages dxvk/{x64,x32} and vkd3d-proton/{x64,x86} directly under apps/gaming"; else bad "gaming install.sh stages dxvk/{x64,x32} and vkd3d-proton/{x64,x86} directly under apps/gaming"; fi
  if [[ ! -e "$FP/apps/gaming/lib/libvulkan.1.dylib" && "$out" != *"Vulkan"* ]]; then ok "gaming install.sh --no-vulkan-loader builds no loader"; else bad "gaming install.sh --no-vulkan-loader builds no loader" "$out"; fi
  if [[ "$(ls -A "$FP/apps")" == gaming && -z "$(find "$fx_cache" "$FP/apps" -name '*.tmp' 2>/dev/null)" && -z "$(scratch_dirs)" ]]; then
    ok "gaming install.sh leaves no stage, .tmp or scratch files behind"
  else
    bad "gaming install.sh leaves no stage, .tmp or scratch files behind" "$(ls -A "$FP/apps" "$FX/tmp")"
  fi

  fx_dxvk_url_good="$fx_dxvk_url"
  fx_dxvk_url="file://$FX/missing.tar.gz"
  out="$(gaming_install "$FP" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"using cached dxvk-2.6.1.tar.gz"* ]]; then ok "gaming install.sh reuses a cached archive that still matches its SHA-256"; else bad "gaming install.sh reuses a cached archive that still matches its SHA-256 (rc=$rc)" "$out"; fi
  fx_dxvk_url="$fx_dxvk_url_good"
  printf 'junk' >> "$fx_cache/dxvk-2.6.1.tar.gz"
  out="$(gaming_install "$FP" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"downloading it again"* && "$(sha_of "$fx_cache/dxvk-2.6.1.tar.gz")" == "$fx_dxvk_sha" ]]; then ok "gaming install.sh replaces a cached archive that fails its SHA-256"; else bad "gaming install.sh replaces a cached archive that fails its SHA-256 (rc=$rc)" "$out"; fi

  # A wrong SHA-256 is rejected before anything is installed.
  FP_BAD="$TMP/gaming-sdk-mismatch"
  new_sdk "$FP_BAD"
  fx_cache="$FX/cache-mismatch"
  good_vkd3d_sha="$fx_vkd3d_sha"; fx_vkd3d_sha="$(printf '0%.0s' $(seq 1 64))"
  out="$(gaming_install "$FP_BAD" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 1 && "$out" == *"SHA-256 mismatch"* && ! -e "$FP_BAD/apps" && ! -e "$fx_cache/vkd3d-proton-2.14.1.tar.zst" &&
        -z "$(find "$fx_cache" -name '*.tmp')" ]]; then
    ok "gaming install.sh rejects an archive with the wrong SHA-256 before installing anything"
  else
    bad "gaming install.sh rejects an archive with the wrong SHA-256 before installing anything (rc=$rc)" "$out"
  fi
  fx_vkd3d_sha="$good_vkd3d_sha"
  fx_dxvk_sha_good="$fx_dxvk_sha"; fx_dxvk_sha="${fx_dxvk_sha_good^^}"
  rm -rf "$fx_cache"
  out="$(gaming_install "$FP_BAD" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 0 && -x "$FP_BAD/apps/gaming/bin/macnv-wine" ]]; then ok "gaming install.sh accepts an upper-case SHA-256"; else bad "gaming install.sh accepts an upper-case SHA-256 (rc=$rc)" "$out"; fi
  fx_dxvk_sha="$fx_dxvk_sha_good"; fx_cache="$FX/cache"

  # Atomic rollback: a bad archive layout or an unreadable archive leaves a fresh prefix without
  # apps/ and an existing installation byte for byte as it was.
  FP_KEEP="$TMP/gaming-sdk-keep"
  new_sdk "$FP_KEEP"
  out="$(gaming_install "$FP_KEEP" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 0 ]]; then
    printf 'marker\n' > "$FP_KEEP/apps/gaming/dxvk/x64/d3d11.dll"
    mkdir -p "$FP_KEEP/apps/gaming/lib"
    : > "$FP_KEEP/apps/gaming/lib/libvulkan.1.dylib"
    ln -s libvulkan.1.dylib "$FP_KEEP/apps/gaming/lib/libvulkan.dylib"
    keep_before="$(tree_state "$FP_KEEP")"
    fx_cache="$FX/cache-layout"
    fx_dxvk_url="file://$FX/dxvk-nolayout.tar.gz"; fx_dxvk_sha="$(sha_of "$FX/dxvk-nolayout.tar.gz")"
    out="$(gaming_install "$FP_KEEP" --no-vulkan-loader 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$out" == *"unexpected archive layout"* && "$(tree_state "$FP_KEEP")" == "$keep_before" &&
          "$(ls -A "$FP_KEEP/apps")" == gaming && -z "$(scratch_dirs)" ]]; then
      ok "gaming install.sh keeps an existing installation intact when an archive has the wrong layout"
    else
      bad "gaming install.sh keeps an existing installation intact when an archive has the wrong layout (rc=$rc)" "$out"
    fi
    fx_cache="$FX/cache-garbage"
    fx_dxvk_url="file://$FX/dxvk-garbage.tar.gz"; fx_dxvk_sha="$(sha_of "$FX/dxvk-garbage.tar.gz")"
    out="$(gaming_install "$FP_KEEP" --no-vulkan-loader 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$out" == *"could not extract"* && "$(tree_state "$FP_KEEP")" == "$keep_before" && -z "$(scratch_dirs)" ]]; then
      ok "gaming install.sh keeps an existing installation intact when an archive cannot be extracted"
    else
      bad "gaming install.sh keeps an existing installation intact when an archive cannot be extracted (rc=$rc)" "$out"
    fi
    fx_dxvk_url="$fx_dxvk_url_good"; fx_dxvk_sha="$fx_dxvk_sha_good"; fx_cache="$FX/cache"
    # --no-vulkan-loader drops a loader staged by an earlier run.
    out="$(gaming_install "$FP_KEEP" --no-vulkan-loader 2>&1)"; rc=$?
    if [[ $rc -eq 0 && ! -e "$FP_KEEP/apps/gaming/lib/libvulkan.1.dylib" && ! -L "$FP_KEEP/apps/gaming/lib/libvulkan.dylib" &&
          "$(cat "$FP_KEEP/apps/gaming/dxvk/x64/d3d11.dll")" == dxvk-x64-d3d11 ]]; then
      ok "gaming install.sh --no-vulkan-loader removes a loader staged by an earlier install"
    else
      bad "gaming install.sh --no-vulkan-loader removes a loader staged by an earlier install (rc=$rc)" "$out"
    fi
  else
    bad "gaming install.sh rollback tests (setup install rc=$rc)" "$out"
  fi
  FP_ROLL="$TMP/gaming-sdk-rollback"
  new_sdk "$FP_ROLL"
  fx_cache="$FX/cache-layout2"
  fx_dxvk_url="file://$FX/dxvk-nolayout.tar.gz"; fx_dxvk_sha="$(sha_of "$FX/dxvk-nolayout.tar.gz")"
  out="$(gaming_install "$FP_ROLL" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 1 && ! -e "$FP_ROLL/apps" && -z "$(scratch_dirs)" ]]; then ok "gaming install.sh leaves a fresh prefix without apps/ when an archive has the wrong layout"; else bad "gaming install.sh leaves a fresh prefix without apps/ when an archive has the wrong layout (rc=$rc)" "$out"; fi
  fx_dxvk_url="$fx_dxvk_url_good"; fx_dxvk_sha="$fx_dxvk_sha_good"; fx_cache="$FX/cache"

  # Missing zstd (Homebrew's directories are appended to PATH by the script: use a copy that
  # leaves PATH alone and a PATH without zstd).
  NO_BREW_PATH="$TMP/gaming-install-no-brew-path.sh"
  sed '/^export PATH=/d' "$GAMING/install.sh" > "$NO_BREW_PATH"
  if ! PATH=/usr/bin:/bin command -v zstd >/dev/null 2>&1; then
    FP_NOZSTD="$TMP/gaming-sdk-no-zstd"
    new_sdk "$FP_NOZSTD"
    out="$(PATH=/usr/bin:/bin /bin/bash "$NO_BREW_PATH" --prefix "$FP_NOZSTD" --no-vulkan-loader 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$out" == *zstd* && ! -e "$FP_NOZSTD/apps" ]]; then ok "gaming install.sh without zstd fails before touching <prefix>/apps"; else bad "gaming install.sh without zstd fails before touching <prefix>/apps (rc=$rc)" "$out"; fi
    out="$(PATH=/usr/bin:/bin /bin/bash "$NO_BREW_PATH" --prefix "$FP_NOZSTD" --dry-run 2>&1)"; rc=$?
    if [[ $rc -eq 0 && "$out" == *warning*zstd* ]]; then ok "gaming install.sh --dry-run only warns about a missing zstd"; else bad "gaming install.sh --dry-run only warns about a missing zstd (rc=$rc)" "$out"; fi
  else
    skip "gaming install.sh without zstd (zstd is on the system PATH)"
  fi

  # The universal Khronos loader.
  if (( have_vk_tools )); then
    FP_VK="$TMP/gaming-sdk-loader"
    new_sdk "$FP_VK"
    out="$(gaming_install "$FP_VK" 2>&1)"; rc=$?
    fx_lib="$FP_VK/apps/gaming/lib/libvulkan.1.dylib"
    fx_lib_archs="$(lipo -archs "$fx_lib" 2>/dev/null)"
    if [[ $rc -eq 0 && " $fx_lib_archs " == *" arm64 "* && " $fx_lib_archs " == *" x86_64 "* ]]; then
      ok "gaming install.sh builds libvulkan.1.dylib as a universal arm64 + x86_64 library"
    else
      bad "gaming install.sh builds libvulkan.1.dylib as a universal arm64 + x86_64 library (rc=$rc, archs: $fx_lib_archs)" "$out"
    fi
    vk_ids_ok=1
    for vk_arch in arm64 x86_64; do
      [[ "$(otool -arch "$vk_arch" -D "$fx_lib" 2>/dev/null | tail -n 1)" == "@rpath/libvulkan.1.dylib" ]] || vk_ids_ok=0
    done
    if (( vk_ids_ok )); then ok "gaming install.sh gives libvulkan.1.dylib the install name @rpath/libvulkan.1.dylib in both slices"; else bad "gaming install.sh gives libvulkan.1.dylib the install name @rpath/libvulkan.1.dylib in both slices"; fi
    if [[ -L "$FP_VK/apps/gaming/lib/libvulkan.dylib" && "$(readlink "$FP_VK/apps/gaming/lib/libvulkan.dylib")" == libvulkan.1.dylib ]]; then ok "gaming install.sh links libvulkan.dylib to libvulkan.1.dylib"; else bad "gaming install.sh links libvulkan.dylib to libvulkan.1.dylib"; fi
    if codesign --verify --strict "$fx_lib" >/dev/null 2>&1 && nm -gU "$fx_lib" 2>/dev/null | grep -q 'vkGetInstanceProcAddr'; then ok "gaming install.sh signs libvulkan.1.dylib and keeps its exports"; else bad "gaming install.sh signs libvulkan.1.dylib and keeps its exports"; fi
    if otool -l -arch arm64 "$fx_lib" 2>/dev/null | grep -q 'minos 15.0' && otool -l -arch x86_64 "$fx_lib" 2>/dev/null | grep -q 'minos 15.0'; then ok "gaming install.sh builds the loader for macOS 15.0 by default"; else bad "gaming install.sh builds the loader for macOS 15.0 by default"; fi
    if [[ "$(ls -A "$FP_VK/apps")" == gaming && -z "$(scratch_dirs)" ]]; then ok "gaming install.sh removes its loader build directory"; else bad "gaming install.sh removes its loader build directory" "$(scratch_dirs)"; fi

    # A loader that fails to build leaves a fresh prefix untouched and an existing install intact.
    mkdir -p "$FX/src-broken"; rm -rf "$FX/src-broken/Vulkan-Loader-stub"
    cp -R "$FX/src/Vulkan-Loader-stub" "$FX/src-broken/Vulkan-Loader-stub"
    printf 'cmake_minimum_required(VERSION 3.10)\nproject(BrokenLoader C)\nmessage(FATAL_ERROR "stub Vulkan-Loader is broken")\n' > "$FX/src-broken/Vulkan-Loader-stub/CMakeLists.txt"
    COPYFILE_DISABLE=1 tar -czf "$FX/vulkan-loader-broken.tar.gz" -C "$FX/src-broken" Vulkan-Loader-stub
    good_loader_url="$fx_vk_loader_url"; good_loader_sha="$fx_vk_loader_sha"
    fx_vk_loader_url="file://$FX/vulkan-loader-broken.tar.gz"; fx_vk_loader_sha="$(sha_of "$FX/vulkan-loader-broken.tar.gz")"
    FP_BROKEN="$TMP/gaming-sdk-broken-loader"
    new_sdk "$FP_BROKEN"
    fx_cache="$FX/cache-broken"
    out="$(gaming_install "$FP_BROKEN" 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$out" == *"could not configure Vulkan-Loader"* && ! -e "$FP_BROKEN/apps" && -z "$(scratch_dirs)" ]]; then
      ok "gaming install.sh leaves <prefix>/apps untouched when the loader build fails"
    else
      bad "gaming install.sh leaves <prefix>/apps untouched when the loader build fails (rc=$rc)" "$out"
    fi
    keep_vk_before="$(tree_state "$FP_VK")"
    out="$(gaming_install "$FP_VK" --reconfigure 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$(tree_state "$FP_VK")" == "$keep_vk_before" && "$(ls -A "$FP_VK/apps")" == gaming && -z "$(scratch_dirs)" ]]; then
      ok "gaming install.sh keeps an existing installation intact when the loader build fails on reconfigure"
    else
      bad "gaming install.sh keeps an existing installation intact when the loader build fails on reconfigure (rc=$rc)" "$out"
    fi
    fx_vk_loader_url="$good_loader_url"; fx_vk_loader_sha="$good_loader_sha"; fx_cache="$FX/cache"
  else
    skip "gaming install.sh universal loader build (cmake, lipo, install_name_tool, codesign or cc missing)"
  fi

  # --- 6c. run.sh and macnv-wine against the installed fixture -------------------------------
  # Stand-ins: `macnv exec vulkan -- <command...>` runs the command, and Wine records how it
  # was started (wineboot -u creates the prefix skeleton).
  cat > "$FP/bin/macnv" <<'EOF'
#!/usr/bin/env bash
[[ "${1:-}" == exec && "${2:-}" == vulkan ]] || exit 64
shift 2
[[ "${1:-}" != -- ]] || shift
exec "$@"
EOF
  cat > "$FX/wine" <<'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" == wineboot ]]; then
  echo "$*" >> "${STUB_WINE_LOG:?}"
  mkdir -p "$WINEPREFIX/drive_c/windows/system32" "$WINEPREFIX/drive_c/windows/syswow64"
  exit 0
fi
printf '%s\n' "$@" > "${STUB_WINE_ARGS:?}"
printf 'WINEPREFIX=%s\nWINEDLLOVERRIDES=%s\nDXVK_HUD=%s\nSDL_VULKAN_LIBRARY=%s\nDYLD_FALLBACK_LIBRARY_PATH=%s\n' \
  "${WINEPREFIX-}" "${WINEDLLOVERRIDES-}" "${DXVK_HUD-}" "${SDL_VULKAN_LIBRARY-}" "${DYLD_FALLBACK_LIBRARY_PATH-}" >> "$STUB_WINE_ARGS"
EOF
  chmod +x "$FP/bin/macnv" "$FX/wine"
  export STUB_WINE_LOG="$FX/wine.log" STUB_WINE_ARGS="$FX/wine.args"
  GAMING_RUN="$GAMING/run.sh"
  wine_run() { /bin/bash "$GAMING_RUN" --prefix "$FP" --wine "$FX/wine" "$@"; }
  wine_args_line() { sed -n "s/^$1=//p" "$STUB_WINE_ARGS"; }
  rm -f "$FP/apps/gaming/lib/libvulkan.1.dylib" "$FP/apps/gaming/lib/libvulkan.dylib"

  BOTTLE="$TMP/Games/new bottle"
  rm -f "$STUB_WINE_LOG" "$STUB_WINE_ARGS"
  out="$(wine_run --bottle "$BOTTLE" game.exe -windowed 2>&1)"; rc=$?
  expected="game.exe
-windowed
WINEPREFIX=$BOTTLE
WINEDLLOVERRIDES=$OVERRIDES
DXVK_HUD=
SDL_VULKAN_LIBRARY=
DYLD_FALLBACK_LIBRARY_PATH="
  if [[ $rc -eq 0 && "$(cat "$STUB_WINE_ARGS" 2>/dev/null)" == "$expected" ]]; then
    ok "gaming run.sh starts Wine through macnv exec vulkan with the bottle and the DXVK/vkd3d-proton overrides"
  else
    bad "gaming run.sh starts Wine through macnv exec vulkan with the bottle and the DXVK/vkd3d-proton overrides (rc=$rc)" "$out
$(cat "$STUB_WINE_ARGS" 2>/dev/null)"
  fi
  if [[ "$(cat "$STUB_WINE_LOG" 2>/dev/null)" == "wineboot -u" ]]; then ok "macnv-wine initializes a new --bottle prefix with wineboot -u"; else bad "macnv-wine initializes a new --bottle prefix with wineboot -u" "$(cat "$STUB_WINE_LOG" 2>/dev/null)"; fi
  sys32="$BOTTLE/drive_c/windows/system32"; syswow64="$BOTTLE/drive_c/windows/syswow64"
  if [[ "$(cat "$sys32/d3d11.dll" "$sys32/dxgi.dll" "$sys32/d3d12.dll" "$sys32/d3d12core.dll" 2>/dev/null)" == "dxvk-x64-d3d11
dxvk-x64-dxgi
vkd3d-x64-d3d12
vkd3d-x64-d3d12core" ]]; then ok "macnv-wine stages the 64-bit DLLs into system32"; else bad "macnv-wine stages the 64-bit DLLs into system32"; fi
  if [[ "$(cat "$syswow64/d3d11.dll" "$syswow64/dxgi.dll" "$syswow64/d3d12.dll" "$syswow64/d3d12core.dll" 2>/dev/null)" == "dxvk-x32-d3d11
dxvk-x32-dxgi
vkd3d-x86-d3d12
vkd3d-x86-d3d12core" ]]; then ok "macnv-wine stages the 32-bit DLLs into syswow64"; else bad "macnv-wine stages the 32-bit DLLs into syswow64"; fi

  out="$(wine_run --bottle "$BOTTLE" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(grep -c . "$STUB_WINE_LOG")" -eq 1 ]]; then ok "macnv-wine leaves an existing prefix alone"; else bad "macnv-wine leaves an existing prefix alone (rc=$rc)" "$out"; fi
  out="$(WINEDLLOVERRIDES=mscoree=d wine_run --bottle "$BOTTLE" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(wine_args_line WINEDLLOVERRIDES)" == "mscoree=d;$OVERRIDES" ]]; then
    ok "gaming run.sh keeps the caller's WINEDLLOVERRIDES"
  else
    bad "gaming run.sh keeps the caller's WINEDLLOVERRIDES (rc=$rc)" "$out
$(cat "$STUB_WINE_ARGS")"
  fi
  out="$(wine_run --dxvk-hud --bottle "$BOTTLE" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(wine_args_line DXVK_HUD)" == fps ]]; then ok "gaming run.sh --dxvk-hud sets DXVK_HUD=fps"; else bad "gaming run.sh --dxvk-hud sets DXVK_HUD=fps (rc=$rc)" "$out"; fi
  out="$(wine_run --dxvk-hud=full --bottle "$BOTTLE" run -- game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(wine_args_line DXVK_HUD)" == full && "$(head -n 1 "$STUB_WINE_ARGS")" == game.exe ]]; then ok "gaming run.sh --dxvk-hud=<spec> and the run mode word"; else bad "gaming run.sh --dxvk-hud=<spec> and the run mode word (rc=$rc)" "$out"; fi

  rm -f "$STUB_WINE_LOG" "$STUB_WINE_ARGS"
  out="$(wine_run game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && ! -e "$HOME/.wine" && ! -e "$STUB_WINE_LOG" && -f "$STUB_WINE_ARGS" ]]; then ok "macnv-wine does not create the default ~/.wine prefix"; else bad "macnv-wine does not create the default ~/.wine prefix (rc=$rc)" "$out"; fi
  out="$(/bin/bash "$GAMING_RUN" --prefix "$FP" --wine "$FX/no-such-wine" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 1 && "$out" == *"not found or not executable"* ]]; then ok "macnv-wine fails cleanly when Wine is not executable"; else bad "macnv-wine fails cleanly when Wine is not executable (rc=$rc)" "$out"; fi

  # The staged universal loader: SDL and standard Wine find it first.
  : > "$FP/apps/gaming/lib/libvulkan.1.dylib"
  FLIB="$FP/apps/gaming/lib/libvulkan.1.dylib"
  out="$(wine_run --bottle "$BOTTLE" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(wine_args_line SDL_VULKAN_LIBRARY)" == "$FLIB" ]]; then
    ok "gaming run.sh points SDL_VULKAN_LIBRARY at the staged universal loader"
  else
    bad "gaming run.sh points SDL_VULKAN_LIBRARY at the staged universal loader (rc=$rc)" "$out
$(cat "$STUB_WINE_ARGS")"
  fi
  out="$(SDL_VULKAN_LIBRARY=/mine/libvulkan.dylib DYLD_FALLBACK_LIBRARY_PATH=/usr/lib wine_run --bottle "$BOTTLE" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(wine_args_line SDL_VULKAN_LIBRARY)" == /mine/libvulkan.dylib ]]; then
    ok "gaming run.sh keeps a caller's SDL_VULKAN_LIBRARY"
  else
    bad "gaming run.sh keeps a caller's SDL_VULKAN_LIBRARY (rc=$rc)" "$out
$(cat "$STUB_WINE_ARGS")"
  fi
  # System Integrity Protection strips DYLD_* from the stand-in scripts, so the fallback path is
  # checked in the printed environment.
  out="$(wine_run --dry-run --bottle "$BOTTLE" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"DYLD_FALLBACK_LIBRARY_PATH=$FP/apps/gaming/lib:/usr/local/lib:/usr/lib "* ]]; then
    ok "gaming run.sh puts the loader directory in DYLD_FALLBACK_LIBRARY_PATH"
  else
    bad "gaming run.sh puts the loader directory in DYLD_FALLBACK_LIBRARY_PATH (rc=$rc)" "$out"
  fi
  # A native executable sees the actual launcher environment even under SIP.
  if command -v cc >/dev/null 2>&1; then
    cc -x c -o "$FX/print-fallback" - <<'EOF'
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    const char *path = getenv("DYLD_FALLBACK_LIBRARY_PATH");
    if (!path) return 1;
    puts(path);
    return 0;
}
EOF
    out="$(MACNV_WINE_BIN="$FX/print-fallback" "$FP/apps/gaming/bin/macnv-wine" game.exe 2>&1)"; rc=$?
    if [[ $rc -eq 0 && "$out" == "$FP/apps/gaming/lib:/usr/local/lib:/usr/lib" ]]; then
      ok "macnv-wine preserves dyld fallback directories"
    else
      bad "macnv-wine preserves dyld fallback directories (rc=$rc)" "$out"
    fi
  fi

  # --dry-run prints the command and runs nothing.
  rm -f "$STUB_WINE_ARGS"
  out="$(wine_run --dry-run --dxvk-hud --bottle "$BOTTLE" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && ! -e "$STUB_WINE_ARGS" && "$out" == *"WINEPREFIX="* && "$out" == *"MACNV_WINE_BIN=$FX/wine"* && "$out" == *"DXVK_HUD=fps"* &&
        "$out" == *"WINEDLLOVERRIDES="* && "$out" == *"SDL_VULKAN_LIBRARY=$FLIB"* && "$out" == *"DYLD_FALLBACK_LIBRARY_PATH=$FP/apps/gaming/lib"* &&
        "$out" == *"$FP/bin/macnv exec vulkan -- $FP/apps/gaming/bin/macnv-wine game.exe"* ]]; then
    ok "gaming run.sh --dry-run prints the macnv exec vulkan command and its environment without running it"
  else
    bad "gaming run.sh --dry-run prints the macnv exec vulkan command and its environment without running it (rc=$rc)" "$out"
  fi
  expect_exit "gaming run.sh without arguments exits with 2" 2 "$GAMING_RUN" --prefix "$FP"
  expect_exit "gaming run.sh rejects the serve mode with exit 2" 2 "$GAMING_RUN" --prefix "$FP" serve
  # bench mode hands everything to bench.py (a stub beside a copy of run.sh), never to Wine.
  BENCH_DIR="$FX/benchrecipe"; mkdir -p "$BENCH_DIR"
  cp "$GAMING_RUN" "$BENCH_DIR/run.sh"
  printf 'import sys\nprint("\\n".join(sys.argv[1:]))\n' > "$BENCH_DIR/bench.py"
  rm -f "$STUB_WINE_ARGS"
  out="$(/bin/bash "$BENCH_DIR/run.sh" --prefix "$FP" --dry-run bench --help -x -- bench 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == "--prefix
$FP
--dry-run
--help
-x
--
bench" && ! -e "$STUB_WINE_ARGS" ]]; then ok "gaming run.sh bench forwards prefix, dry-run and the remaining arguments to bench.py"; else bad "gaming run.sh bench forwards prefix, dry-run and the remaining arguments to bench.py (rc=$rc)" "$out"; fi
  out="$(/bin/bash "$BENCH_DIR/run.sh" --prefix "$FP" bench 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == "--prefix
$FP" ]]; then ok "gaming run.sh bench without arguments runs bench.py"; else bad "gaming run.sh bench without arguments runs bench.py (rc=$rc)" "$out"; fi
  rm -f "$STUB_WINE_ARGS"
  out="$(/bin/bash "$BENCH_DIR/run.sh" --prefix "$FP" --wine "$FX/wine" run bench -x 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(head -n 1 "$STUB_WINE_ARGS")" == bench ]]; then ok "gaming run.sh run bench launches an executable named bench"; else bad "gaming run.sh run bench launches an executable named bench (rc=$rc)" "$out"; fi
  rm -f "$STUB_WINE_ARGS"
  out="$(/bin/bash "$BENCH_DIR/run.sh" --prefix "$FP" --wine "$FX/wine" -- bench 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(head -n 1 "$STUB_WINE_ARGS")" == bench ]]; then ok "gaming run.sh -- bench launches an executable named bench"; else bad "gaming run.sh -- bench launches an executable named bench (rc=$rc)" "$out"; fi
  expect_exit "gaming run.sh rejects --crossover before bench with exit 2" 2 /bin/bash "$BENCH_DIR/run.sh" --prefix "$FP" --crossover bench
  expect_exit "gaming run.sh rejects --bottle before bench with exit 2" 2 /bin/bash "$BENCH_DIR/run.sh" --prefix "$FP" --bottle x bench
  expect_exit "gaming run.sh rejects --bottle before 'bottle' with exit 2" 2 "$GAMING_RUN" --prefix "$FP" --bottle x bottle list
  out="$("$GAMING_RUN" --prefix "$TMP/no-sdk" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 1 && "$out" == *"macnv CLI not found"* ]]; then ok "gaming run.sh fails cleanly without an installed SDK"; else bad "gaming run.sh fails cleanly without an installed SDK (rc=$rc)" "$out"; fi
  mkdir -p "$TMP/no-app/bin"; cp "$FP/bin/macnv" "$TMP/no-app/bin/macnv"
  out="$("$GAMING_RUN" --prefix "$TMP/no-app" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 1 && "$out" == *"app install gaming"* ]]; then ok "gaming run.sh points at 'macnv app install gaming' when the recipe is missing"; else bad "gaming run.sh points at 'macnv app install gaming' when the recipe is missing (rc=$rc)" "$out"; fi

  # Installed at <prefix>/libexec/macnv/recipes/gaming, run.sh finds its own prefix.
  mkdir -p "$FP/libexec/macnv/recipes"
  cp -R "$GAMING" "$FP/libexec/macnv/recipes/gaming"
  out="$("$FP/libexec/macnv/recipes/gaming/run.sh" --dry-run game.exe 2>&1)"
  if [[ "$out" == *"$FP/bin/macnv exec vulkan"* ]]; then ok "installed gaming run.sh resolves its prefix from its own location"; else bad "installed gaming run.sh resolves its prefix from its own location" "$out"; fi
  out="$(MACNV_HOME="$TMP/no-app" "$FP/libexec/macnv/recipes/gaming/run.sh" --dry-run game.exe 2>&1)"
  if [[ "$out" == *"$TMP/no-app/bin/macnv exec vulkan"* ]]; then ok "MACNV_HOME takes precedence over the installed location"; else bad "MACNV_HOME takes precedence over the installed location" "$out"; fi
  out="$("$GAMING_RUN" --prefix "$FP" bottle list 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *NVIDIA* ]]; then ok "gaming run.sh bottle hands over to bottle.sh"; else bad "gaming run.sh bottle hands over to bottle.sh (rc=$rc)" "$out"; fi

  # --- CrossOver. Its `wine` ignores WINEPREFIX and discards WINEDLLOVERRIDES, takes the bottle
  # from --bottle (else $CX_BOTTLE), the overrides from --dll and the environment from --env;
  # only the `cxbottle` beside it creates bottles. The stand-ins log every call with each
  # argument in brackets.
  CXB="$FX/CrossOver/bin"
  mkdir -p "$CXB"
  cat > "$CXB/wine" <<'EOF'
#!/usr/bin/env bash
{ printf 'wine'; printf ' [%s]' "$@"; printf '\n'; } >> "${STUB_CX_LOG:?}"
EOF
  cat > "$CXB/cxbottle" <<'EOF'
#!/usr/bin/env bash
{ printf 'cxbottle'; printf ' [%s]' "$@"; printf '\n'; } >> "${STUB_CX_LOG:?}"
bottle=""
while (( $# )); do
  [[ "$1" != --bottle ]] || { bottle="$2"; shift; }
  shift
done
[[ ! -d "$bottle" ]] || { echo "the '$bottle' bottle already exists" >&2; exit 1; }
mkdir -p "$bottle/drive_c/windows/system32" "$bottle/drive_c/windows/syswow64"
: > "$bottle/system.reg"
EOF
  chmod +x "$CXB/wine" "$CXB/cxbottle"
  export STUB_CX_LOG="$FX/crossover.log"
  CX_LIB_FAKE="$FX/fake-libvulkan.1.dylib"; : > "$CX_LIB_FAKE"
  ICD="$FP/share/vulkan/icd.d/macnv_nouveau_icd.json"
  cx_call() { printf '%s' "$1"; shift; printf ' [%s]' "$@"; printf '\n'; }
  cx_run() { CX_LIBVULKAN="$CX_LIB_FAKE" MACNV_CROSSOVER_WINE="$CXB/wine" /bin/bash "$GAMING_RUN" --prefix "$FP" --crossover "$@"; }
  CX_BASE_ENV="'CX_GRAPHICS_BACKEND=wined3d' 'CX_LIBVULKAN=$CX_LIB_FAKE' 'SDL_VULKAN_LIBRARY=$FLIB' 'VK_DRIVER_FILES=$ICD' 'VK_ICD_FILENAMES=$ICD'"

  CX_NEW="$TMP/Games/cx new bottle"
  : > "$STUB_CX_LOG"
  out="$(cx_run --bottle "$CX_NEW" game.exe -windowed 2>&1)"; rc=$?
  expected="$(cx_call cxbottle --bottle "$CX_NEW" --create --template win10_64; cx_call wine --bottle "$CX_NEW" --dll "$OVERRIDES" --env "$CX_BASE_ENV" -- game.exe -windowed)"
  if [[ $rc -eq 0 && "$(cat "$STUB_CX_LOG")" == "$expected" ]]; then
    ok "gaming run.sh --crossover creates a new bottle path with cxbottle and passes --bottle, --dll and --env to CrossOver"
  else
    bad "gaming run.sh --crossover creates a new bottle path with cxbottle and passes --bottle, --dll and --env to CrossOver (rc=$rc)" "$out
$(cat "$STUB_CX_LOG")"
  fi
  if [[ "$(cat "$CX_NEW/drive_c/windows/system32/d3d11.dll" "$CX_NEW/drive_c/windows/syswow64/d3d12core.dll" 2>/dev/null)" == "dxvk-x64-d3d11
vkd3d-x86-d3d12core" ]]; then ok "macnv-wine stages the DLLs into a new CrossOver bottle"; else bad "macnv-wine stages the DLLs into a new CrossOver bottle"; fi

  CXBOTTLES="$TMP/cx-bottles"
  mkdir -p "$CXBOTTLES/Steam/drive_c/windows/system32" "$CXBOTTLES/Steam/drive_c/windows/syswow64"
  : > "$CXBOTTLES/Steam/system.reg"
  : > "$STUB_CX_LOG"
  out="$(CX_BOTTLE_PATH="$CXBOTTLES" cx_run --bottle Steam --dxvk-hud game.exe 2>&1)"; rc=$?
  expected="$(cx_call wine --bottle Steam --dll "$OVERRIDES" --env "$CX_BASE_ENV 'DXVK_HUD=fps'" -- game.exe)"
  if [[ $rc -eq 0 && "$(cat "$STUB_CX_LOG")" == "$expected" && -f "$CXBOTTLES/Steam/drive_c/windows/system32/d3d11.dll" ]]; then
    ok "gaming run.sh --crossover --bottle <name> selects the CrossOver bottle by name and forwards DXVK_HUD through --env"
  else
    bad "gaming run.sh --crossover --bottle <name> selects the CrossOver bottle by name and forwards DXVK_HUD through --env (rc=$rc)" "$out
$(cat "$STUB_CX_LOG")"
  fi
  : > "$STUB_CX_LOG"
  out="$(CX_ENV="'MY_VAR=1'" CX_BOTTLE_PATH="$CXBOTTLES" cx_run --bottle Steam game.exe 2>&1)"; rc=$?
  expected="$(cx_call wine --bottle Steam --dll "$OVERRIDES" --env "$CX_BASE_ENV 'MY_VAR=1'" -- game.exe)"
  if [[ $rc -eq 0 && "$(cat "$STUB_CX_LOG")" == "$expected" ]]; then ok "gaming run.sh --crossover keeps a caller's CX_ENV"; else bad "gaming run.sh --crossover keeps a caller's CX_ENV (rc=$rc)" "$out
$(cat "$STUB_CX_LOG")"; fi
  out="$(MACNV_CROSSOVER_WINE="$FX/no-crossover" "$GAMING_RUN" --prefix "$FP" --crossover game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 1 && "$out" == *"CrossOver's wine not found"* ]]; then ok "gaming run.sh --crossover fails cleanly without CrossOver"; else bad "gaming run.sh --crossover fails cleanly without CrossOver (rc=$rc)" "$out"; fi
  out="$(cx_run --dry-run --bottle Steam game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"CX_BOTTLE=Steam"* && "$out" == *"MACNV_WINE_BIN=$CXB/wine"* && "$out" == *"SDL_VULKAN_LIBRARY=$FLIB"* ]]; then ok "gaming run.sh --crossover --dry-run shows CX_BOTTLE and the CrossOver wine"; else bad "gaming run.sh --crossover --dry-run shows CX_BOTTLE and the CrossOver wine (rc=$rc)" "$out"; fi

  # CrossOver selected only through --wine (no --crossover) still gets the full --env payload,
  # with the caller's CX_ENV last so its same-key settings override ours.
  : > "$STUB_CX_LOG"
  out="$(CX_LIBVULKAN="$CX_LIB_FAKE" MACNV_SOCKET=/tmp/parity.sock DXVK_HUD=fps CX_ENV="'CX_GRAPHICS_BACKEND=dxvk' 'MY_VAR=1'" CX_BOTTLE=Steam CX_BOTTLE_PATH="$CXBOTTLES" /bin/bash "$GAMING_RUN" --prefix "$FP" --wine "$CXB/wine" game.exe 2>&1)"; rc=$?
  expected="$(cx_call wine --bottle Steam --dll "$OVERRIDES" --env "$CX_BASE_ENV 'MACNV_SOCKET=/tmp/parity.sock' 'DXVK_HUD=fps' 'CX_GRAPHICS_BACKEND=dxvk' 'MY_VAR=1'" -- game.exe)"
  if [[ $rc -eq 0 && "$(cat "$STUB_CX_LOG")" == "$expected" ]]; then ok "gaming run.sh --wine <CrossOver> gets the full --env payload with the caller's CX_ENV last"; else bad "gaming run.sh --wine <CrossOver> gets the full --env payload with the caller's CX_ENV last (rc=$rc)" "$out
$(cat "$STUB_CX_LOG")"; fi
  # run.sh handles a leading --dry-run itself and passes it through to Wine after --.
  rm -f "$STUB_WINE_ARGS"
  out="$(wine_run run --dry-run game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && ! -e "$STUB_WINE_ARGS" && "$out" == *"macnv-wine game.exe"* ]]; then ok "gaming run.sh run --dry-run prints the command"; else bad "gaming run.sh run --dry-run prints the command (rc=$rc)" "$out"; fi
  out="$(wine_run run -- --dry-run game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$(head -n 2 "$STUB_WINE_ARGS")" == "--dry-run
game.exe" ]]; then ok "gaming run.sh passes arguments after -- to Wine unchanged"; else bad "gaming run.sh passes arguments after -- to Wine unchanged (rc=$rc)" "$out"; fi

  # Homebrew persistent var/macnv/apps: gaming install creates the symlink target if absent,
  # survives a keg upgrade (0.2.0 -> 0.3.0 with 0.2.0 removed), and macnv-wine finds the ICD
  # through both the opt/ symlink and the physical var/macnv/apps path.
  HB="$TMP/hb-gaming"
  hb_keg1="$HB/Cellar/macnv/0.2.0"
  hb_opt="$HB/opt/macnv/libexec"
  mkdir -p "$HB/opt"
  new_sdk "$hb_keg1/libexec"
  ln -s "../Cellar/macnv/0.2.0" "$HB/opt/macnv"
  ln -s "../../../../var/macnv/apps" "$hb_keg1/libexec/apps"
  out="$(gaming_install "$hb_keg1/libexec" --no-vulkan-loader 2>&1)"; rc=$?
  if [[ $rc -eq 0 && -L "$hb_keg1/libexec/apps" && -x "$HB/var/macnv/apps/gaming/bin/macnv-wine" ]]; then
    ok "gaming install.sh installs into Homebrew var/macnv/apps through a dangling libexec/apps symlink"
  else
    bad "gaming install.sh installs into Homebrew var/macnv/apps through a dangling libexec/apps symlink (rc=$rc)" "$out"
  fi
  hb_keg2="$HB/Cellar/macnv/0.3.0"
  new_sdk "$hb_keg2/libexec"
  ln -s "../../../../var/macnv/apps" "$hb_keg2/libexec/apps"
  ln -sfn "../Cellar/macnv/0.3.0" "$HB/opt/macnv"
  rm -rf "$hb_keg1"
  : > "$STUB_CX_LOG"
  out="$(MACNV_VULKAN_ICD='' VK_DRIVER_FILES='' CX_LIBVULKAN="$CX_LIB_FAKE" CX_BOTTLE=Steam CX_BOTTLE_PATH="$CXBOTTLES" MACNV_WINE_BIN="$CXB/wine" "$hb_opt/apps/gaming/bin/macnv-wine" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 ]] && grep -Fq "VK_DRIVER_FILES=$hb_opt/share/vulkan/icd.d/macnv_nouveau_icd.json" "$STUB_CX_LOG"; then
    ok "gaming macnv-wine resolves stable Homebrew ICD across a keg upgrade"
  else
    bad "gaming macnv-wine resolves stable Homebrew ICD across a keg upgrade (rc=$rc)" "$out
$(cat "$STUB_CX_LOG")"
  fi
  : > "$STUB_CX_LOG"
  out="$(MACNV_HOME='' MACNV_VULKAN_ICD='' VK_DRIVER_FILES='' CX_LIBVULKAN="$CX_LIB_FAKE" CX_BOTTLE=Steam CX_BOTTLE_PATH="$CXBOTTLES" MACNV_WINE_BIN="$CXB/wine" "$HB/var/macnv/apps/gaming/bin/macnv-wine" game.exe 2>&1)"; rc=$?
  if [[ $rc -eq 0 ]] && grep -Fq "VK_DRIVER_FILES=$hb_opt/share/vulkan/icd.d/macnv_nouveau_icd.json" "$STUB_CX_LOG"; then
    ok "gaming macnv-wine resolves Homebrew ICD when launched via physical var/macnv/apps path"
  else
    bad "gaming macnv-wine resolves Homebrew ICD when launched via physical var/macnv/apps path (rc=$rc)" "$out
$(cat "$STUB_CX_LOG")"
  fi
else
  skip "gaming installer, launcher and run.sh fixtures (zstd, shasum or curl missing)"
fi

# --- 6c2. Homebrew persistent apps rpath for llama and sd -----------------------------------
HB_CUDA="$TMP/hb-cuda"
hb_ckeg="$HB_CUDA/Cellar/macnv/0.2.0"
hb_copt="$HB_CUDA/opt/macnv/libexec"
mkdir -p "$HB_CUDA/opt" "$hb_ckeg/libexec/bin" "$hb_ckeg/libexec/lib" "$hb_ckeg/libexec/share/macnv/cuda-sysroot/include"
cp "$MOCK/bin/macnv-nvcc" "$hb_ckeg/libexec/bin/macnv-nvcc"
chmod +x "$hb_ckeg/libexec/bin/macnv-nvcc"
for lib in libcuda.dylib libcudart.dylib libcublas.dylib; do : > "$hb_ckeg/libexec/lib/$lib"; done
ln -s "../Cellar/macnv/0.2.0" "$HB_CUDA/opt/macnv"
ln -s "../../../../var/macnv/apps" "$hb_ckeg/libexec/apps"
for state in dangling existing; do
  [[ "$state" == existing ]] && mkdir -p "$HB_CUDA/var/macnv/apps"
  for app in llama sd; do
    out="$("$ROOT/recipes/$app/install.sh" --prefix "$hb_ckeg/libexec" --dry-run 2>&1)"; rc=$?
    if [[ $rc -eq 0 && "$out" == *"prefix:          $hb_copt"* && "$out" == *"rpath @executable_path/../../../../../opt/macnv/libexec/lib"* ]]; then
      ok "$app/install.sh --dry-run computes upgrade-safe Homebrew rpath ($state var/macnv/apps)"
    else
      bad "$app/install.sh --dry-run computes upgrade-safe Homebrew rpath ($state var/macnv/apps, rc=$rc)" "$out"
    fi
  done
done
for app in llama sd; do
  out="$("$ROOT/recipes/$app/install.sh" --prefix "$hb_ckeg/libexec/../libexec///" --dry-run 2>&1)"; rc=$?
  if [[ $rc -eq 0 && "$out" == *"prefix:          $hb_copt"* && "$out" == *"rpath @executable_path/../../../../../opt/macnv/libexec/lib"* ]]; then
    ok "$app/install.sh --dry-run normalizes .. and trailing slashes in Homebrew --prefix"
  else
    bad "$app/install.sh --dry-run normalizes .. and trailing slashes in Homebrew --prefix (rc=$rc)" "$out"
  fi
done
mkdir -p "$hb_ckeg/libexec/share/vulkan/icd.d"
: > "$hb_ckeg/libexec/lib/libvulkan_nouveau.dylib"
: > "$hb_ckeg/libexec/share/vulkan/icd.d/macnv_nouveau_icd.json"
out="$("$ROOT/recipes/gaming/install.sh" --prefix "$hb_ckeg/libexec/../libexec///" --no-vulkan-loader --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"prefix:       $hb_copt"* ]]; then
  ok "gaming/install.sh --dry-run normalizes .. and trailing slashes in Homebrew --prefix"
else
  bad "gaming/install.sh --dry-run normalizes .. and trailing slashes in Homebrew --prefix (rc=$rc)" "$out"
fi

# --- 6d. gaming bottle.sh: CrossOver bottle enable/disable/status --------------------------
# Throwaway CrossOver-style bottles and a throwaway SDK prefix; no CrossOver and no Wine.
BS="$GAMING/bottle.sh"
BT="$TMP/bottle-test"
BP="$BT/prefix"
mkdir -p "$BP/share/vulkan/icd.d" "$BP/apps/gaming/lib" "$BT/stubbin"
for dll_dir in dxvk/x64 dxvk/x32 vkd3d-proton/x64 vkd3d-proton/x86; do mkdir -p "$BP/apps/gaming/$dll_dir"; done
: > "$BP/share/vulkan/icd.d/macnv_nouveau_icd.json"
for dll in d3d8 d3d9 d3d10core d3d11 dxgi; do
  echo "dxvk-x64-$dll" > "$BP/apps/gaming/dxvk/x64/$dll.dll"
  echo "dxvk-x32-$dll" > "$BP/apps/gaming/dxvk/x32/$dll.dll"
done
for dll in d3d12 d3d12core; do
  echo "vkd3d-x64-$dll" > "$BP/apps/gaming/vkd3d-proton/x64/$dll.dll"
  echo "vkd3d-x86-$dll" > "$BP/apps/gaming/vkd3d-proton/x86/$dll.dll"
done
# Only a query for the bottle directory can see this open file descriptor;
# match macOS lsof, which aborts with no output if any named path after -- is missing.
cat > "$BT/stubbin/lsof" <<'EOF'
#!/usr/bin/env bash
after_dd=0
paths=()
for arg in "$@"; do
  if (( after_dd )); then
    [[ -e "$arg" ]] || exit 1
    paths+=("$arg")
  elif [[ "$arg" == "--" ]]; then
    after_dd=1
  fi
done
for path in "${paths[@]}"; do
  if [[ -n "${LSOF_DIR_FD:-}" && "$path" == "$LSOF_DIR_FD" ]]; then
    printf 'p4242\ncwineserver\nf7\nn%s\n' "$path"
  fi
done
exit 1
EOF
chmod +x "$BT/stubbin/lsof"
# The loader: a real x86_64 dylib when the toolchain can build one, else a path in CX_LIBVULKAN.
if command -v cc >/dev/null 2>&1 && command -v lipo >/dev/null 2>&1 &&
   echo 'int nvk_stub(void){return 0;}' | cc -arch arm64 -arch x86_64 -dynamiclib -x c - -o "$BP/apps/gaming/lib/libvulkan.1.dylib" 2>/dev/null; then
  LOADER_WANT="$BP/apps/gaming/lib/libvulkan.1.dylib"
else
  : > "$BT/libvulkan.1.dylib"
  export CX_LIBVULKAN="$BT/libvulkan.1.dylib"
  LOADER_WANT="$CX_LIBVULKAN"
fi

# mk_bottle <dir> [full|bare]: a minimal CrossOver bottle. `full` carries the sections and
# values enable has to replace in place; `bare` carries neither managed section.
mk_bottle() {
  local b="$1" kind="${2:-full}"
  mkdir -p "$b/drive_c/windows/system32" "$b/drive_c/windows/syswow64"
  : > "$b/system.reg"
  echo "original-d3d11" > "$b/drive_c/windows/system32/d3d11.dll"
  if [[ "$kind" == full ]]; then
    echo "original-dxgi-wow" > "$b/drive_c/windows/syswow64/dxgi.dll"
    printf '%s\n' '[General]' '; keep this comment' '"Template" = "win10_64"' '' \
      '[EnvironmentVariables]' '"CX_GRAPHICS_BACKEND" = "d3dmetal"' '"DXVK_HUD" = "memory"' '"USER_KEY" = "keep me"' '' \
      '[Tail]' 'z=1' > "$b/cxbottle.conf"
    printf '%s\n' 'WINE REGISTRY Version 2' ';; All keys relative to \\User\\S-1-5-21' '' '#arch=win64' '' \
      '[Software\\Wine\\DllOverrides] 1700000000' '#time=1d9a3c0e1f2b3c4' '"d3d11"="builtin"' '"winemenubuilder.exe"=""' '' \
      '[Software\\Wine\\X11 Driver] 1700000001' '"Decorated"="Y"' '' > "$b/user.reg"
  else
    printf '%s\n' '[General]' '"Template" = "win10_64"' > "$b/cxbottle.conf"
    printf '%s\n' 'WINE REGISTRY Version 2' '' '[Software\\Wine\\X11 Driver] 1700000001' '"Decorated"="Y"' '' > "$b/user.reg"
  fi
}
same_tree() { diff -r "$1" "$2" >/dev/null 2>&1; }

BOTTLES="$BT/Crossover Bottles"
EXTRA="$BT/Extra Bottles"
STEAM="$BOTTLES/Steam Test"
mkdir -p "$BOTTLES" "$EXTRA" "$BOTTLES/NotABottle"
mk_bottle "$STEAM" full
mk_bottle "$EXTRA/Plain" bare
cp -Rp "$STEAM" "$BT/steam.orig"
cp -Rp "$EXTRA/Plain" "$BT/plain.orig"
export CX_BOTTLE_PATH=":$BOTTLES::$EXTRA:"
bottle() { "$BS" --prefix "$BP" "$@"; }

out="$(bottle list 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"Steam Test"*disabled*"$STEAM"* && "$out" == *"Plain"*disabled* && "$out" != *NotABottle* ]]; then
  ok "bottle list finds the bottles across CX_BOTTLE_PATH, skipping empty segments and non-bottles"
else
  bad "bottle list finds the bottles across CX_BOTTLE_PATH, skipping empty segments and non-bottles (rc=$rc)" "$out"
fi
out="$(bottle status "Steam Test" 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"NVIDIA:  disabled"* && "$out" == *"CX_GRAPHICS_BACKEND  d3dmetal"* && "$out" == *"CX_LIBVULKAN         <unset>"* &&
      "$out" == *"0/7"* && "$out" == *"system32 0/5"* ]]; then
  ok "bottle status shows a disabled bottle's own settings"
else
  bad "bottle status shows a disabled bottle's own settings (rc=$rc)" "$out"
fi
out="$(bottle status 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"Bottle:  Steam Test"* && "$out" == *"Bottle:  Plain"* ]]; then ok "bottle status without a bottle covers every bottle"; else bad "bottle status without a bottle covers every bottle (rc=$rc)" "$out"; fi

out="$(bottle enable Missing 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"no CrossOver bottle named 'Missing'"* && "$out" == *"$BOTTLES"* ]]; then ok "bottle enable names the searched directories for an unknown bottle"; else bad "bottle enable names the searched directories for an unknown bottle (rc=$rc)" "$out"; fi
out="$(bottle enable "$BOTTLES/NotABottle" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"cxbottle.conf or system.reg is missing"* ]]; then ok "bottle enable rejects a directory without cxbottle.conf and system.reg"; else bad "bottle enable rejects a directory without cxbottle.conf and system.reg (rc=$rc)" "$out"; fi
mkdir -p "$BT/empty-sdk"
out="$("$BS" --prefix "$BT/empty-sdk" enable "Steam Test" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *macnv_nouveau_icd.json* ]]; then ok "bottle enable needs the NVK ICD in the prefix"; else bad "bottle enable needs the NVK ICD in the prefix (rc=$rc)" "$out"; fi
mkdir -p "$BT/icd-only/share/vulkan/icd.d"; : > "$BT/icd-only/share/vulkan/icd.d/nouveau_icd.json"
out="$("$BS" --prefix "$BT/icd-only" enable "Steam Test" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"app install gaming"* ]]; then ok "bottle enable points at 'macnv app install gaming' when the DLLs are missing"; else bad "bottle enable points at 'macnv app install gaming' when the DLLs are missing (rc=$rc)" "$out"; fi
if same_tree "$STEAM" "$BT/steam.orig"; then ok "failed bottle enable changes nothing"; else bad "failed bottle enable changes nothing"; fi
expect_exit "bottle.sh rejects an unknown command with exit 2" 2 "$BS" frobnicate
expect_exit "bottle.sh without a command exits with 2" 2 "$BS"
expect_exit "bottle enable without a bottle exits with 2" 2 "$BS" --prefix "$BP" enable
expect_exit "bottle enable rejects --output (no direct scanout) with exit 2" 2 "$BS" --prefix "$BP" enable "Steam Test" --output auto
expect_exit "bottle list rejects --hud with exit 2" 2 "$BS" --prefix "$BP" list --hud fps
expect_exit "bottle status rejects an extra argument with exit 2" 2 "$BS" --prefix "$BP" status a b

out="$(bottle enable "Steam Test" --hud fps --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"Would enable"* && "$out" == *'"CX_GRAPHICS_BACKEND" = "wined3d"'* && "$out" == *"\"CX_LIBVULKAN\" = \"$LOADER_WANT\""* &&
      "$out" == *"\"VK_ICD_FILENAMES\" = \"$BP/share/vulkan/icd.d/macnv_nouveau_icd.json\""* && "$out" == *'"DXVK_HUD" = "fps"'* &&
      "$out" == *'"d3d12core" = "native,builtin"'* && "$out" == *"replace d3d11.dll in system32"* && "$out" == *"add d3d12.dll to system32"* ]]; then
  ok "bottle enable --dry-run prints the planned changes"
else
  bad "bottle enable --dry-run prints the planned changes (rc=$rc)" "$out"
fi
if same_tree "$STEAM" "$BT/steam.orig"; then ok "bottle enable --dry-run modifies nothing"; else bad "bottle enable --dry-run modifies nothing"; fi

# enable
out="$(bottle enable "Steam Test" --hud fps 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"Enabled the NVIDIA GPU"* ]]; then ok "bottle enable succeeds"; else bad "bottle enable succeeds (rc=$rc)" "$out"; fi
conf="$STEAM/cxbottle.conf"
if grep -qF '"CX_GRAPHICS_BACKEND" = "wined3d"' "$conf" && grep -qF "\"CX_LIBVULKAN\" = \"$LOADER_WANT\"" "$conf" &&
   grep -qF "\"VK_ICD_FILENAMES\" = \"$BP/share/vulkan/icd.d/macnv_nouveau_icd.json\"" "$conf" &&
   grep -qF "\"VK_DRIVER_FILES\" = \"$BP/share/vulkan/icd.d/macnv_nouveau_icd.json\"" "$conf" &&
   grep -qF '"MACNV_SOCKET" = "/tmp/macnvd.sock"' "$conf" && grep -qF '"DXVK_HUD" = "fps"' "$conf" &&
   grep -qF '"USER_KEY" = "keep me"' "$conf" && grep -qF '; keep this comment' "$conf" && ! grep -q 'd3dmetal\|memory' "$conf"; then
  ok "bottle enable writes the NVK settings into cxbottle.conf and keeps everything else"
else
  bad "bottle enable writes the NVK settings into cxbottle.conf and keeps everything else" "$(cat "$conf")"
fi
if [[ "$(grep -c 'native,builtin' "$STEAM/user.reg")" -eq 7 ]] && grep -qF '"Decorated"="Y"' "$STEAM/user.reg" && grep -qF '"winemenubuilder.exe"=""' "$STEAM/user.reg"; then
  ok "bottle enable sets the seven DLL overrides in user.reg and keeps its other values"
else
  bad "bottle enable sets the seven DLL overrides in user.reg and keeps its other values" "$(cat "$STEAM/user.reg")"
fi
if [[ "$(cat "$STEAM/drive_c/windows/system32/d3d11.dll")" == dxvk-x64-d3d11 && "$(cat "$STEAM/drive_c/windows/syswow64/dxgi.dll")" == dxvk-x32-dxgi &&
      "$(cat "$STEAM/drive_c/windows/system32/d3d12.dll")" == vkd3d-x64-d3d12 && "$(cat "$STEAM/drive_c/windows/syswow64/d3d12core.dll")" == vkd3d-x86-d3d12core ]]; then
  ok "bottle enable stages the DXVK and vkd3d-proton DLLs into system32 and syswow64"
else
  bad "bottle enable stages the DXVK and vkd3d-proton DLLs into system32 and syswow64"
fi
if [[ -f "$STEAM/.macnv-gaming.state" && "$(cat "$STEAM/.macnv-gaming.backup/system32/d3d11.dll")" == original-d3d11 ]]; then ok "bottle enable records a state file and backs up the DLLs it replaces"; else bad "bottle enable records a state file and backs up the DLLs it replaces"; fi
out="$(bottle status "Steam Test" 2>&1)"
if [[ "$out" == *"NVIDIA:  enabled"* && "$out" == *"DllOverrides"*"7/7 native,builtin"* && "$out" == *"system32 5/5"* ]] && ! grep -rq 'macrdna\|radeon\|MLG_' "$STEAM/cxbottle.conf"; then ok "bottle status shows an enabled bottle"; else bad "bottle status shows an enabled bottle" "$out"; fi
out="$(bottle list 2>&1)"
if [[ "$out" == *"Steam Test"*enabled* ]]; then ok "bottle list marks the bottle enabled"; else bad "bottle list marks the bottle enabled" "$out"; fi

# enable is idempotent: settings follow the flags, the original backups survive
cp -Rp "$STEAM" "$BT/steam.enabled"
out="$(bottle enable "Steam Test" --hud fps 2>&1)"; rc=$?
if [[ $rc -eq 0 ]] && same_tree "$STEAM" "$BT/steam.enabled"; then ok "bottle enable twice with the same flags changes nothing"; else bad "bottle enable twice with the same flags changes nothing (rc=$rc)" "$out"; fi
out="$(bottle enable "Steam Test" --socket /tmp/other.sock 2>&1)"; rc=$?
if [[ $rc -eq 0 ]] && grep -qF '"MACNV_SOCKET" = "/tmp/other.sock"' "$STEAM/cxbottle.conf" && ! grep -q DXVK_HUD "$STEAM/cxbottle.conf" &&
   [[ "$(cat "$STEAM/.macnv-gaming.backup/system32/d3d11.dll")" == original-d3d11 ]]; then
  ok "bottle enable again follows the new flags (dropping --hud) and keeps the original backups"
else
  bad "bottle enable again follows the new flags (dropping --hud) and keeps the original backups (rc=$rc)" "$out"
fi

# disable restores every byte
out="$(bottle disable "Steam Test" --dry-run 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"Would disable"* && -f "$STEAM/.macnv-gaming.state" ]]; then ok "bottle disable --dry-run modifies nothing"; else bad "bottle disable --dry-run modifies nothing (rc=$rc)" "$out"; fi
out="$(bottle disable "Steam Test" 2>&1)"; rc=$?
if [[ $rc -eq 0 ]] && same_tree "$STEAM" "$BT/steam.orig"; then ok "bottle disable restores cxbottle.conf, user.reg and every DLL byte for byte"; else bad "bottle disable restores cxbottle.conf, user.reg and every DLL byte for byte (rc=$rc)" "$out
$(diff -r "$STEAM" "$BT/steam.orig" 2>&1 | head -20)"; fi
out="$(bottle disable "Steam Test" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"not enabled"* ]]; then ok "bottle disable on a disabled bottle fails cleanly"; else bad "bottle disable on a disabled bottle fails cleanly (rc=$rc)" "$out"; fi

# a bare bottle (no managed sections) round-trips too, by path
out="$(bottle enable "$EXTRA/Plain" 2>&1)"; rc=$?
if [[ $rc -eq 0 ]] && grep -q 'EnvironmentVariables' "$EXTRA/Plain/cxbottle.conf" && grep -q 'DllOverrides' "$EXTRA/Plain/user.reg"; then ok "bottle enable creates the managed sections of a bare bottle"; else bad "bottle enable creates the managed sections of a bare bottle (rc=$rc)" "$out"; fi
out="$(bottle disable "$EXTRA/Plain" 2>&1)"; rc=$?
if [[ $rc -eq 0 ]] && same_tree "$EXTRA/Plain" "$BT/plain.orig"; then ok "bottle disable removes the sections it created"; else bad "bottle disable removes the sections it created (rc=$rc)" "$out
$(diff -r "$EXTRA/Plain" "$BT/plain.orig" 2>&1 | head)"; fi

# Both an explicit opt prefix and a script launched from its keg must survive upgrades.
keg="$BT/Cellar/macnv/0.2.0"
opt="$BT/opt/macnv/libexec"
mkdir -p "$BT/opt" "$keg"
cp -R "$BP" "$keg/libexec"
ln -s "$keg" "$BT/opt/macnv"
installed="$keg/libexec/libexec/macnv/recipes/gaming"
mkdir -p "$installed" "$keg/libexec/bin"
cp "$BS" "$installed/bottle.sh"
touch "$keg/libexec/bin/macnv"; chmod +x "$keg/libexec/bin/macnv"
for mode in explicit installed; do
  mk_bottle "$BT/$mode"
  if [[ "$mode" == explicit ]]; then
    cmd=("$BS" --prefix "$opt/")
  else
    cmd=("$installed/bottle.sh")
  fi
  out="$(MACNV_HOME='' "${cmd[@]}" enable "$BT/$mode" 2>&1)"; rc=$?
  conf="$BT/$mode/cxbottle.conf"
  if [[ $rc -eq 0 ]] && ! grep -Fq '/Cellar/' "$conf" &&
     grep -Fq "\"VK_DRIVER_FILES\" = \"$opt/share/vulkan/icd.d/macnv_nouveau_icd.json\"" "$conf" &&
     grep -Fq "\"VK_ICD_FILENAMES\" = \"$opt/share/vulkan/icd.d/macnv_nouveau_icd.json\"" "$conf" &&
     { [[ -n "${CX_LIBVULKAN:-}" ]] || grep -Fq "\"CX_LIBVULKAN\" = \"$opt/apps/gaming/lib/libvulkan.1.dylib\"" "$conf"; }; then
    ok "bottle enable persists stable Homebrew paths ($mode)"
  else
    bad "bottle enable persists stable Homebrew paths ($mode)" "$out $(cat "$conf")"
  fi
done

# running wineserver: refuse unless --force
STEAM_REAL="$(cd "$STEAM" && pwd -P)"
out="$(PATH="$BT/stubbin:$PATH" LSOF_DIR_FD="$STEAM_REAL" bottle enable "Steam Test" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"running wineserver (pid 4242)"* ]] && same_tree "$STEAM" "$BT/steam.orig"; then ok "bottle enable refuses a bottle held by a running wineserver"; else bad "bottle enable refuses a bottle held by a running wineserver (rc=$rc)" "$out"; fi
out="$(PATH="$BT/stubbin:$PATH" LSOF_DIR_FD="$STEAM_REAL" bottle enable "Steam Test" --force 2>&1)"; rc=$?
if [[ $rc -eq 0 && "$out" == *"continuing because of --force"* ]]; then ok "bottle enable --force proceeds despite a running wineserver"; else bad "bottle enable --force proceeds despite a running wineserver (rc=$rc)" "$out"; fi
bottle disable "Steam Test" >/dev/null 2>&1
mk_bottle "$BT/NoUserReg" bare
rm -f "$BT/NoUserReg/user.reg"
NO_UREG_REAL="$(cd "$BT/NoUserReg" && pwd -P)"
out="$(PATH="$BT/stubbin:$PATH" LSOF_DIR_FD="$NO_UREG_REAL" bottle enable "$BT/NoUserReg" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"running wineserver (pid 4242)"* ]]; then ok "bottle enable detects running wineserver even when user.reg is absent"; else bad "bottle enable detects running wineserver even when user.reg is absent (rc=$rc)" "$out"; fi

# symlink hardening
SC="$BT/symlinks"
mkdir -p "$SC"
echo "outside" > "$SC/outside.conf"
mk_bottle "$SC/LinkConf" full
mv "$SC/LinkConf/cxbottle.conf" "$SC/real.conf"; ln -s ../real.conf "$SC/LinkConf/cxbottle.conf"
cp "$SC/real.conf" "$SC/real.conf.orig"
out="$(bottle enable "$SC/LinkConf" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"cxbottle.conf is a symbolic link"* && -L "$SC/LinkConf/cxbottle.conf" && ! -e "$SC/LinkConf/.macnv-gaming.state" ]] && cmp -s "$SC/real.conf" "$SC/real.conf.orig"; then
  ok "bottle enable refuses a symlinked cxbottle.conf and leaves its target alone"
else
  bad "bottle enable refuses a symlinked cxbottle.conf and leaves its target alone (rc=$rc)" "$out"
fi
mk_bottle "$SC/LinkReg" full
rm "$SC/LinkReg/user.reg"; ln -s "$SC/missing.reg" "$SC/LinkReg/user.reg"
out="$(bottle enable "$SC/LinkReg" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"user.reg is a symbolic link"* && ! -e "$SC/missing.reg" && ! -e "$SC/LinkReg/.macnv-gaming.state" ]]; then ok "bottle enable refuses a dangling user.reg symlink"; else bad "bottle enable refuses a dangling user.reg symlink (rc=$rc)" "$out"; fi
mk_bottle "$SC/LinkDir" full
mkdir -p "$SC/elsewhere"; rm -rf "$SC/LinkDir/drive_c/windows/system32"; ln -s "$SC/elsewhere" "$SC/LinkDir/drive_c/windows/system32"
out="$(bottle enable "$SC/LinkDir" 2>&1)"; rc=$?
if [[ $rc -eq 1 && "$out" == *"outside the bottle"* && -z "$(ls -A "$SC/elsewhere")" ]]; then ok "bottle enable refuses a system32 that resolves outside the bottle"; else bad "bottle enable refuses a system32 that resolves outside the bottle (rc=$rc)" "$out"; fi
# a DLL symlink is replaced by a real file, never written through, and restored as the link
mk_bottle "$SC/LinkDll" full
echo "target-original" > "$SC/dll-target"
rm "$SC/LinkDll/drive_c/windows/system32/d3d11.dll"; ln -s "$SC/dll-target" "$SC/LinkDll/drive_c/windows/system32/d3d11.dll"
cp -Rp "$SC/LinkDll" "$SC/LinkDll.orig"
out="$(bottle enable "$SC/LinkDll" 2>&1)"; rc=$?
if [[ $rc -eq 0 && ! -L "$SC/LinkDll/drive_c/windows/system32/d3d11.dll" && "$(cat "$SC/dll-target")" == target-original &&
      "$(cat "$SC/LinkDll/drive_c/windows/system32/d3d11.dll")" == dxvk-x64-d3d11 ]]; then
  ok "bottle enable replaces a DLL symlink with a real file and never writes through it"
else
  bad "bottle enable replaces a DLL symlink with a real file and never writes through it (rc=$rc)" "$out"
fi
out="$(bottle disable "$SC/LinkDll" 2>&1)"; rc=$?
if [[ $rc -eq 0 && -L "$SC/LinkDll/drive_c/windows/system32/d3d11.dll" && "$(readlink "$SC/LinkDll/drive_c/windows/system32/d3d11.dll")" == "$SC/dll-target" ]] && same_tree "$SC/LinkDll" "$SC/LinkDll.orig"; then
  ok "bottle disable restores a DLL symlink as the link it was"
else
  bad "bottle disable restores a DLL symlink as the link it was (rc=$rc)" "$out"
fi
unset CX_BOTTLE_PATH CX_LIBVULKAN

# --- Summary ----------------------------------------------------------------------
printf '\n%d passed, %d failed\n' "$pass" "$fail"
[[ $fail -eq 0 ]]
