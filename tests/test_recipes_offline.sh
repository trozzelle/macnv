#!/usr/bin/env bash
#
# tests/test_recipes_offline.sh — offline contract tests for the isolated app
# recipes (recipes/{llama,sd}). No network, no GPU, no compilation: the recipes
# run in --dry-run mode against a mock SDK prefix, and run.sh runs against a
# stub `macnv` that records its arguments.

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

foreign_hits="$(grep -rniIE 'macrdna|vulkan|radv' "$RECIPES" || true)"
if [[ -z "$foreign_hits" ]]; then ok "recipes/ never reference another driver stack"; else bad "recipes/ never reference another driver stack" "$foreign_hits"; fi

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

# --- Summary ----------------------------------------------------------------------
printf '\n%d passed, %d failed\n' "$pass" "$fail"
[[ $fail -eq 0 ]]
