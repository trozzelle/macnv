#!/usr/bin/env bash
#
# recipes/llama/install.sh — build the pinned llama.cpp for macnv and install
# its tools into <prefix>/apps/llama/bin/.
#
# The recipe consumes only an installed macnv SDK prefix; it never reads a macnv
# source or build tree. It fetches llama.cpp b11379 and builds the CUDA backend
# (device code compiled by <prefix>/bin/macnv-nvcc, linked against the SDK's
# libcuda, libcudart and libcublas, run on the NVIDIA GPU through macnvd)
# together with the Metal backend (for the single-process Apple Silicon + NVIDIA
# split).

set -euo pipefail
# Homebrew tools are found for non-interactive shells, but append them so a
# user's virtualenv or custom toolchain earlier on PATH still wins.
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

APP="llama"
UPSTREAM_URL="${MACNV_LLAMA_URL:-https://github.com/ggml-org/llama.cpp.git}"
UPSTREAM_TAG="b11379"
UPSTREAM_COMMIT="1537a0a8b2f8711d840878b0a0677ab2213c882c"
BINARIES=(llama-server llama-cli llama-completion llama-bench test-backend-ops)
DEFAULT_ARCH="sm_86"
# Installed binaries live in <prefix>/apps/llama/bin and load the SDK libraries
# from <prefix>/lib via an @executable_path-relative rpath. When <prefix>/apps
# is a symlink (e.g. Homebrew libexec/apps -> var/macnv/apps), dyld resolves
# @executable_path from the binary's canonical path, so compute the relative
# path from the physical destination to the stable <prefix>/lib.
APP_RPATH="@executable_path/../../../lib"

usage() {
  cat <<EOF
Usage: install.sh [--prefix <dir>] [--cuda-only] [--arch <sm_XX>] [--reconfigure] [--dry-run] [-h|--help]

Build llama.cpp $UPSTREAM_TAG ($UPSTREAM_COMMIT) against the macnv CUDA SDK
and install it under <prefix>/apps/$APP/bin/.

Options:
  --prefix <dir>   macnv SDK prefix (default: \$MACNV_HOME or ~/.local/macnv)
  --cuda-only      build without the Metal backend (-DGGML_METAL=OFF)
  --arch <sm_XX>   CUDA architecture (default: auto, which asks
                   <prefix>/bin/macnv-nvcc --print-arch and falls back to $DEFAULT_ARCH)
  --reconfigure    run the CMake configuration again
  --dry-run        validate the SDK prefix and print the plan; change nothing
  -h, --help       show this help

Builds -DGGML_CUDA=ON -DGGML_METAL=ON -DLLAMA_BUILD_SERVER=ON
-DLLAMA_BUILD_TESTS=ON with <prefix>/bin/macnv-nvcc as the CUDA compiler and
the SDK's libcuda, libcudart and libcublas, and installs:
  ${BINARIES[*]}

SDK prerequisites (inside the prefix):
  bin/macnv-nvcc, lib/libcuda.dylib, lib/libcudart.dylib, lib/libcublas.dylib,
  share/macnv/cuda-sysroot/include (macnv runtime install cuda-headers)

Environment:
  MACNV_HOME          default SDK prefix
  MACNV_APP_SRC_DIR   llama.cpp checkout (default: ~/.cache/macnv/src/$APP)
  MACNV_CUDA_ARCH     architecture reported by macnv-nvcc --print-arch

Needs: git, cmake, Xcode command line tools (clang++, install_name_tool,
codesign), and a CUDA device-compile runner for macnv-nvcc (MACNV_NVCC_SSH,
Apple container, or docker).
EOF
}

step() { printf '\n==> %s\n' "$*"; }
note() { printf '    %s\n' "$*"; }
warn() { printf 'install.sh (%s): warning: %s\n' "$APP" "$*" >&2; }
die() { printf '\ninstall.sh (%s): error: %s\n' "$APP" "$*" >&2; exit 1; }
usage_error() { printf 'install.sh (%s): %s (see --help)\n' "$APP" "$*" >&2; exit 2; }

# normalize_arch <sm_86|sm86|86>: print sm_NN, or fail for anything else.
normalize_arch() {
  [[ "$1" =~ ^(sm_?)?([0-9]{2,3}[af]?)$ ]] || return 1
  printf 'sm_%s\n' "${BASH_REMATCH[2]}"
}

PREFIX="${MACNV_HOME:-$HOME/.local/macnv}"
ARCH="auto"
dry_run=0
reconfigure=0
cuda_only=0
while (( $# )); do
  case "$1" in
    --prefix)
      [[ $# -ge 2 && -n "$2" ]] || usage_error "--prefix needs a directory"
      PREFIX="$2"; shift 2 ;;
    --prefix=*) PREFIX="${1#--prefix=}"; [[ -n "$PREFIX" ]] || usage_error "--prefix needs a directory"; shift ;;
    --arch)
      [[ $# -ge 2 && -n "$2" ]] || usage_error "--arch needs an architecture such as sm_86"
      ARCH="$2"; shift 2 ;;
    --arch=*) ARCH="${1#--arch=}"; [[ -n "$ARCH" ]] || usage_error "--arch needs an architecture such as sm_86"; shift ;;
    --cuda-only) cuda_only=1; shift ;;
    --reconfigure) reconfigure=1; shift ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage_error "unknown argument: $1" ;;
  esac
done

if [[ "$ARCH" != auto ]]; then
  ARCH="$(normalize_arch "$ARCH")" || usage_error "--arch must be auto or an SM architecture such as sm_86"
fi

case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
if [[ -d "$PREFIX" ]]; then PREFIX="$(CDPATH='' cd -- "$PREFIX" && pwd -L)"; fi
while [[ "$PREFIX" == */ && "$PREFIX" != "/" ]]; do PREFIX="${PREFIX%/}"; done
if [[ "$PREFIX" == */Cellar/macnv/*/libexec ]]; then
  _stable="${PREFIX%/Cellar/macnv/*/libexec}/opt/macnv/libexec"
  if [[ "$_stable" -ef "$PREFIX" ]]; then PREFIX="$_stable"; fi
fi

ensure_apps_dir() {
  local apps_dir="$1" target parent_real
  if [[ -L "$apps_dir" && ! -d "$apps_dir" ]]; then
    target="$(readlink "$apps_dir")"
    case "$target" in
      /*) ;;
      *)
        parent_real="$(cd "$(dirname "$apps_dir")" && pwd -P)"
        target="$parent_real/$target"
        ;;
    esac
    mkdir -p "$target"
  else
    mkdir -p "$apps_dir"
  fi
}

compute_app_rpath() {
  local apps_dir="$PREFIX/apps" apps_real dest_real target_lib base base_real rest rel target parent_real
  if [[ ! -L "$apps_dir" ]]; then
    printf '%s\n' '@executable_path/../../../lib'
    return 0
  fi
  if [[ -d "$apps_dir" ]]; then
    apps_real="$(cd "$apps_dir" && pwd -P)"
  else
    target="$(readlink "$apps_dir")"
    case "$target" in
      /*) ;;
      *)
        parent_real="$(cd "$PREFIX" && pwd -P)"
        target="$parent_real/$target"
        ;;
    esac
    apps_real="$(/usr/bin/perl -MCwd=realpath -e '
      my @out;
      for my $s (split m{/}, $ARGV[0]) {
        next if $s eq "" || $s eq ".";
        if ($s eq "..") { pop @out; } else { push @out, $s; }
      }
      my @tail;
      while (@out) {
        my $cur = "/" . join("/", @out);
        if (-e $cur) {
          my $r = realpath($cur);
          print join("/", ($r eq "/" ? "" : $r), @tail);
          exit 0;
        }
        unshift @tail, pop @out;
      }
      print "/" . join("/", @tail);
    ' "$target")"
  fi
  dest_real="$apps_real/$APP/bin"
  if [[ "$PREFIX" == */opt/*/libexec && -L "${PREFIX%/libexec}" ]]; then
    base="${PREFIX%/opt/*}"
    rest="${PREFIX#"$base"/}"
    base_real="$(cd "${base:-/}" && pwd -P)"
    target_lib="${base_real%/}/$rest/lib"
  else
    target_lib="$(cd "$PREFIX" && pwd -P)/lib"
  fi
  rel="$(/usr/bin/perl -MFile::Spec -e 'print File::Spec->abs2rel($ARGV[0], $ARGV[1])' "$target_lib" "$dest_real")"
  printf '@executable_path/%s\n' "$rel"
}

SRC="${MACNV_APP_SRC_DIR:-$HOME/.cache/macnv/src/$APP}"
BUILD="$SRC/build-macnv"
DEST="$PREFIX/apps/$APP/bin"
NVCC="$PREFIX/bin/macnv-nvcc"
LIBCUDA="$PREFIX/lib/libcuda.dylib"
LIBCUDART="$PREFIX/lib/libcudart.dylib"
LIBCUBLAS="$PREFIX/lib/libcublas.dylib"
SYSROOT="$PREFIX/share/macnv/cuda-sysroot"

if (( cuda_only )); then metal=OFF; else metal=ON; fi

# --- SDK prerequisites ------------------------------------------------------
missing_sdk=()
[[ -x "$NVCC" ]] || missing_sdk+=("bin/macnv-nvcc")
[[ -f "$LIBCUDA" ]] || missing_sdk+=("lib/libcuda.dylib")
[[ -f "$LIBCUDART" ]] || missing_sdk+=("lib/libcudart.dylib")
[[ -f "$LIBCUBLAS" ]] || missing_sdk+=("lib/libcublas.dylib")
[[ -d "$SYSROOT/include" ]] || missing_sdk+=("share/macnv/cuda-sysroot/include (macnv runtime install cuda-headers)")
(( ${#missing_sdk[@]} == 0 )) ||
  die "the macnv CUDA SDK in $PREFIX is incomplete; missing:$(printf '\n    %s' "${missing_sdk[@]}")
    Install the SDK first (./install.sh, then macnv runtime install cuda-headers) or pass --prefix <sdk prefix>."

APP_RPATH="$(compute_app_rpath)"

# --- CUDA architecture ---------------------------------------------------------
if [[ "$ARCH" == auto ]]; then
  detected="$(MACNV_HOME="$PREFIX" "$NVCC" --print-arch 2>/dev/null || true)"
  if ARCH="$(normalize_arch "${detected//[[:space:]]/}")"; then
    arch_source="auto: macnv-nvcc --print-arch"
  else
    ARCH="$DEFAULT_ARCH"
    arch_source="auto: default"
  fi
else
  arch_source="--arch"
fi
ARCH_NUM="${ARCH#sm_}"

# Host build tools: an install needs them; a dry run only reports them.
missing_tools=()
command -v git >/dev/null || missing_tools+=("git")
command -v cmake >/dev/null || missing_tools+=("cmake (brew install cmake)")
command -v install_name_tool >/dev/null || missing_tools+=("install_name_tool (xcode-select --install)")
command -v codesign >/dev/null || missing_tools+=("codesign (xcode-select --install)")
[[ -n "${MACNV_NVCC_SSH:-}" || -n "${MACNV_CONTAINER_BIN:-}" ]] ||
  command -v container >/dev/null || command -v docker >/dev/null ||
  missing_tools+=("a CUDA device-compile runner for macnv-nvcc (MACNV_NVCC_SSH, Apple container, or docker)")

cmake_args=(
  -DCMAKE_BUILD_TYPE=Release
  -DBUILD_SHARED_LIBS=OFF
  -DGGML_CUDA=ON
  -DGGML_METAL="$metal"
  -DGGML_METAL_EMBED_LIBRARY=ON
  -DGGML_CUDA_NO_VMM=ON
  -DGGML_CUDA_NO_PEER_COPY=ON
  -DGGML_CUDA_GRAPHS=OFF
  -DGGML_CUDA_NCCL=OFF
  -DGGML_CUDA_COMPRESSION_MODE=none
  -DGGML_BLAS=OFF
  -DGGML_NATIVE=ON
  -DLLAMA_CURL=OFF
  -DLLAMA_BUILD_TESTS=ON
  -DLLAMA_BUILD_TOOLS=ON
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_SERVER=ON
  -DCMAKE_CUDA_COMPILER="$NVCC"
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH_NUM"
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
  -DCUDAToolkit_ROOT="$SYSROOT"
  -DCUDAToolkit_NVCC_EXECUTABLE="$NVCC"
  -DCUDAToolkit_INCLUDE_DIR="$SYSROOT/include"
  -DCUDA_cuda_driver_LIBRARY="$LIBCUDA"
  -DCUDA_cudart_LIBRARY="$LIBCUDART"
  -DCUDA_cublas_LIBRARY="$LIBCUBLAS"
  -DCMAKE_EXE_LINKER_FLAGS="-L\"$PREFIX/lib\""
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$BUILD/bin"
)

if (( dry_run )); then
  step "macnv recipe: $APP (dry run, nothing is changed)"
  note "prefix:          $PREFIX"
  note "cuda compiler:   $NVCC (found)"
  note "cuda libraries:  $LIBCUDA $LIBCUDART $LIBCUBLAS (found)"
  note "cuda sysroot:    $SYSROOT (found)"
  note "cuda arch:       $ARCH ($arch_source)"
  note "upstream:        $UPSTREAM_URL"
  note "pinned tag:      $UPSTREAM_TAG"
  note "pinned commit:   $UPSTREAM_COMMIT"
  note "checkout:        $SRC"
  note "build dir:       $BUILD"
  note "cmake flags:     ${cmake_args[*]}"
  note "targets:         ${BINARIES[*]}"
  note "install into:    $DEST (rpath $APP_RPATH)"
  for bin in "${BINARIES[@]}"; do note "  $DEST/$bin"; done
  for tool in "${missing_tools[@]:-}"; do
    [[ -n "$tool" ]] && warn "a real install needs: $tool"
  done
  exit 0
fi

(( ${#missing_tools[@]} == 0 )) || die "missing build prerequisites:$(printf '\n    %s' "${missing_tools[@]}")"

# macnv-nvcc resolves the SDK and target architecture from these.
export MACNV_HOME="$PREFIX"
export MACNV_CUDA_ARCH="$ARCH"

# require_clean_checkout <dir>: fail when tracked files (or submodules) carry local changes.
require_clean_checkout() {
  local changes
  changes="$(git -C "$1" status --porcelain --untracked-files=no --ignore-submodules=untracked)" ||
    die "cannot inspect $1 with git status"
  if [[ -n "$changes" ]]; then
    printf '%s\n' "$changes" >&2
    die "$1 has local changes to the pinned upstream sources; commit or discard them (git -C \"$1\" stash), or set MACNV_APP_SRC_DIR to a clean checkout"
  fi
}

# --- Source checkout ----------------------------------------------------------
step "llama.cpp $UPSTREAM_TAG ($SRC)"
if [[ ! -d "$SRC/.git" ]]; then
  if [[ -e "$SRC" ]] && [[ -n "$(ls -A "$SRC" 2>/dev/null)" ]]; then
    die "$SRC exists and is not a git checkout (set MACNV_APP_SRC_DIR to another directory)"
  fi
  mkdir -p "$(dirname "$SRC")"
  git clone --filter=blob:none --no-checkout "$UPSTREAM_URL" "$SRC"
  if ! git -C "$SRC" checkout --quiet --detach "$UPSTREAM_COMMIT" 2>/dev/null; then
    git -C "$SRC" fetch --quiet origin "$UPSTREAM_COMMIT"
    git -C "$SRC" checkout --quiet --detach "$UPSTREAM_COMMIT"
  fi
else
  cur="$(git -C "$SRC" rev-parse HEAD)"
  [[ "$cur" == "$UPSTREAM_COMMIT" ]] ||
    die "$SRC is at $cur (expected $UPSTREAM_COMMIT); remove it or set MACNV_APP_SRC_DIR"
fi
# Never build locally modified upstream sources (untracked build output is ignored).
require_clean_checkout "$SRC"
note "at $UPSTREAM_COMMIT"
SRC="$(cd "$SRC" && pwd -P)"
BUILD="$SRC/build-macnv"

# --- Configure & build ----------------------------------------------------------
need_configure=0
cache="$BUILD/CMakeCache.txt"
if [[ ! -f "$cache" ]] || (( reconfigure )); then
  need_configure=1
elif ! grep -q "^GGML_METAL:BOOL=$metal\$" "$cache" ||
     ! grep -q '^GGML_CUDA:BOOL=ON$' "$cache" ||
     ! grep -q "^CMAKE_CUDA_ARCHITECTURES:STRING=$ARCH_NUM\$" "$cache" ||
     ! grep -qF "CMAKE_CUDA_COMPILER:FILEPATH=$NVCC" "$cache"; then
  need_configure=1
fi

if (( need_configure )); then
  step "Configuring (GGML_CUDA=ON GGML_METAL=$metal, $ARCH)"
  cmake -S "$SRC" -B "$BUILD" "${cmake_args[@]}"
fi

step "Building ${BINARIES[*]}"
cmake --build "$BUILD" --config Release -j "$(sysctl -n hw.ncpu)" --target "${BINARIES[@]}"

# --- Install ----------------------------------------------------------------------
step "Installing into $DEST"
ensure_apps_dir "$PREFIX/apps"
mkdir -p "$DEST"
for bin in "${BINARIES[@]}"; do
  built="$BUILD/bin/$bin"
  [[ -x "$built" ]] || die "$bin was not built ($built)"
  tmp="$DEST/.$bin.tmp"
  install -m 0755 "$built" "$tmp"
  if ! otool -l "$tmp" | grep -qF "path $APP_RPATH "; then
    install_name_tool -add_rpath "$APP_RPATH" "$tmp"
    # Editing load commands invalidates the arm64 signature; re-sign ad hoc.
    codesign --force --sign - "$tmp" >/dev/null
  fi
  mv -f "$tmp" "$DEST/$bin"
  note "$DEST/$bin"
done

step "llama.cpp ready"
note "run: $PREFIX/bin/macnv app bench $APP --model <model.gguf>"
note "run: $PREFIX/bin/macnv exec cuda -- $DEST/test-backend-ops test -o ADD"
