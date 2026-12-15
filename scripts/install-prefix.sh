#!/usr/bin/env bash
#
# scripts/install-prefix.sh — build and stage macnv into a relocatable SDK prefix or a
# release archive, generate relocatable pkg-config and CMake metadata, and verify every
# staged Mach-O load path. NVIDIA GSP firmware and CUDA Toolkit headers are never staged.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$ROOT/build"
# shellcheck source=scripts/nvk-clients.sh
source "$SCRIPT_DIR/nvk-clients.sh"
NVK_DIR="$BUILD_DIR/nvk/install"
NVK_LIB=lib/libvulkan_nouveau.dylib
NVK_ICD=share/vulkan/icd.d/nouveau_icd.json
UNIVERSAL_CLIENTS="libmacnv_wire libmacnv_metal libmacnv_wsi_metal"

MACOS_MIN_VERSION="${MACOS_MIN_VERSION:-15.0}"

PREFIX="${MACNV_HOME:-$HOME/.local/macnv}"
PREFIX_SET=0
BIN_DIR="$HOME/.local/bin"
CREATE_SYMLINK=1
STAGE_EXISTING=0
REQUIRE_NVK=0
BUILD_NVK=0
NO_NVK=0
UNIVERSAL=0
REQUIRE_UNIVERSAL=0
REGISTER=0
DIST_DIR=""
VERSION="${VERSION:-0.1.0-dev}"

usage() {
  cat <<EOF
Usage: $0 [options] [PREFIX]

Builds macnv (unless --stage-existing) and stages it into a relocatable prefix:
bin/ (macnv, macnv-stat, macnv-nvcc, macnv-fetch-cuda-headers), libexec/macnv/
(macnvd, macnv-probe, macnv-fetch-firmware, opt-in recipes), lib/ (dylibs,
pkg-config, CMake), include/macnv/, and share/macnv/.
An existing build/nvk/install is staged by default unless --no-nvk is set.

Options:
  --prefix DIR        Installation prefix (default: \$MACNV_HOME or ~/.local/macnv);
                      a positional PREFIX is accepted for compatibility
  --bin-dir DIR       Directory for the 'macnv' symlink (default: ~/.local/bin)
  --no-symlink        Do not create <bin-dir>/macnv
  --no-deps           Accepted for installer compatibility (this script installs no dependencies)
  --stage-existing    Stage build/ without rebuilding, including NVK if present
  --with-nvk          Build and stage the Vulkan driver; with --stage-existing require it instead
  --no-nvk            Skip building and staging NVK, even with --stage-existing
  --universal         Build the Vulkan driver and client dylibs as arm64 + x86_64 (build-nvk.sh --universal);
                      implies --with-nvk and --require-universal
  --require-nvk       Require the Vulkan driver and ICD produced by make nvk
  --require-universal Require arm64 + x86_64 slices in libvulkan_nouveau and the macnv_wire/metal/wsi_metal
                      client dylibs (implies --require-nvk; build with make nvk-universal)
  --version VER       Version string (default: \$VERSION or 0.1.0-dev)
  --dist-dir DIR      Stage into a clean macnv-<VER>-macos-arm64 tree and write
                      DIR/macnv-<VER>-macos-arm64.tar.gz, its .sha256, and SHA256SUMS
  --register          Run '<prefix>/bin/macnv sdk register' (~/.config/macnv/sdk.json)
  --no-register       Do not register the prefix for SDK discovery (default)
  -h, --help          Show this help
EOF
}

step() { printf '\n==> %s\n' "$*"; }
die() {
  printf 'install-prefix: error: %s\n' "$*" >&2
  exit 1
}
require_arg() { [[ "$2" -ge 2 ]] || die "$1 requires a value"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)
      require_arg "$1" $#
      PREFIX="$2"
      PREFIX_SET=1
      shift 2
      ;;
    --bin-dir)
      require_arg "$1" $#
      BIN_DIR="$2"
      shift 2
      ;;
    --no-symlink) CREATE_SYMLINK=0; shift ;;
    --no-deps) shift ;;
    --stage-existing) STAGE_EXISTING=1; shift ;;
    --with-nvk) BUILD_NVK=1; REQUIRE_NVK=1; shift ;;
    --no-nvk) NO_NVK=1; shift ;;
    --universal) UNIVERSAL=1; BUILD_NVK=1; REQUIRE_UNIVERSAL=1; REQUIRE_NVK=1; shift ;;
    --require-nvk) REQUIRE_NVK=1; shift ;;
    --require-universal) REQUIRE_UNIVERSAL=1; REQUIRE_NVK=1; shift ;;
    --version)
      require_arg "$1" $#
      VERSION="$2"
      shift 2
      ;;
    --dist-dir)
      require_arg "$1" $#
      DIST_DIR="$2"
      shift 2
      ;;
    --register) REGISTER=1; shift ;;
    --no-register) REGISTER=0; shift ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*) die "unknown option: $1" ;;
    *)
      ((PREFIX_SET == 0)) || die "unexpected argument: $1"
      PREFIX="$1"
      PREFIX_SET=1
      shift
      ;;
  esac
done

if ((NO_NVK && REQUIRE_NVK)); then
  die "--no-nvk conflicts with --with-nvk, --universal, --require-nvk, and --require-universal"
fi
STAGE_NVK=$REQUIRE_NVK
if ((! NO_NVK)) && [[ -e "$NVK_DIR/$NVK_LIB" || -e "$NVK_DIR/$NVK_ICD" ]]; then
  STAGE_NVK=1
fi
VERSION="${VERSION#v}"
[[ "$VERSION" =~ ^[0-9A-Za-z._+-]+$ ]] || die "invalid version '$VERSION' (allowed characters: 0-9A-Za-z._+-)"
[[ -n "$PREFIX" ]] || die "empty prefix"
case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
while [[ "$PREFIX" == */ && "$PREFIX" != "/" ]]; do PREFIX="${PREFIX%/}"; done
[[ "$PREFIX" != "/" ]] || die "refusing to stage into /"
if [[ -e "$PREFIX/.git" || -L "$PREFIX/.git" || ( -e "$PREFIX/Makefile" && -e "$PREFIX/src/macnvd.c" ) ]]; then
  die "refusing to stage into source checkout '$PREFIX' (unset MACNV_HOME or pass --prefix ~/.local/macnv)"
fi
case "$BIN_DIR" in /*) ;; *) BIN_DIR="$PWD/$BIN_DIR" ;; esac
BIN_DIR="${BIN_DIR%/}"

if [[ "$(uname -s)" == "Darwin" ]]; then
  DYLIB_EXT="dylib"
else
  DYLIB_EXT="so"
fi

DIST_TMP=""
STUB_TMP=""
cleanup() {
  if [[ -n "$DIST_TMP" && -d "$DIST_TMP" ]]; then
    rm -rf "$DIST_TMP"
  fi
  if [[ -n "$STUB_TMP" && -d "$STUB_TMP" ]]; then
    rm -rf "$STUB_TMP"
  fi
}
trap cleanup EXIT

RELEASE_NAME="macnv-${VERSION}-macos-arm64"
if [[ -n "$DIST_DIR" ]]; then
  case "$DIST_DIR" in /*) ;; *) DIST_DIR="$PWD/$DIST_DIR" ;; esac
  DIST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/macnv-dist.XXXXXX")"
  PREFIX="$DIST_TMP/$RELEASE_NAME"
  CREATE_SYMLINK=0
  REGISTER=0
fi

# ---------------------------------------------------------------------------
# Build (unless --stage-existing)
# ---------------------------------------------------------------------------
if ((STAGE_EXISTING == 0)); then
  step "Building macnv ${VERSION}"
  NCPU="$(sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
  make -C "$ROOT" -j "$NCPU" MACOS_MIN_VERSION="$MACOS_MIN_VERSION" VERSION="$VERSION" all macnv
  if ((BUILD_NVK)); then
    step "Building the NVK Vulkan driver"
    if ((UNIVERSAL)); then
      bash "$ROOT/scripts/build-nvk.sh" --universal
    else
      bash "$ROOT/scripts/build-nvk.sh"
    fi
  fi
fi

for required in macnv macnvd macnv-probe macnv-stat "libmacnv_wire.$DYLIB_EXT" "libcuda.$DYLIB_EXT" \
  "libcudart.$DYLIB_EXT" "libcublas.$DYLIB_EXT"; do
  [[ -f "$BUILD_DIR/$required" ]] || die "missing build/$required (run: make all macnv)"
done
NEED_UNIVERSAL_CLIENTS=$REQUIRE_UNIVERSAL
if ((STAGE_NVK)); then
  [[ -s "$NVK_DIR/$NVK_LIB" && -s "$NVK_DIR/$NVK_ICD" ]] || die "missing NVK driver or ICD (run: make nvk)"
  if [[ "$DYLIB_EXT" == "dylib" ]] && is_universal "$NVK_DIR/$NVK_LIB"; then
    NEED_UNIVERSAL_CLIENTS=1
  fi
fi
if ((NEED_UNIVERSAL_CLIENTS)); then
  if ((! STAGE_EXISTING)); then
    make -C "$ROOT" -j "$NCPU" MACOS_MIN_VERSION="$MACOS_MIN_VERSION" VERSION="$VERSION" \
      libmacnv_wire-x86_64 libmacnv_metal-x86_64 libmacnv_wsi_metal-x86_64
  fi
  for lib in $UNIVERSAL_CLIENTS; do
    arm="$BUILD_DIR/$lib.dylib"
    x86="$BUILD_DIR/x86_64/$lib.dylib"
    [[ -f "$arm" ]] || die "missing $lib.dylib (run: make nvk-universal)"
    [[ -f "$x86" && ! "$x86" -ot "$arm" ]] ||
      die "missing or stale x86_64 slice for $lib.dylib (run: make $lib-x86_64 or make nvk-universal)"
  done
fi

# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------
step "Staging macnv ${VERSION} into ${PREFIX}"
mkdir -p \
  "$PREFIX/bin" \
  "$PREFIX/libexec/macnv" \
  "$PREFIX/lib/pkgconfig" \
  "$PREFIX/lib/cmake/macnv" \
  "$PREFIX/include/macnv" \
  "$PREFIX/share/macnv/python" \
  "$PREFIX/share/macnv/kernels" \
  "$PREFIX/share/macnv/licenses"

stage_exec() { install -m 0755 "$1" "$PREFIX/$2"; }
stage_file() { install -m 0644 "$1" "$PREFIX/$2"; }

# Executables and helper scripts
stage_exec "$BUILD_DIR/macnv" "bin/macnv"
stage_exec "$BUILD_DIR/macnv-stat" "bin/macnv-stat"
stage_exec "$ROOT/scripts/macnv-nvcc.sh" "bin/macnv-nvcc"
stage_exec "$ROOT/scripts/fetch-cuda-headers.sh" "bin/macnv-fetch-cuda-headers"
stage_exec "$BUILD_DIR/macnvd" "libexec/macnv/macnvd"
stage_exec "$BUILD_DIR/macnv-probe" "libexec/macnv/macnv-probe"
stage_exec "$ROOT/scripts/fetch-firmware.sh" "libexec/macnv/macnv-fetch-firmware"
# Installed runtime builds use the SDK's wire headers and library, not a source checkout.
NVK_TOOLS=libexec/macnv/nvk
rm -rf "${PREFIX:?}/${NVK_TOOLS:?}"
mkdir -p "$PREFIX/$NVK_TOOLS/scripts" "$PREFIX/$NVK_TOOLS/patches/mesa"
for tool in scripts/build-nvk.sh scripts/verify-nvk.sh scripts/nvk-clients.sh; do
  stage_exec "$ROOT/$tool" "$NVK_TOOLS/$tool"
done
for patch in "$ROOT"/patches/mesa/{manifest.json,*.patch}; do
  stage_file "$patch" "$NVK_TOOLS/patches/mesa/$(basename "$patch")"
done
if ((STAGE_NVK)); then
  mkdir -p "$PREFIX/share/vulkan/icd.d"
  stage_exec "$NVK_DIR/$NVK_LIB" "$NVK_LIB"
  stage_file "$NVK_DIR/$NVK_ICD" "$NVK_ICD"
  if [[ -d "$NVK_DIR/share/drirc.d" ]]; then
    mkdir -p "$PREFIX/share/drirc.d"
    for conf in "$NVK_DIR"/share/drirc.d/*.conf; do
      [[ -f "$conf" ]] && stage_file "$conf" "share/drirc.d/$(basename "$conf")"
    done
  fi
fi

# Opt-in app recipes (never built by the core; replaced wholesale to drop stale files)
rm -rf "$PREFIX/libexec/macnv/recipes"
for recipe_dir in "$ROOT/recipes"/*/; do
  [[ -d "$recipe_dir" ]] || continue
  name="$(basename "$recipe_dir")"
  mkdir -p "$PREFIX/libexec/macnv/recipes/$name"
  while IFS= read -r -d '' f; do
    rel="${f#"$recipe_dir"}"
    mkdir -p "$PREFIX/libexec/macnv/recipes/$name/$(dirname "$rel")"
    if [[ "$f" == *.sh ]]; then
      stage_exec "$f" "libexec/macnv/recipes/$name/$rel"
    else
      stage_file "$f" "libexec/macnv/recipes/$name/$rel"
    fi
  done < <(find "$recipe_dir" -type f -print0)
done

# Prefer current build products to the copies cached with NVK.
for lib in libmacnv_wire libcuda libcudart libcublas libmacnv_metal libmacnv_wsi_metal; do
  dest="lib/${lib}.${DYLIB_EXT}"
  native="$BUILD_DIR/${lib}.${DYLIB_EXT}"
  [[ -f "$native" ]] || continue
  if [[ " $UNIVERSAL_CLIENTS " == *" $lib "* && "$DYLIB_EXT" == dylib ]]; then
    x86="$BUILD_DIR/x86_64/$lib.dylib"
    nvk_copy="$NVK_DIR/$dest"
    if [[ -f "$x86" && ! "$x86" -ot "$native" ]]; then
      stage_universal_client "$native" "$x86" "$PREFIX/$dest"
      continue
    elif ((STAGE_NVK)) && [[ ! -f "$x86" && -f "$nvk_copy" && ! "$nvk_copy" -ot "$native" ]] && is_universal "$nvk_copy"; then
      stage_exec "$nvk_copy" "$dest"
      continue
    fi
  fi
  stage_exec "$native" "$dest"
done
if [[ -f "$PREFIX/lib/libcublas.${DYLIB_EXT}" ]]; then
  ln -sfn "libcublas.${DYLIB_EXT}" "$PREFIX/lib/libcublasLt.${DYLIB_EXT}"
fi
# Empty arm64 static stub so CMake enable_language(CUDA)'s implicit -lcudadevrt links cleanly.
if [[ "$(uname -s)" == "Darwin" ]] && command -v cc >/dev/null 2>&1 && command -v ar >/dev/null 2>&1; then
  STUB_TMP="$(mktemp -d "${TMPDIR:-/tmp}/macnv-cudadevrt.XXXXXX")"
  printf 'void __macnv_cudadevrt_stub(void) {}\n' >"$STUB_TMP/stub.c"
  cc -arch arm64 -mmacosx-version-min="$MACOS_MIN_VERSION" -c "$STUB_TMP/stub.c" -o "$STUB_TMP/stub.o"
  rm -f "$PREFIX/lib/libcudadevrt.a"
  ar rcs "$PREFIX/lib/libcudadevrt.a" "$STUB_TMP/stub.o"
  chmod 0644 "$PREFIX/lib/libcudadevrt.a"
  rm -rf "$STUB_TMP"
  STUB_TMP=""
fi
# Public headers, prebuilt device kernels, Python discovery
for hdr in "$ROOT"/include/macnv/*.h; do
  stage_file "$hdr" "include/macnv/$(basename "$hdr")"
done
for cubin in "$ROOT"/share/macnv/kernels/*.cubin; do
  [[ -f "$cubin" ]] && stage_file "$cubin" "share/macnv/kernels/$(basename "$cubin")"
done
stage_exec "$ROOT/share/macnv/python/macnv_discover.py" "share/macnv/python/macnv_discover.py"

# Licenses and VERSION
stage_file "$ROOT/LICENSE" "share/macnv/licenses/LICENSE"
stage_file "$ROOT/LICENSES/THIRD_PARTY_LICENSES.md" "share/macnv/licenses/THIRD_PARTY_LICENSES.md"
printf '%s\n' "$VERSION" >"$PREFIX/share/macnv/VERSION"

# ---------------------------------------------------------------------------
# Relocatable pkg-config and CMake metadata
# ---------------------------------------------------------------------------
step "Generating relocatable pkg-config and CMake package metadata"
# pkg-config expands ${pcfiledir}/${prefix}; they must stay literal here.
# shellcheck disable=SC2016
write_pc() {
  local name="$1" desc="$2" requires="$3" lib="$4"
  {
    printf 'prefix=${pcfiledir}/../..\n'
    printf 'exec_prefix=${prefix}\n'
    printf 'libdir=${exec_prefix}/lib\n'
    printf 'includedir=${prefix}/include\n\n'
    printf 'Name: %s\n' "$name"
    printf 'Description: %s\n' "$desc"
    printf 'Version: %s\n' "$VERSION"
    [[ -z "$requires" ]] || printf 'Requires.private: %s\n' "$requires"
    printf 'Cflags: -I${includedir}\n'
    printf 'Libs: -L${libdir} -Wl,-rpath,${libdir} -l%s\n' "$lib"
  } >"$PREFIX/lib/pkgconfig/${name}.pc"
}
write_pc macnv-wire "macnv Wire v3 daemon client transport" "" macnv_wire
write_pc macnv-cuda "macnv CUDA Driver API over macnvd" macnv-wire cuda
write_pc macnv-cudart "macnv CUDA Runtime API over libcuda" macnv-cuda cudart
write_pc macnv-cublas "macnv cuBLAS v2 API over libcuda" macnv-cuda cublas
if [[ -f "$PREFIX/lib/libmacnv_metal.${DYLIB_EXT}" ]]; then
  write_pc macnv-metal "macnv zero-copy Apple Silicon Metal and cross-GPU ring fabric" "" macnv_metal
fi

sed "s|@MACNV_VERSION@|${VERSION}|g" "$ROOT/packaging/cmake/macnvConfig.cmake.in" \
  >"$PREFIX/lib/cmake/macnv/macnvConfig.cmake"
if grep -qE '@[A-Z0-9_]+@' "$PREFIX/lib/cmake/macnv/macnvConfig.cmake"; then
  die "unreplaced placeholder in macnvConfig.cmake"
fi

# ---------------------------------------------------------------------------
# Verify: no bundled firmware or CUDA headers in release trees, relocatable Mach-O
# ---------------------------------------------------------------------------
if [[ -n "$DIST_TMP" ]]; then
  leaks="$(find "$PREFIX" \( -path '*/nvidia/*/gsp/*' -o -path '*/share/macnv/firmware*' \
    -o -path '*/share/macnv/cuda-sysroot*' -o -name '*-570.*.bin' \) -print)"
  [[ -z "$leaks" ]] || die "release staging must not bundle NVIDIA firmware or CUDA headers: $leaks"
fi

version_le() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    split(a, x, "."); split(b, y, ".")
    if (x[1] + 0 != y[1] + 0) exit !(x[1] + 0 < y[1] + 0)
    exit !(x[2] + 0 <= y[2] + 0)
  }'
}

verify_macho() {
  local f="$1" arch
  for arch in $(lipo -archs "$f"); do
    verify_macho_arch "$f" "$arch"
  done
}

verify_macho_arch() {
  local f="$1" arch="$2" bad dep_lines rpaths dup_rpaths dylib_id minos fdir is_exec
  dep_lines="$(otool -arch "$arch" -L "$f" | sed -n '2,$p' | sed -E 's/^[[:space:]]+//; s/ \(compatibility version .*$//')"
  bad="$(grep -v -E '^(/usr/lib/|/System/|@rpath/|@loader_path/|@executable_path/)' <<<"$dep_lines" || true)"
  [[ -z "$bad" ]] || die "non-relocatable load path in ${f#"$PREFIX"/} ($arch): $bad"
  if file -b "$f" | grep -q 'dynamically linked shared library'; then
    dylib_id="$(otool -arch "$arch" -D "$f" | sed -n '2p')"
    [[ "$dylib_id" == @rpath/* ]] || die "non-@rpath install name in ${f#"$PREFIX"/} ($arch): ${dylib_id:-unset}"
  fi
  rpaths="$(otool -arch "$arch" -l "$f" | awk '/cmd LC_RPATH/ {r = 1; next} r && $1 == "path" {print $2; r = 0}')"
  if [[ -n "$rpaths" ]]; then
    bad="$(grep -v -E '^(@loader_path|@executable_path)' <<<"$rpaths" || true)"
    [[ -z "$bad" ]] || die "non-relocatable LC_RPATH in ${f#"$PREFIX"/} ($arch): $bad"
    fdir="$(dirname "$f")"
    is_exec=0
    if file -b "$f" | grep -q 'executable'; then
      is_exec=1
    fi
    # Reject duplicate resolved LC_RPATH entries so Homebrew's keg relocation leaves
    # pre-signed Mach-O binaries untouched instead of stripping Developer ID signatures.
    dup_rpaths="$(awk -v dir="$fdir" -v is_exec="$is_exec" '
      function norm(p,    n, i, out, seg, stack, sp) {
        out = (substr(p, 1, 1) == "/" ? "/" : "")
        n = split(p, seg, "/")
        sp = 0
        for (i = 1; i <= n; i++) {
          if (seg[i] == "" || seg[i] == ".") continue
          if (seg[i] == "..") {
            if (sp > 0 && stack[sp] != "..") sp--
            else if (out == "") stack[++sp] = ".."
          } else {
            stack[++sp] = seg[i]
          }
        }
        for (i = 1; i <= sp; i++) {
          out = (i == 1 ? out stack[i] : out "/" stack[i])
        }
        return (out == "" ? "." : out)
      }
      {
        p = $0
        if (p == "@loader_path" || index(p, "@loader_path/") == 1) {
          p = norm(dir substr(p, length("@loader_path") + 1))
        } else if (is_exec && (p == "@executable_path" || index(p, "@executable_path/") == 1)) {
          p = norm(dir substr(p, length("@executable_path") + 1))
        }
        if (seen[p]++) print p
      }
    ' <<<"$rpaths")"
    [[ -z "$dup_rpaths" ]] || die "duplicate resolved LC_RPATH in ${f#"$PREFIX"/} ($arch): $dup_rpaths"
  fi
  minos="$(otool -arch "$arch" -l "$f" | awk '/LC_BUILD_VERSION/ {b = 1} b && $1 == "minos" {print $2; exit}')"
  if [[ -z "$minos" ]] || ! version_le "$minos" "$MACOS_MIN_VERSION"; then
    die "${f#"$PREFIX"/} minos is '${minos:-unset}', above macOS $MACOS_MIN_VERSION"
  fi
}

if [[ "$DYLIB_EXT" == "dylib" ]]; then
  step "Verifying Mach-O load paths and deployment target (macOS ${MACOS_MIN_VERSION})"
  while IFS= read -r -d '' f; do
    file -b "$f" | grep -q 'Mach-O' || continue
    verify_macho "$f"
  done < <(find "$PREFIX/bin" "$PREFIX/libexec/macnv" "$PREFIX/lib" -maxdepth 1 -type f -print0)
  if ((NEED_UNIVERSAL_CLIENTS)); then
    for lib in $UNIVERSAL_CLIENTS libvulkan_nouveau; do
      f="$PREFIX/lib/${lib}.dylib"
      [[ -f "$f" ]] || die "missing lib/${lib}.dylib (run: make nvk-universal)"
      if ! is_universal "$f"; then
        die "lib/${lib}.dylib is not universal (arm64 + x86_64): $(lipo -archs "$f") (run: make nvk-universal)"
      fi
      codesign --verify --strict "$f" || die "invalid signature: lib/${lib}.dylib"
    done
  fi
  if ((STAGE_NVK)); then
    if ((REQUIRE_UNIVERSAL)); then
      "$ROOT/scripts/verify-nvk.sh" --require-universal "$PREFIX/$NVK_LIB"
    else
      "$ROOT/scripts/verify-nvk.sh" "$PREFIX/$NVK_LIB"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Symlink, discovery registration, release archive
# ---------------------------------------------------------------------------
if ((CREATE_SYMLINK)); then
  mkdir -p "$BIN_DIR"
  ln -sfn "$PREFIX/bin/macnv" "$BIN_DIR/macnv"
  echo "Symlinked $BIN_DIR/macnv -> $PREFIX/bin/macnv"
fi

if ((REGISTER)); then
  step "Registering SDK discovery (~/.config/macnv/sdk.json)"
  env -u MACNV_HOME "$PREFIX/bin/macnv" sdk register
fi

if [[ -n "$DIST_DIR" ]]; then
  mkdir -p "$DIST_DIR"
  ARCHIVE="$DIST_DIR/${RELEASE_NAME}.tar.gz"
  COPYFILE_DISABLE=1 tar -czf "$ARCHIVE" -C "$DIST_TMP" "$RELEASE_NAME"
  (
    cd "$DIST_DIR"
    shasum -a 256 "${RELEASE_NAME}.tar.gz" >"${RELEASE_NAME}.tar.gz.sha256"
    cp "${RELEASE_NAME}.tar.gz.sha256" SHA256SUMS
  )
  step "Release archive ready: $ARCHIVE"
else
  step "Relocatable macnv SDK prefix ready: $PREFIX"
fi
