#!/usr/bin/env bash
#
# install.sh — one-command source installer for macnv on Apple Silicon macOS.
#
# Checks and installs missing prerequisites (Xcode Command Line Tools, the
# unmodified Apple-signed TinyGPU.app, and SHA-256 verified NVIDIA GSP
# firmware kept outside the binaries), builds macnv, and stages a relocatable
# SDK prefix.
#
# Default stack: macnvd + CUDA Driver API + CUDA Runtime + cuBLAS + Metal fabric + CLI.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ORIG_ARGS=("$@")

PREFIX="${MACNV_HOME:-$HOME/.local/macnv}"
BIN_DIR="$HOME/.local/bin"
NO_SYMLINK=0
NO_DEPS=0
WITH_FIRMWARE=1
DRY_RUN=0
STAGE_EXISTING=0
WITH_NVK=0
NO_NVK=0
UNIVERSAL_NVK=0
REGISTER=1

TINYGPU_PINNED_COMMIT="c0d024f9ff0e1dc8fdf217f255da7101d91e8323"
TINYGPU_ZIP_SHA256="0c47285e2232643210555cf30ce08289b9e55da261c300e0c82e8448a359a21f"
TINYGPU_ZIP_URL="${MACNV_TINYGPU_ZIP_URL:-https://github.com/tinygrad/tinygpu_releases/raw/${TINYGPU_PINNED_COMMIT}/TinyGPU.zip}"
TINYGPU_TEAM_ID="9YG3G8543N"
TINYGPU_APP="/Applications/TinyGPU.app"
if [[ -n "${MACNV_TINYGPU_APP:-}" ]]; then
  # Accept the bundle or its Contents/MacOS/TinyGPU executable (matches `macnv doctor`).
  TINYGPU_APP="$MACNV_TINYGPU_APP"
  while [[ "$TINYGPU_APP" == */ && "$TINYGPU_APP" != "/" ]]; do TINYGPU_APP="${TINYGPU_APP%/}"; done
  TINYGPU_APP="${TINYGPU_APP%/Contents/MacOS/TinyGPU}"
  case "$TINYGPU_APP" in
    /|"") printf 'install.sh: error: MACNV_TINYGPU_APP does not name a TinyGPU.app\n' >&2; exit 1 ;;
  esac
fi

# GSP firmware destination: macnvd searches MACNV_FW_DIR first, then the XDG data dir.
FIRMWARE_DEST="${MACNV_FW_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/macnv/firmware}"

usage() {
  cat <<EOF
Usage: $0 [options]

Builds macnv from source and stages a relocatable SDK prefix. The default
install is the core daemon (macnvd), the CUDA Driver API (libcuda), CUDA
Runtime (libcudart), cuBLAS (libcublas), the Metal fabric (libmacnv_metal),
macnv-nvcc, and the macnv CLI. An existing NVK Vulkan driver in
build/nvk/install is staged by default, but NVK is not built unless requested.

Options:
  --prefix PATH     Installation prefix (default: \$MACNV_HOME or ~/.local/macnv)
  --bin-dir PATH    Directory for the 'macnv' symlink (default: ~/.local/bin)
  --no-symlink      Do not create <bin-dir>/macnv
  --no-firmware     Skip fetching NVIDIA GSP firmware (run scripts/fetch-firmware.sh later)
  --no-deps         Skip automatic prerequisite installation (CLT, TinyGPU.app, GSP firmware)
  --with-nvk        Build and stage the NVK Vulkan driver (needs Rust, bindgen, Meson, Ninja,
                    pkg-config and glslang; see scripts/build-nvk.sh)
  --no-nvk          Skip building and staging NVK, even with --stage-existing
  --universal       Include arm64 + x86_64 NVK and client libraries for Rosetta 2;
                    building requires: rustup target add x86_64-apple-darwin
  --stage-existing  Stage build/ without rebuilding, including NVK if present;
                    --with-nvk or --universal requires the corresponding build
  --no-register     Skip post-install 'macnv sdk register' (~/.config/macnv/sdk.json)
  --dry-run         Print planned installation actions without modifying the system
  -h, --help        Show this help

Environment:
  MACNV_HOME              Default installation prefix
  MACNV_FW_DIR            GSP firmware destination (default: \${XDG_DATA_HOME:-~/.local/share}/macnv/firmware)
  MACNV_TINYGPU_APP       TinyGPU.app location (default: /Applications/TinyGPU.app)
EOF
}

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'install.sh: error: %s\n' "$*" >&2; exit 1; }

require_arg() {
  [[ "$2" -ge 2 ]] || die "$1 requires a value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)         require_arg "$1" $#; PREFIX="$2"; shift 2 ;;
    --bin-dir)        require_arg "$1" $#; BIN_DIR="$2"; shift 2 ;;
    --no-symlink)     NO_SYMLINK=1; shift ;;
    --no-firmware)    WITH_FIRMWARE=0; shift ;;
    --no-deps)        NO_DEPS=1; shift ;;
    --with-nvk)       WITH_NVK=1; shift ;;
    --no-nvk)         NO_NVK=1; shift ;;
    --universal)      WITH_NVK=1; UNIVERSAL_NVK=1; shift ;;
    --stage-existing) STAGE_EXISTING=1; shift ;;
    --no-register)    REGISTER=0; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                die "unknown option: $1" ;;
  esac
done

(( NO_NVK && WITH_NVK )) && die "--no-nvk conflicts with --with-nvk and --universal"
HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [[ "$HOST_OS" != "Darwin" || "$HOST_ARCH" != "arm64" ]]; then
  if (( DRY_RUN == 0 )); then
    die "macnv requires Apple Silicon macOS (Darwin arm64); detected ${HOST_OS} ${HOST_ARCH}"
  fi
fi

# Arguments forwarded to scripts/install-prefix.sh.
INSTALL_PREFIX_ARGS=(--prefix "$PREFIX" --bin-dir "$BIN_DIR")
(( NO_SYMLINK ))     && INSTALL_PREFIX_ARGS+=(--no-symlink)
(( NO_DEPS ))        && INSTALL_PREFIX_ARGS+=(--no-deps)
(( STAGE_EXISTING )) && INSTALL_PREFIX_ARGS+=(--stage-existing)
if (( UNIVERSAL_NVK )); then
  INSTALL_PREFIX_ARGS+=(--universal)
elif (( WITH_NVK )); then
  INSTALL_PREFIX_ARGS+=(--with-nvk)
elif (( NO_NVK )); then
  INSTALL_PREFIX_ARGS+=(--no-nvk)
fi

# ---------------------------------------------------------------------------
# Dry-run summary
# ---------------------------------------------------------------------------
if (( DRY_RUN )); then
  step "macnv installer dry-run plan"
  echo "  Host:       ${HOST_OS} ${HOST_ARCH}"
  echo "  Source:     ${SCRIPT_DIR}"
  echo "  Prefix:     ${PREFIX}"
  if (( NO_SYMLINK )); then
    echo "  Symlink:    disabled (--no-symlink)"
  else
    echo "  Symlink:    ${BIN_DIR}/macnv -> ${PREFIX}/bin/macnv"
  fi
  if (( REGISTER )); then
    echo "  Discovery:  ~/.config/macnv/sdk.json (macnv sdk register)"
  else
    echo "  Discovery:  skipped (--no-register)"
  fi
  if (( NO_NVK )); then
    echo "  NVK:        skipped (--no-nvk)"
  elif (( STAGE_EXISTING )); then
    if (( UNIVERSAL_NVK )); then
      echo "  NVK:        require existing universal arm64 + x86_64 driver and clients"
    elif (( WITH_NVK )); then
      echo "  NVK:        require existing driver and ICD"
    else
      echo "  NVK:        staged from build/nvk if present (--stage-existing never builds)"
    fi
  elif (( UNIVERSAL_NVK )); then
    echo "  NVK:        Vulkan driver, universal arm64 + x86_64 (scripts/build-nvk.sh --universal)"
  elif (( WITH_NVK )); then
    echo "  NVK:        Vulkan driver (scripts/build-nvk.sh)"
  else
    echo "  NVK:        stage build/nvk/install if present (pass --with-nvk to build from source)"
  fi
  echo "  Core stack: macnv CLI, macnvd, macnv-probe, macnv-stat, macnv-nvcc, libmacnv_wire, libcuda, libcudart, libcublas, libmacnv_metal"
  if (( NO_DEPS )); then
    echo "  Prereqs:    skipped (--no-deps)"
  else
    echo "  Prereqs:"
    echo "    1. Xcode Command Line Tools (clang, make, git)"
    echo "    2. Stock Apple-signed TinyGPU.app (TeamIdentifier=${TINYGPU_TEAM_ID})"
    echo "       Pinned URL: ${TINYGPU_ZIP_URL}"
    echo "       Pinned SHA-256: ${TINYGPU_ZIP_SHA256}"
    echo "       Verify SHA-256 + codesign --verify --deep --strict + ditto into ${TINYGPU_APP}"
    if (( WITH_FIRMWARE )); then
      echo "    3. NVIDIA GSP firmware 570.144 (upstream linux-firmware, SHA-256 verified, never embedded in macnvd)"
      echo "       Destination: ${FIRMWARE_DEST}"
    else
      echo "    3. NVIDIA GSP firmware: skipped (--no-firmware)"
    fi
  fi
  echo "  Stage cmd:  bash scripts/install-prefix.sh ${INSTALL_PREFIX_ARGS[*]}"
  exit 0
fi

# ---------------------------------------------------------------------------
# Prerequisite installation (unless --no-deps)
# ---------------------------------------------------------------------------
_TINYGPU_TMP_DIR=""
cleanup_tinygpu_tmp() {
  if [[ -n "$_TINYGPU_TMP_DIR" ]]; then
    rm -rf "$_TINYGPU_TMP_DIR"
    _TINYGPU_TMP_DIR=""
  fi
}

# Verify a TinyGPU.app bundle is Apple-signed by the pinned TeamIdentifier.
verify_tinygpu_signature() {
  local app="$1"
  /usr/bin/codesign --verify --deep --strict "$app" ||
    die "TinyGPU.app failed codesign --verify --deep --strict"
  if ! /usr/bin/codesign -dv --verbose=2 "$app" 2>&1 | grep -qx "TeamIdentifier=${TINYGPU_TEAM_ID}"; then
    die "TinyGPU.app TeamIdentifier mismatch (expected ${TINYGPU_TEAM_ID}); refusing to use it"
  fi
}

install_tinygpu_app() {
  if [[ -d "$TINYGPU_APP" ]]; then
    echo "    Verifying existing TinyGPU.app signature (TeamIdentifier=${TINYGPU_TEAM_ID})..."
    verify_tinygpu_signature "$TINYGPU_APP"
    echo "    TinyGPU.app already present at $TINYGPU_APP"
    return 0
  fi

  step "Installing unmodified Apple-signed TinyGPU.app"
  _TINYGPU_TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/macnv-tinygpu.XXXXXX")"
  trap cleanup_tinygpu_tmp EXIT
  local zip_path="$_TINYGPU_TMP_DIR/TinyGPU.zip"
  local stage_dir="$_TINYGPU_TMP_DIR/stage"
  mkdir -p "$stage_dir"

  echo "    Downloading pinned TinyGPU.zip (${TINYGPU_PINNED_COMMIT})..."
  /usr/bin/curl -fsSL --connect-timeout 15 --max-time 600 "$TINYGPU_ZIP_URL" -o "$zip_path"
  echo "    Verifying TinyGPU.zip SHA-256..."
  local actual_sha256
  actual_sha256="$(/usr/bin/shasum -a 256 "$zip_path" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
  if [[ "$actual_sha256" != "$TINYGPU_ZIP_SHA256" ]]; then
    die "TinyGPU.zip SHA-256 mismatch (expected ${TINYGPU_ZIP_SHA256}, got ${actual_sha256}); refusing to extract"
  fi
  /usr/bin/ditto -xk "$zip_path" "$stage_dir"
  local staged_app="$stage_dir/TinyGPU.app"
  [[ -d "$staged_app" ]] || die "TinyGPU.zip did not contain TinyGPU.app"

  echo "    Verifying Apple code signature and TeamIdentifier=${TINYGPU_TEAM_ID}..."
  verify_tinygpu_signature "$staged_app"

  local app_parent
  app_parent="$(dirname "$TINYGPU_APP")"
  if [[ -w "$app_parent" ]]; then
    /usr/bin/ditto "$staged_app" "$TINYGPU_APP"
  else
    echo "    Copying TinyGPU.app into $app_parent (sudo required)..."
    sudo /usr/bin/ditto "$staged_app" "$TINYGPU_APP"
  fi

  echo "    Activating TinyGPU DriverKit extension..."
  local rc=0
  "$TINYGPU_APP/Contents/MacOS/TinyGPU" install || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    echo "    TinyGPU DriverKit extension installed and activated"
  elif [[ "$rc" -eq 4 ]]; then
    echo "    TinyGPU DriverKit extension requires user approval (exit code 4: needsApproval)."
    echo "    Enable it in:"
    echo "      System Settings > General > Login Items & Extensions > Driver Extensions > TinyGPU"
    echo "    (Continuing installation; run 'macnv doctor' once approved.)"
  else
    echo "    Warning: TinyGPU install returned exit code $rc (continuing; check with 'macnv doctor')." >&2
  fi
  cleanup_tinygpu_tmp
}

# Fail before installing prerequisites when the NVK build toolchain is missing.
if (( WITH_NVK && ! STAGE_EXISTING )); then
  for _tool in rustc cargo bindgen cbindgen meson ninja pkg-config glslangValidator; do
    command -v "$_tool" >/dev/null 2>&1 ||
      die "missing '$_tool' required to build NVK (install it, or omit --with-nvk and --universal)"
  done
fi

if (( NO_DEPS == 0 )); then
  # 1. Xcode Command Line Tools.
  # `clang --version` rejects the /usr/bin stub shim and unaccepted Xcode licenses.
  if ! command -v make >/dev/null 2>&1 || ! xcode-select -p >/dev/null 2>&1 || ! clang --version >/dev/null 2>&1; then
    step "Xcode Command Line Tools not detected"
    xcode-select --install || true
    rerun="$0"
    for _arg in "${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}"; do
      rerun+=" $(printf '%q' "$_arg")"
    done
    cat <<EOF >&2

Xcode Command Line Tools installation has been triggered.
Wait for the macOS installer dialog to finish (or accept the Xcode license with
'sudo xcodebuild -license'), then re-run:
  $rerun
EOF
    exit 1
  fi

  # 2. Unmodified Apple-signed TinyGPU.app.
  install_tinygpu_app

  # 3. External NVIDIA GSP firmware, SHA-256 verified and never embedded in macnvd.
  if (( WITH_FIRMWARE )); then
    [[ -f "$SCRIPT_DIR/scripts/fetch-firmware.sh" ]] ||
      die "scripts/fetch-firmware.sh not found under $SCRIPT_DIR"
    step "Fetching and verifying NVIDIA GSP firmware into ${FIRMWARE_DEST}"
    MACNV_FW_DEST="$FIRMWARE_DEST" bash "$SCRIPT_DIR/scripts/fetch-firmware.sh"
  fi
fi

# ---------------------------------------------------------------------------
# Build and stage into a relocatable prefix
# ---------------------------------------------------------------------------
[[ -f "$SCRIPT_DIR/scripts/install-prefix.sh" ]] ||
  die "scripts/install-prefix.sh not found under $SCRIPT_DIR"

step "Building and staging macnv into ${PREFIX}"
bash "$SCRIPT_DIR/scripts/install-prefix.sh" "${INSTALL_PREFIX_ARGS[@]}"

if (( REGISTER )) && [[ -x "${PREFIX}/bin/macnv" ]]; then
  step "Registering SDK auto-discovery"
  "${PREFIX}/bin/macnv" sdk register ||
    printf 'install.sh: warning: SDK auto-discovery registration failed (run "%s/bin/macnv sdk register" later)\n' "$PREFIX" >&2
fi

step "macnv installation complete"
if (( NO_SYMLINK )); then
  echo "  CLI binary: ${PREFIX}/bin/macnv"
else
  echo "  CLI symlink: ${BIN_DIR}/macnv -> ${PREFIX}/bin/macnv"
  case ":$PATH:" in
    *":${BIN_DIR}:"*) ;;
    *)
      echo ""
      echo "  Add ${BIN_DIR} to your PATH:"
      echo "    export PATH=\"${BIN_DIR}:\$PATH\""
      ;;
  esac
fi
echo ""
echo "Next steps:"
echo "  macnv doctor            # Verify SIP, TinyGPU.app, GPU, GSP firmware, and macnvd"
echo "  macnv daemon            # Start macnvd in the foreground"
echo "  macnv service install   # Install a launchd LaunchAgent for login startup"
echo "  macnv sdk env           # Print exports for building against the SDK"
