#!/bin/sh
#
# macnv binary release installer for Apple Silicon macOS (macOS 15.0+, SIP enabled).
#
# Usage:
#   curl -fsSL https://github.com/trozzelle/macnv/releases/latest/download/install.sh | sh
#   curl -fsSL https://github.com/trozzelle/macnv/releases/latest/download/install.sh | sh -s -- --prefix /opt/macnv
#
# Environment overrides:
#   MACNV_HOME              Installation prefix (default: ~/.local/macnv)
#   MACNV_VERSION           Release version to install (default: latest release)
#   MACNV_REPO              GitHub owner/repo (default: trozzelle/macnv)
#   MACNV_RELEASE_BASE_URL  Override download base URL (for mirrors or offline tests)

if [ -n "${ZSH_VERSION:-}" ]; then
  emulate sh
fi
set -eu

DEFAULT_REPO="@GITHUB_REPO@"
DEFAULT_VERSION="@VERSION@"

case "$DEFAULT_REPO" in
  ""|*@*) DEFAULT_REPO="trozzelle/macnv" ;;
esac
case "$DEFAULT_VERSION" in
  *@*) DEFAULT_VERSION="" ;;
esac

MACNV_REPO="${MACNV_REPO:-$DEFAULT_REPO}"
VERSION="${MACNV_VERSION:-$DEFAULT_VERSION}"
PREFIX="${MACNV_HOME:-$HOME/.local/macnv}"
BIN_DIR="${HOME}/.local/bin"
NO_SYMLINK=0
DRY_RUN=0
REGISTER=1

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'macnv-install: error: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Usage: install.sh [options]

Install prebuilt macnv release binaries for Apple Silicon macOS (macOS 15.0+).

Options:
  --version VER     Release version to install (e.g. 0.1.0; default: latest)
  --prefix PATH     Installation prefix (default: \$MACNV_HOME or ~/.local/macnv)
  --bin-dir PATH    Directory for 'macnv' symlink (default: ~/.local/bin)
  --no-symlink      Do not create <bin-dir>/macnv symlink
  --no-register     Skip post-install 'macnv sdk register' (~/.config/macnv/sdk.json)
  --dry-run         Print planned installation actions without modifying the system
  -h, --help        Show this help
EOF
}

require_arg() {
  if [ "$2" -lt 2 ]; then
    die "$1 requires a value"
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)    require_arg "$1" "$#"; VERSION="$2"; shift 2 ;;
    --prefix)     require_arg "$1" "$#"; PREFIX="$2"; shift 2 ;;
    --bin-dir)    require_arg "$1" "$#"; BIN_DIR="$2"; shift 2 ;;
    --no-symlink) NO_SYMLINK=1; shift ;;
    --no-register) REGISTER=0; shift ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            die "unknown option: $1" ;;
  esac
done

# Collapse a run of leading slashes to one ('//usr' names '/usr').
collapse_leading_slashes() {
  case "$1" in
    //*) printf '/%s\n' "${1#"${1%%[!/]*}"}" ;;
    *)   printf '%s\n' "$1" ;;
  esac
}
# Print the physical path of an existing directory. 'pwd -P' keeps a leading '//' (a path
# reached through a symlink to '/' resolves to '//usr'), so leading slashes are collapsed.
physical_dir() {
  _pd="$(CDPATH='' cd -P -- "$1" && pwd -P)" || return 1
  collapse_leading_slashes "$_pd"
}
# ASCII lowercase, for the case-insensitive spelling match.
lowercase() { printf '%s\n' "$1" | LC_ALL=C tr '[:upper:]' '[:lower:]'; }
# True when $1 and $2 both exist and are one file (same device and inode). Older shellcheck
# releases flag '-ef' under sh (SC3013), even though POSIX.1-2024 and every macOS /bin/sh support it.
same_file() {
  # shellcheck disable=SC3013
  [ "$1" -ef "$2" ]
}

# Resolve an absolute path to its physical form: drop '.' segments, resolve every existing
# directory component (symlinks included) with 'pwd -P', and apply '..' to the resolved path so
# the result names the directory the installer would actually touch. Components that do not
# exist yet are kept literally.
canonical_path() {
  _cp_out=""
  _cp_ifs="$IFS"
  IFS=/
  set -f
  for _cp_seg in $1; do
    case "$_cp_seg" in
      ""|".") continue ;;
      "..") _cp_out="${_cp_out%/*}"; continue ;;
    esac
    _cp_next="${_cp_out%/}/${_cp_seg}"
    if [ -d "$_cp_next" ]; then
      _cp_next="$(physical_dir "$_cp_next")" || die "cannot resolve '$_cp_next'"
    elif [ -e "$_cp_next" ] || [ -L "$_cp_next" ]; then
      die "'$_cp_next' is not a directory"
    fi
    _cp_out="$_cp_next"
  done
  set +f
  IFS="$_cp_ifs"
  printf '%s\n' "${_cp_out:-/}"
}

# Normalize and validate PREFIX and BIN_DIR (resolve relative paths to absolute).
while [ "$PREFIX" != "/" ] && [ "${PREFIX%/}" != "$PREFIX" ]; do
  PREFIX="${PREFIX%/}"
done
case "$PREFIX" in
  ""|"/"|"."|"..") die "invalid --prefix: '$PREFIX'" ;;
  /*) ;;
  *)  PREFIX="$(pwd -P)/${PREFIX}" ;;
esac
case "$(basename "$PREFIX")" in
  ""|"."|"..") die "invalid --prefix: '$PREFIX'" ;;
esac
# The prefix itself is replaced (a symlink prefix is replaced, never followed), so only its
# parent is resolved. A symlink prefix that names a protected directory is still refused below.
PREFIX_PARENT="$(canonical_path "$(dirname "$PREFIX")")" || exit 1
PREFIX="${PREFIX_PARENT%/}/$(basename "$PREFIX")"

# The installer replaces PREFIX wholesale, so it must never be a home, system, or shared
# directory, and an existing non-empty PREFIX must already be a macnv installation.
SYSTEM_DIRS="/ /Users /usr /usr/local /opt /opt/homebrew /tmp /private /private/tmp /var \
/private/var /Applications /Library /System /Volumes /bin /sbin /etc /private/etc /dev"
HOME_SUBDIRS="/.local /.local/bin /.local/share /.local/state /.config /.cache /Desktop \
/Documents /Downloads /Library /Applications"
SYSTEM_DIRS_LC="$(lowercase "$SYSTEM_DIRS")"
HOME_SUBDIRS_LC="$(lowercase "$HOME_SUBDIRS")"
_home_norm="$(collapse_leading_slashes "${HOME:-}")"
while [ "$_home_norm" != "/" ] && [ "${_home_norm%/}" != "$_home_norm" ]; do
  _home_norm="${_home_norm%/}"
done
_home_phys=""
if [ -n "$_home_norm" ] && [ -d "$_home_norm" ]; then
  _home_phys="$(physical_dir "$_home_norm" 2>/dev/null)" || _home_phys=""
fi
# Name the protected directory $2 that PREFIX matched ($1 says what kind it is).
refuse_protected() {
  _named=""
  [ "$PREFIX" = "$2" ] || _named="'$PREFIX' names it; "
  die "refusing to install into $1'$2' (${_named}choose a dedicated prefix such as ~/.local/macnv)"
}
# Refuse system directories and protected HOME directories (under HOME's logical and physical
# spellings alike). A path matches by spelling, ASCII case-insensitively as on the default APFS
# volume, or by file identity: '-ef' compares device and inode, so it also catches Unicode
# normalization variants and a symlink to a protected directory. A dangling symlink matches
# nothing and is replaced.
check_protected_prefix() {
  _prefix_lc="$(lowercase "$PREFIX")"
  case "$_prefix_lc" in
    /system/*|/bin/*|/sbin/*|/usr/bin/*|/usr/sbin/*|/usr/lib/*|/etc/*|/private/etc/*|/dev/*)
      die "refusing to install into system directory '$PREFIX'" ;;
  esac
  for _protected in $SYSTEM_DIRS_LC; do
    if [ "$_prefix_lc" = "$_protected" ]; then
      refuse_protected "system directory " "$PREFIX"
    fi
  done
  for _protected in $SYSTEM_DIRS; do
    if same_file "$PREFIX" "$_protected"; then
      refuse_protected "system directory " "$_protected"
    fi
  done
  for _home in "$_home_norm" "$_home_phys"; do
    [ -n "$_home" ] || continue
    _home_lc="$(lowercase "${_home%/}")"
    for _sfx in "" $HOME_SUBDIRS_LC; do
      if [ "$_prefix_lc" = "${_home_lc}${_sfx}" ]; then
        refuse_protected "" "$PREFIX"
      fi
    done
  done
  [ -n "$_home_norm" ] || return 0
  for _sfx in "" $HOME_SUBDIRS; do
    _protected="${_home_norm%/}${_sfx}"
    if same_file "$PREFIX" "$_protected"; then
      refuse_protected "" "$_protected"
    fi
  done
}
check_protected_prefix

# A source checkout is never an install prefix (a 'macnv sdk env' from a build tree may have
# pointed MACNV_HOME at one).
is_source_checkout() {
  [ -e "$1/.git" ] || [ -L "$1/.git" ] || { [ -e "$1/Makefile" ] && [ -e "$1/src/macnvd.c" ]; }
}
is_macnv_prefix() {
  ! is_source_checkout "$1" &&
    { [ -f "$1/share/macnv/VERSION" ] || [ -f "$1/libexec/macnv/macnvd" ]; }
}
# Refuse to replace an existing, non-empty directory unless it is a macnv installation.
check_existing_prefix() {
  if [ -L "$PREFIX" ] && [ ! -e "$PREFIX" ]; then
    return 0
  fi
  [ -e "$PREFIX" ] || return 0
  if [ ! -d "$PREFIX" ]; then
    die "--prefix '$PREFIX' exists and is not a directory; refusing to replace it"
  fi
  # A directory that cannot be listed is never assumed empty.
  if [ ! -r "$PREFIX" ] || [ ! -x "$PREFIX" ]; then
    die "cannot read existing directory '$PREFIX'; refusing to replace it (check its permissions)"
  fi
  _entries="$(ls -A "$PREFIX")" ||
    die "cannot list existing directory '$PREFIX'; refusing to replace it"
  if [ -z "$_entries" ]; then
    return 0
  fi
  if is_source_checkout "$PREFIX"; then
    die "'$PREFIX' is a source checkout, not a macnv installation; refusing to replace it (unset MACNV_HOME or pass --prefix ~/.local/macnv)"
  fi
  if ! is_macnv_prefix "$PREFIX"; then
    die "'$PREFIX' is not empty and is not a macnv installation (no share/macnv/VERSION or libexec/macnv/macnvd); refusing to replace it"
  fi
}
check_existing_prefix

while [ "$BIN_DIR" != "/" ] && [ "${BIN_DIR%/}" != "$BIN_DIR" ]; do
  BIN_DIR="${BIN_DIR%/}"
done
case "$BIN_DIR" in
  "") die "invalid --bin-dir" ;;
  /*) ;;
  *)  BIN_DIR="$(pwd)/${BIN_DIR}" ;;
esac
# Validate MACNV_REPO (owner/repo, no path traversal).
if ! printf '%s\n' "$MACNV_REPO" | grep -Eq '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$'; then
  die "invalid MACNV_REPO '$MACNV_REPO' (expected owner/repo)"
fi
_repo_owner="${MACNV_REPO%%/*}"
_repo_name="${MACNV_REPO#*/}"
case "$_repo_owner" in "."|"..") die "invalid MACNV_REPO '$MACNV_REPO'" ;; esac
case "$_repo_name"  in "."|"..") die "invalid MACNV_REPO '$MACNV_REPO'" ;; esac

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [ "$DRY_RUN" -eq 0 ]; then
  if [ "$HOST_OS" != "Darwin" ] || [ "$HOST_ARCH" != "arm64" ]; then
    die "macnv requires Apple Silicon macOS (Darwin arm64); detected ${HOST_OS} ${HOST_ARCH}"
  fi
  MACOS_VER="$(/usr/bin/sw_vers -productVersion 2>/dev/null || echo "")"
  MACOS_MAJOR="${MACOS_VER%%.*}"
  case "$MACOS_MAJOR" in
    ""|*[!0-9]*) die "could not determine macOS version (got '${MACOS_VER}')" ;;
  esac
  if [ "$MACOS_MAJOR" -lt 15 ]; then
    die "macnv requires macOS 15.0 or newer; detected macOS ${MACOS_VER}"
  fi
fi

# Resolve latest release version if not pinned or explicitly requested.
if [ -z "$VERSION" ]; then
  if [ -n "${MACNV_RELEASE_BASE_URL:-}" ]; then
    die "specify --version when using MACNV_RELEASE_BASE_URL without a pinned version"
  fi
  if [ "$DRY_RUN" -eq 1 ]; then
    VERSION="latest"
  else
    _latest_url="$(/usr/bin/curl -fsSLI --connect-timeout 15 --max-time 60 -o /dev/null -w '%{url_effective}' "https://github.com/${MACNV_REPO}/releases/latest")" ||
      die "failed to resolve latest release for ${MACNV_REPO}"
    _latest_tag="${_latest_url##*/}"
    case "$_latest_url" in
      */releases/tag/*) VERSION="${_latest_tag#v}" ;;
      *) die "could not parse latest release tag from '${_latest_url}'" ;;
    esac
  fi
fi

VERSION="${VERSION#v}"
if [ "$VERSION" != "latest" ]; then
  if ! printf '%s\n' "$VERSION" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$'; then
    die "invalid version '${VERSION}' (expected SemVer X.Y.Z)"
  fi
fi

ARCHIVE_NAME="macnv-${VERSION}-macos-arm64.tar.gz"
if [ -n "${MACNV_RELEASE_BASE_URL:-}" ]; then
  BASE_URL="${MACNV_RELEASE_BASE_URL%/}"
else
  BASE_URL="https://github.com/${MACNV_REPO}/releases/download/v${VERSION}"
fi
ARCHIVE_URL="${BASE_URL}/${ARCHIVE_NAME}"
SUMS_URL="${BASE_URL}/SHA256SUMS"

if [ "$DRY_RUN" -eq 1 ]; then
  step "macnv release installer dry-run plan"
  printf '  Host:       %s %s\n' "$HOST_OS" "$HOST_ARCH"
  printf '  Repository: %s\n' "$MACNV_REPO"
  printf '  Version:    %s\n' "$VERSION"
  printf '  Archive:    %s\n' "$ARCHIVE_URL"
  printf '  Checksums:  %s\n' "$SUMS_URL"
  printf '  Prefix:     %s\n' "$PREFIX"
  if [ "$NO_SYMLINK" -eq 1 ]; then
    printf '  Symlink:    disabled (--no-symlink)\n'
  else
    printf '  Symlink:    %s/macnv -> %s/bin/macnv\n' "$BIN_DIR" "$PREFIX"
  fi
  if [ "$REGISTER" -eq 1 ]; then
    printf '  Discovery:  ~/.config/macnv/sdk.json (macnv sdk register)\n'
  else
    printf '  Discovery:  skipped (--no-register)\n'
  fi
  exit 0
fi

# User state that lives inside the prefix but never ships in the release archive: recipe apps
# ('macnv app install') and the CUDA header sysroot ('macnv runtime install cuda-headers').
# An upgrade carries these from the old prefix into the new one.
PRESERVED_PATHS="apps share/macnv/cuda-sysroot"

WORK_DIR=""
STAGE_DIR=""
BACKUP_DIR=""
CARRIED=""
# Move carried user state from the stage back into the backup so a rollback restores it.
return_carried() {
  _rc=0
  for _rel in $CARRIED; do
    if [ -e "${STAGE_DIR}/${_rel}" ] || [ -L "${STAGE_DIR}/${_rel}" ]; then
      mv "${STAGE_DIR}/${_rel}" "${BACKUP_DIR}/${_rel}" || _rc=1
    fi
  done
  CARRIED=""
  return "$_rc"
}
cleanup() {
  trap '' INT TERM HUP
  if [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi
  if [ -n "$CARRIED" ] && [ -n "$STAGE_DIR" ] && ! return_carried; then
    printf 'macnv-install: error: could not restore user files; they remain in %s\n' "$STAGE_DIR" >&2
    STAGE_DIR=""
  fi
  if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
    rm -rf "$STAGE_DIR"
  fi
  if [ -n "$BACKUP_DIR" ] && { [ -e "$BACKUP_DIR" ] || [ -L "$BACKUP_DIR" ]; }; then
    if [ ! -e "$PREFIX" ] && [ ! -L "$PREFIX" ]; then
      mv "$BACKUP_DIR" "$PREFIX" 2>/dev/null || true
    else
      rm -rf "$BACKUP_DIR" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/macnv-install.XXXXXX")"
ARCHIVE_PATH="${WORK_DIR}/${ARCHIVE_NAME}"
SUMS_PATH="${WORK_DIR}/SHA256SUMS"

step "Downloading macnv ${VERSION} (macOS arm64)"
/usr/bin/curl -fsSL --connect-timeout 15 --max-time 600 "$ARCHIVE_URL" -o "$ARCHIVE_PATH" ||
  die "failed to download ${ARCHIVE_URL}"
/usr/bin/curl -fsSL --connect-timeout 15 --max-time 120 "$SUMS_URL" -o "$SUMS_PATH" ||
  die "failed to download ${SUMS_URL}"

step "Verifying SHA-256 checksum"
EXPECTED_SHA="$(awk -v f="$ARCHIVE_NAME" '$2 == f || $2 == "*" f { print tolower($1); exit }' "$SUMS_PATH")"
if ! printf '%s\n' "$EXPECTED_SHA" | grep -Eq '^[0-9a-f]{64}$'; then
  die "SHA256SUMS did not contain a valid SHA-256 entry for ${ARCHIVE_NAME}"
fi
ACTUAL_SHA="$(/usr/bin/shasum -a 256 "$ARCHIVE_PATH" | awk '{ print tolower($1) }')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  printf 'macnv-install: error: SHA-256 mismatch for %s\n' "$ARCHIVE_NAME" >&2
  printf '  expected: %s\n' "$EXPECTED_SHA" >&2
  printf '  actual:   %s\n' "$ACTUAL_SHA" >&2
  exit 1
fi
printf '  verified: %s\n' "$ACTUAL_SHA"

step "Installing into ${PREFIX}"
PREFIX_PARENT="$(dirname "$PREFIX")"
mkdir -p "$PREFIX_PARENT"
PREFIX_PARENT="$(physical_dir "$PREFIX_PARENT")"
PREFIX="${PREFIX_PARENT%/}/$(basename "$PREFIX")"
# Re-check against the physical parent (PREFIX may now name a different path) before anything
# is written next to it.
check_protected_prefix
check_existing_prefix
STAGE_DIR="${PREFIX}.tmp.$$"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

/usr/bin/tar -xzf "$ARCHIVE_PATH" --strip-components=1 -C "$STAGE_DIR" ||
  die "failed to extract ${ARCHIVE_NAME}"
if [ ! -x "${STAGE_DIR}/bin/macnv" ]; then
  die "extracted archive is missing executable bin/macnv"
fi
if ! is_macnv_prefix "$STAGE_DIR"; then
  die "extracted archive is missing share/macnv/VERSION and libexec/macnv/macnvd"
fi
for _rel in $PRESERVED_PATHS; do
  if [ -e "${STAGE_DIR}/${_rel}" ] || [ -L "${STAGE_DIR}/${_rel}" ]; then
    die "extracted archive unexpectedly contains ${_rel}"
  fi
done

WAS_UPGRADE=0
if [ -e "$PREFIX" ] || [ -L "$PREFIX" ]; then
  if is_macnv_prefix "$PREFIX"; then
    WAS_UPGRADE=1
  fi
  BACKUP_DIR="${PREFIX}.bak.$$"
  rm -rf "$BACKUP_DIR"
  mv "$PREFIX" "$BACKUP_DIR"
fi
# Carry user state into the new tree; any failure rolls back to the untouched old prefix.
if [ -n "$BACKUP_DIR" ] && [ -d "$BACKUP_DIR" ]; then
  for _rel in $PRESERVED_PATHS; do
    if [ -e "${BACKUP_DIR}/${_rel}" ] || [ -L "${BACKUP_DIR}/${_rel}" ]; then
      mkdir -p "$(dirname "${STAGE_DIR}/${_rel}")" ||
        die "failed to prepare ${_rel} in the new installation; keeping the previous installation"
      CARRIED="${CARRIED} ${_rel}"
      mv "${BACKUP_DIR}/${_rel}" "${STAGE_DIR}/${_rel}" ||
        die "failed to carry ${_rel} into the new installation; keeping the previous installation"
    fi
  done
fi
mv "$STAGE_DIR" "$PREFIX"
CARRIED=""
STAGE_DIR=""
if [ -n "$BACKUP_DIR" ] && { [ -e "$BACKUP_DIR" ] || [ -L "$BACKUP_DIR" ]; }; then
  rm -rf "$BACKUP_DIR"
  BACKUP_DIR=""
fi

if [ "$NO_SYMLINK" -eq 0 ]; then
  mkdir -p "$BIN_DIR"
  BIN_DIR="$(cd "$BIN_DIR" && pwd)"
  ln -sfn "${PREFIX}/bin/macnv" "${BIN_DIR}/macnv"
fi
if [ "$REGISTER" -eq 1 ] && [ -x "${PREFIX}/bin/macnv" ]; then
  "${PREFIX}/bin/macnv" sdk register ||
    printf 'macnv-install: warning: SDK auto-discovery registration failed (run "%s/bin/macnv sdk register" later)\n' "$PREFIX" >&2
fi
INSTALLED_VER="$("${PREFIX}/bin/macnv" --version 2>/dev/null || echo "macnv ${VERSION}")"

step "macnv installed"
printf '  Version: %s\n' "$INSTALLED_VER"
if [ "$NO_SYMLINK" -eq 0 ]; then
  printf '  Command: %s/macnv\n' "$BIN_DIR"
  case ":${PATH:-}:" in
    *":${BIN_DIR}:"*) ;;
    *)
      printf '\nAdd %s to your PATH (for zsh):\n' "$BIN_DIR"
      # shellcheck disable=SC2016
      printf '  echo '\''export PATH="%s:$PATH"'\'' >> ~/.zshrc && export PATH="%s:$PATH"\n' "$BIN_DIR" "$BIN_DIR"
      ;;
  esac
else
  printf '  Binary:  %s/bin/macnv\n' "$PREFIX"
fi

if [ "$WAS_UPGRADE" -eq 1 ]; then
  cat <<'EOF'

Upgraded an existing macnv installation. Restart the background daemon so it
matches the new CLI and Vulkan/CUDA libraries:
  macnv service restart
EOF
fi

cat <<'EOF'

Next steps (SIP stays enabled):
  macnv setup                     # Guided setup: TinyGPU.app, DriverKit approval, GSP firmware, GPU check, daemon
  macnv status                    # Live GPU telemetry
  macnv sdk env                   # Print exports for building against the SDK
EOF
