#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Offline checks of the NVK Metal WSI hook (patches/mesa/0004). Needs a built
# NVK ICD (scripts/build-nvk.sh) and build/test_macnv_nvk_offline; no GPU,
# daemon or display is used.
#   1. libvulkan_nouveau.dylib has no hard link to the presenter, Metal or AppKit.
#   2. With macnvd stopped the ICD reports zero physical devices, fast.
#   3. The ICD advertises VK_KHR_surface, VK_EXT_metal_surface and
#      VK_MVK_macos_surface without loading the presenter.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)

LIB="${1:-$ROOT/build/nvk/install/lib/libvulkan_nouveau.dylib}"
ICD="$(dirname "$LIB")/../share/vulkan/icd.d/nouveau_icd.json"
OFFLINE="$ROOT/build/test_macnv_nvk_offline"

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

[[ -f "$LIB" ]] || fail "missing $LIB (run scripts/build-nvk.sh)"
[[ -x "$OFFLINE" ]] || fail "missing $OFFLINE (run make build/test_macnv_nvk_offline)"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/macnv-nvk-wsi.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# Includes the otool -L checks for the presenter, Metal and AppKit.
"$ROOT/scripts/verify-nvk.sh" "$LIB"
[[ -f "$ICD" ]] || fail "missing $ICD"

# Probe the ICD directly and through the loader using a nonexistent socket.
start="$(date +%s)"
VK_DRIVER_FILES="$ICD" VK_ICD_FILENAMES="$ICD" MACNV_SOCKET="$TMP/macnvd-stopped.sock" \
  "$OFFLINE" "$LIB" >"$TMP/offline.log" 2>&1 ||
  { cat "$TMP/offline.log" >&2; fail "test_macnv_nvk_offline failed"; }
elapsed=$(($(date +%s) - start))
grep -q ', 0 devices' "$TMP/offline.log" ||
  { cat "$TMP/offline.log" >&2; fail "ICD did not report 0 physical devices"; }
((elapsed < 30)) || fail "offline enumeration took ${elapsed}s"
echo "ok: 0 physical devices with macnvd stopped (${elapsed}s)"

echo "ok: Metal surface extensions advertised; presenter unmapped during enumeration"

echo "PASS: nvk wsi metal offline"
