#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Offline checks of the NVK Metal WSI hook (patches/mesa/0004). Needs a built
# NVK ICD (scripts/build-nvk.sh) and build/test_macnv_nvk_offline; no GPU,
# daemon or display is used.
#   1. libvulkan_nouveau.dylib has no hard link to libmacnv_wsi_metal.dylib or
#      Metal.framework (the presenter is dlopen'ed on first swapchain only).
#   2. With macnvd stopped the ICD reports zero physical devices, fast.
#   3. The ICD advertises VK_KHR_surface, VK_EXT_metal_surface and
#      VK_MVK_macos_surface without loading the presenter.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

LIB="${1:-$ROOT/build/nvk/install/lib/libvulkan_nouveau.dylib}"
ICD="$ROOT/build/nvk/install/share/vulkan/icd.d/nouveau_icd.json"
OFFLINE="$ROOT/build/test_macnv_nvk_offline"

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

[[ -f "$LIB" ]] || fail "missing $LIB (run scripts/build-nvk.sh)"
[[ -x "$OFFLINE" ]] || fail "missing $OFFLINE (run make build/test_macnv_nvk_offline)"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/macnv-nvk-wsi.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# 1. No hard link to the lazily loaded presenter or to Metal.framework.
deps="$(otool -L "$LIB" | sed -n '2,$p' | sed -E 's/^[[:space:]]+//; s/ \(compatibility version .*$//')"
if grep -q 'libmacnv_wsi_metal' <<<"$deps"; then
  fail "$LIB hard-links libmacnv_wsi_metal.dylib"
fi
if grep -q 'Metal\.framework' <<<"$deps"; then
  fail "$LIB hard-links Metal.framework"
fi
echo "ok: no hard link to libmacnv_wsi_metal.dylib or Metal.framework"

# 2. Zero physical devices, fast, with macnvd stopped (the socket never exists).
start="$(date +%s)"
VK_DRIVER_FILES="$ICD" VK_ICD_FILENAMES="$ICD" MACNV_SOCKET="$TMP/macnvd-stopped.sock" \
  "$OFFLINE" "$LIB" >"$TMP/offline.log" 2>&1 ||
  { cat "$TMP/offline.log" >&2; fail "test_macnv_nvk_offline failed"; }
elapsed=$(($(date +%s) - start))
grep -q ', 0 devices' "$TMP/offline.log" ||
  { cat "$TMP/offline.log" >&2; fail "ICD did not report 0 physical devices"; }
((elapsed < 30)) || fail "offline enumeration took ${elapsed}s"
echo "ok: 0 physical devices with macnvd stopped (${elapsed}s)"

# 3. Instance extensions, straight from the ICD.
cat >"$TMP/exts.c" <<'EOF'
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

int main(int argc, char **argv)
{
	if (argc < 3)
		return 2;
	void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (!handle) {
		fprintf(stderr, "%s\n", dlerror());
		return 2;
	}
	PFN_vkGetInstanceProcAddr gipa =
		(PFN_vkGetInstanceProcAddr)dlsym(handle, "vk_icdGetInstanceProcAddr");
	if (!gipa)
		return 2;
	PFN_vkEnumerateInstanceExtensionProperties enumerate =
		(PFN_vkEnumerateInstanceExtensionProperties)gipa(
			NULL, "vkEnumerateInstanceExtensionProperties");
	uint32_t count = 0;
	if (!enumerate || enumerate(NULL, &count, NULL) != VK_SUCCESS || !count)
		return 2;
	VkExtensionProperties *props = calloc(count, sizeof(*props));
	if (!props || enumerate(NULL, &count, props) != VK_SUCCESS)
		return 2;
	int missing = 0;
	for (int i = 2; i < argc; i++) {
		int found = 0;
		for (uint32_t j = 0; j < count; j++)
			found |= strcmp(props[j].extensionName, argv[i]) == 0;
		if (!found) {
			fprintf(stderr, "missing instance extension %s\n", argv[i]);
			missing = 1;
		}
	}
	free(props);
	return missing;
}
EOF
read -r -a vk_cflags <<<"$(pkg-config --cflags vulkan)"
cc -std=c11 -Wall -Wextra -Werror -mmacosx-version-min=15.0 "${vk_cflags[@]}" \
  "$TMP/exts.c" -o "$TMP/exts" || fail "could not build the extension probe"
"$TMP/exts" "$LIB" VK_KHR_surface VK_EXT_metal_surface VK_MVK_macos_surface ||
  fail "ICD does not advertise the Metal surface extensions"
echo "ok: VK_KHR_surface, VK_EXT_metal_surface, VK_MVK_macos_surface advertised"

echo "PASS: nvk wsi metal offline"
