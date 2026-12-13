#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Shared by the NVK builder and SDK installer.

is_universal() {
    local archs
    archs=" $(lipo -archs "$1" 2>/dev/null) " || return 1
    [[ $archs == *' arm64 '* && $archs == *' x86_64 '* ]]
}

stage_universal_client() {
    local arm=$1 x86=$2 dest=$3
    if [[ $arm == "$x86" ]]; then
        # Installed SDKs already contain both slices. Preserve the original signature.
        install -m 0755 "$arm" "$dest"
    else
        lipo -create "$arm" "$x86" -output "$dest"
        chmod 0755 "$dest"
        codesign --force --sign - "$dest"
    fi
    if ! is_universal "$dest"; then
        echo "$dest is not universal (arm64 + x86_64)" >&2
        return 1
    fi
}
