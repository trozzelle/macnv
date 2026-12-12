#!/usr/bin/env bash
# scripts/fetch-firmware.sh — Fetch and SHA-256 verify NVIDIA GSP 570.144 firmware.
set -euo pipefail

DEST="${MACNV_FW_DEST:-${XDG_DATA_HOME:-$HOME/.local/share}/macnv/firmware}"
BASE="https://gitlab.com/kernel-firmware/linux-firmware/-/raw/0a6871b19abf5d6e024b5d208b101ae53e7fa0de"
TINYGRAD_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/tinygrad/downloads/fw"

sha_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

ENTRIES=(
  "gb202:fmc-570.144.bin:cb59a35c1d4bd1274d7267fd10243c29f843ff41c851b9cbd59f5af2ddd7fece"
  "gb202:bootloader-570.144.bin:d40b48e431d1707dc77af3605db358ed7a32ebfc2830eb74de2eddb4d3025071"
  "ga102:gsp-570.144.bin:a8c3ebeed280323aedb51c061f321e73379cce7a9ae643a33dd03915df027f7f"
  "ga102:booter_load-570.144.bin:4497e3eff7e95c774b8a569d17b27c08c9650158d10b229d2be81cdcad9a085b"
  "ga102:booter_unload-570.144.bin:8e63db5b78d7d3e349f20a2d11099c3d7109081393cb09ffc0a28133324ae009"
  "ga102:bootloader-570.144.bin:82428f532240727e95bb3083fbaaba9b2cc7b937314323f2d546ce7245f27fad"
  "ad102:booter_load-570.144.bin:8b293e19b637c5e22c87a2428d1c71bb13e0904e8a88ac6b3c6c1f2679c6e37a"
  "ad102:booter_unload-570.144.bin:975b85a14ded8e430d30f000c3c1afdd55c15dee04f35ff9dfd876acd7e67186"
  "ad102:bootloader-570.144.bin:65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8"
  "ad102:scrubber-570.144.bin:c397358e5c4258dab070966589c7b172eb00771fd15d0bb74b8e22f327c1909b"
)

for entry in "${ENTRIES[@]}"; do
  IFS=':' read -r chip name want <<< "$entry"
  out="$DEST/nvidia/$chip/gsp/$name"
  mkdir -p "$(dirname "$out")"

  if [[ -f "$out" ]] && [[ "$(sha_of "$out")" == "$want" ]]; then
    echo "have $chip/$name"
    continue
  fi

  found=""
  if [[ -n "${MACNV_FW_CACHE_DIR:-}" && -f "$MACNV_FW_CACHE_DIR/nvidia/$chip/gsp/$name" ]]; then
    cand="$MACNV_FW_CACHE_DIR/nvidia/$chip/gsp/$name"
    if [[ "$(sha_of "$cand")" == "$want" ]]; then
      found="$cand"
    fi
  fi
  if [[ -z "$found" && -d "$TINYGRAD_CACHE" ]]; then
    for f in "$TINYGRAD_CACHE"/*; do
      [[ -f "$f" ]] || continue
      if [[ "$(sha_of "$f")" == "$want" ]]; then
        found="$f"
        break
      fi
    done
  fi

  if [[ -n "$found" ]]; then
    echo "copying $chip/$name from local cache"
    cp "$found" "$out.part"
  else
    echo "fetching $chip/$name"
    curl -fL --retry 3 --connect-timeout 15 --max-time 600 -o "$out.part" "$BASE/nvidia/$chip/gsp/$name"
  fi

  got="$(sha_of "$out.part")"
  if [[ "$got" != "$want" ]]; then
    rm -f "$out.part"
    echo "error: SHA-256 mismatch for $chip/$name (got $got, expected $want)" >&2
    exit 1
  fi
  mv "$out.part" "$out"
  echo "verified $chip/$name ($got)"
done

echo "macnv firmware ready at $DEST"
