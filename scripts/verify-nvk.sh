#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

require_universal=0
while (($#)); do
  case "$1" in
    --require-universal) require_universal=1; shift ;;
    -h|--help)
      echo "usage: verify-nvk.sh [--require-universal] path/to/libvulkan_nouveau.dylib"
      exit 0
      ;;
    --) shift; break ;;
    -*) echo "NVK: unknown option: $1" >&2; exit 2 ;;
    *) break ;;
  esac
done

lib=${1:?usage: verify-nvk.sh [--require-universal] path/to/libvulkan_nouveau.dylib}
fail() { echo "NVK: $*" >&2; exit 1; }

archs=$(lipo -archs "$lib" 2>/dev/null || true)
[[ -n "$archs" ]] || fail "lipo -archs failed for $lib"

if ((require_universal)); then
  [[ " $archs " == *" arm64 "* && " $archs " == *" x86_64 "* ]] || \
    fail "expected universal arm64 + x86_64 slices, got: $archs"
fi

minos_summary=""
for arch in $archs; do
  [[ $(otool -arch "$arch" -D "$lib" | tail -n +2) == '@rpath/libvulkan_nouveau.dylib' ]] || \
    fail "invalid install name ($arch)"
  commands=$(otool -arch "$arch" -l "$lib")
  paths=$(awk '$1=="cmd" {r=$2=="LC_RPATH"} r && $1=="path" {print $2}' <<<"$commands")
  [[ $paths == '@loader_path' ]] || fail "invalid LC_RPATH list ($arch): $paths"
  minos=$(awk '$1=="minos" {print $2}' <<<"$commands")
  awk -F. 'NF && ($1+0<15 || ($1==15 && $2+0==0 && $3+0==0)) {ok++} END {exit !(NR==1 && ok==1)}' <<<"$minos" || \
    fail "invalid deployment target ($arch): $minos"
  minos_summary="${minos_summary:+${minos_summary}, }${arch}:${minos}"
  # Keep presenter and window-system dependencies out of the headless ICD.
  otool -arch "$arch" -L "$lib" | awk -v arch="$arch" '
    NR==1 {next}
    $1=="@rpath/libmacnv_wire.dylib" {wire++; next}
    $1=="@rpath/libvulkan_nouveau.dylib" {next}
    $1 ~ /libmacnv_wsi_metal\.dylib$/ {print "Hard link to the lazily loaded presenter (" arch "): " $1 > "/dev/stderr"; bad=1; next}
    $1 ~ /\/(Metal|AppKit|CoreGraphics)\.framework\// {print "Unexpected framework link (" arch "): " $1 > "/dev/stderr"; bad=1; next}
    $1 ~ /^\/(System\/Library|usr\/lib)\// {next}
    {print "Unexpected dependency (" arch "): " $1 > "/dev/stderr"; bad=1}
    END {exit (bad || wire != 1)}' || fail "expected only libmacnv_wire and macOS system libraries ($arch)"
done

codesign --verify --strict "$lib"
echo "NVK: @rpath/libvulkan_nouveau.dylib, archs [$archs], LC_RPATH @loader_path, minos [$minos_summary], relocatable"
