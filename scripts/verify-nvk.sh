#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
lib=${1:?usage: verify-nvk.sh path/to/libvulkan_nouveau.dylib}
fail() { echo "NVK: $*" >&2; exit 1; }
[[ $(otool -D "$lib" | tail -n +2) == '@rpath/libvulkan_nouveau.dylib' ]] || fail 'invalid install name'
commands=$(otool -l "$lib")
paths=$(awk '$1=="cmd" {r=$2=="LC_RPATH"} r && $1=="path" {print $2}' <<<"$commands")
[[ $paths == '@loader_path' ]] || fail "invalid LC_RPATH list: $paths"
minos=$(awk '$1=="minos" {print $2}' <<<"$commands")
awk -F. 'NF && ($1+0<15 || ($1==15 && $2+0==0 && $3+0==0)) {ok++} END {exit !(NR==1 && ok==1)}' <<<"$minos" || fail "invalid deployment target: $minos"
# The Metal presenter and Metal.framework are loaded lazily; a hard link would
# make the ICD unloadable without them. Other macOS system libraries and
# frameworks (QuartzCore, AppKit, CoreGraphics, Foundation, ...) are allowed.
otool -L "$lib" | awk '
  NR==1 {next}
  $1=="@rpath/libmacnv_wire.dylib" {wire++; next}
  $1=="@rpath/libvulkan_nouveau.dylib" {next}
  $1 ~ /libmacnv_wsi_metal\.dylib$/ {print "Hard link to the lazily loaded presenter: " $1 > "/dev/stderr"; bad=1; next}
  $1 ~ /\/Metal\.framework\// {print "Hard link to Metal.framework: " $1 > "/dev/stderr"; bad=1; next}
  $1 ~ /^\/(System\/Library|usr\/lib)\// {next}
  {print "Unexpected dependency: " $1 > "/dev/stderr"; bad=1}
  END {exit (bad || wire != 1)}' || fail 'expected only libmacnv_wire and macOS system libraries'
codesign --verify "$lib"
echo "NVK: @rpath/libvulkan_nouveau.dylib, LC_RPATH $paths, minos $minos, relocatable"
