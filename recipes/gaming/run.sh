#!/usr/bin/env bash
#
# recipes/gaming/run.sh — launch Windows games through Wine or CrossOver with DXVK and
# vkd3d-proton on macnv's NVK Vulkan driver, via `macnv exec vulkan`.
#
# Only <prefix>/apps/gaming, <prefix>/share/vulkan and <prefix>/bin/macnv are used.

set -euo pipefail
# Homebrew tools are found for non-interactive shells, but append them so a
# user's virtualenv or custom toolchain earlier on PATH still wins.
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

APP="gaming"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DXVK_OVERRIDES="d3d8,d3d9,d3d10core,d3d11,d3d12,d3d12core,dxgi=n,b"
CROSSOVER_WINE="${MACNV_CROSSOVER_WINE:-/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin/wine}"

usage() {
  cat <<'EOF'
Usage: run.sh [--prefix <dir>] [--dry-run] [--crossover] [--bottle <name|path>]
              [--wine <path>] [--dxvk-hud[=<spec>]]
              [run] [--] <exe_or_wine_args...>
       run.sh [--prefix <dir>] [--dry-run] bottle <list|status|enable|disable> [bottle] [options]

Launch a Windows Direct3D/Vulkan game on the NVIDIA GPU through macnv exec vulkan, with
the DXVK and vkd3d-proton DLLs installed by the gaming recipe.

Modes:
  run                 launch the game; the default (macnv app run gaming passes it along)
  bottle              configure CrossOver bottles once so CrossOver.app and Steam
                      launched from the GUI use the NVIDIA GPU (list, status, enable,
                      disable); see 'run.sh bottle --help'. --prefix and --dry-run given
                      before it are forwarded; --bottle, --crossover and --wine do not
                      apply to it (name the bottle after bottle).

Options:
  --prefix <dir>      macnv SDK prefix (default: $MACNV_HOME, else the prefix this script
                      is installed in, else ~/.local/macnv)
  --dry-run           print the command instead of running it
  --crossover         run CrossOver's wine (MACNV_CROSSOVER_WINE, default
                      /Applications/CrossOver.app/.../bin/wine) instead of Wine
  --bottle <b>        a Wine prefix or CrossOver bottle. A path (anything containing a
                      slash) sets WINEPREFIX; with --crossover a bare name selects the
                      CrossOver bottle of that name (CX_BOTTLE), without it the directory
                      of that name in the current directory
  --wine <path>       Wine executable path (sets MACNV_WINE_BIN)
  --dxvk-hud[=<spec>] show the DXVK HUD (DXVK_HUD; default spec: fps)
  -h, --help          show this help

Everything after the options, or after --, goes to Wine unchanged.
EOF
}

usage_error() { printf 'run.sh (%s): %s (see --help)\n' "$APP" "$*" >&2; exit 2; }
die() { printf 'run.sh (%s): error: %s\n' "$APP" "$*" >&2; exit 1; }

# Prefix: --prefix, then $MACNV_HOME, then the prefix this script is installed
# in (<prefix>/libexec/macnv/recipes/gaming), then ~/.local/macnv.
default_prefix() {
  if [[ -n "${MACNV_HOME:-}" ]]; then printf '%s\n' "$MACNV_HOME"; return; fi
  local installed
  installed="$(cd "$SCRIPT_DIR/../../../.." 2>/dev/null && pwd || true)"
  if [[ -n "$installed" && -x "$installed/bin/macnv" ]]; then printf '%s\n' "$installed"; return; fi
  printf '%s\n' "$HOME/.local/macnv"
}

# cx_env_quote <string>: the string quoted for Perl's shellwords (CrossOver parses --env
# with it). Inside single quotes a backslash is literal, but outside them it escapes the
# next character, so each backslash and single quote is emitted outside the quotes.
cx_env_quote() {
  local s="$1" out="" pre ch
  while [[ "$s" == *[\\\']* ]]; do
    pre="${s%%[\\\']*}"
    ch="${s:${#pre}:1}"
    s="${s:$((${#pre} + 1))}"
    if [[ "$ch" == "'" ]]; then out="${out}${pre}'\\''"; else out="${out}${pre}'\\\\'"; fi
  done
  printf "'%s%s'" "$out" "$s"
}

PREFIX=""
dry_run=0
mode_seen=0
crossover=0
bottle=""
wine_bin=""
hud=""
while (( $# )); do
  case "$1" in
    --prefix)
      [[ $# -ge 2 && -n "$2" ]] || usage_error "--prefix needs a directory"
      PREFIX="$2"; shift 2 ;;
    --prefix=*) PREFIX="${1#--prefix=}"; [[ -n "$PREFIX" ]] || usage_error "--prefix needs a directory"; shift ;;
    --dry-run) dry_run=1; shift ;;
    --crossover) crossover=1; shift ;;
    --bottle)
      [[ $# -ge 2 && -n "$2" ]] || usage_error "--bottle needs a name or directory"
      bottle="$2"; shift 2 ;;
    --wine)
      [[ $# -ge 2 && -n "$2" ]] || usage_error "--wine needs a path"
      wine_bin="$2"; shift 2 ;;
    --dxvk-hud) hud="fps"; shift ;;
    --dxvk-hud=*) hud="${1#--dxvk-hud=}"; [[ -n "$hud" ]] || usage_error "--dxvk-hud= needs a value"; shift ;;
    bottle)
      # Per-bottle CrossOver setup: hand the remaining arguments to bottle.sh. A game
      # executable that is literally named bottle goes after `--`.
      shift
      bottle_args=()
      [[ -z "$bottle" ]] || usage_error "--bottle does not apply before 'bottle' (use: bottle <cmd> <bottle>)"
      [[ -z "$wine_bin" ]] || usage_error "--wine does not apply to bottle mode"
      (( ! crossover )) || usage_error "--crossover does not apply to bottle mode"
      [[ -z "$hud" ]] || usage_error "--dxvk-hud does not apply before 'bottle' (use: bottle enable <bottle> --hud <spec>)"
      [[ -z "$PREFIX" ]] || bottle_args+=(--prefix "$PREFIX")
      (( ! dry_run )) || bottle_args+=(--dry-run)
      exec "$SCRIPT_DIR/bottle.sh" ${bottle_args[@]+"${bottle_args[@]}"} "$@" ;;
    run)
      # `macnv app run gaming` forwards the mode word ahead of the launch arguments.
      if (( ! mode_seen )); then mode_seen=1; shift; else break; fi ;;
    serve|bench)
      if (( ! mode_seen )); then usage_error "unsupported mode '$1' (the gaming recipe only provides: run, bottle)"; else break; fi ;;
    --) shift; break ;;
    -h|--help) usage; exit 0 ;;
    -*) usage_error "unknown option: $1" ;;
    *) break ;;
  esac
done

(( $# > 0 )) || usage_error "missing executable or wine arguments"

[[ -n "$PREFIX" ]] || PREFIX="$(default_prefix)"
case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
PREFIX="${PREFIX%/}"

MACNV_BIN="$PREFIX/bin/macnv"
APP_ROOT="$PREFIX/apps/$APP"
LAUNCHER="$APP_ROOT/bin/macnv-wine"
LOADER="$APP_ROOT/lib/libvulkan.1.dylib"

# --crossover without --wine runs CrossOver's own wine.
if (( crossover )) && [[ -z "$wine_bin" ]]; then wine_bin="$CROSSOVER_WINE"; fi

# Settings this script adds to the launch environment (printed by --dry-run too).
env_args=()
cx_env=()   # the same settings, for CrossOver's --env (its wine does not pass the environment on)
if [[ -n "$bottle" ]]; then
  case "$bottle" in
    */*)
      case "$bottle" in /*) ;; *) bottle="$PWD/$bottle" ;; esac
      env_args+=("WINEPREFIX=$bottle") ;;
    *)
      if (( crossover )); then env_args+=("CX_BOTTLE=$bottle"); else env_args+=("WINEPREFIX=$PWD/$bottle"); fi ;;
  esac
fi
[[ -z "$wine_bin" ]] || env_args+=("MACNV_WINE_BIN=$wine_bin")
env_args+=("WINEDLLOVERRIDES=${WINEDLLOVERRIDES:+${WINEDLLOVERRIDES};}$DXVK_OVERRIDES")
if [[ -n "$hud" ]]; then env_args+=("DXVK_HUD=$hud"); cx_env+=("DXVK_HUD=$hud"); fi
# The universal (arm64 + x86_64) Khronos loader staged by the installer, ahead of an
# arm64-only copy in /opt/homebrew/lib, for native and Rosetta 2 processes alike.
if [[ -f "$LOADER" ]]; then
  if [[ -z "${SDL_VULKAN_LIBRARY:-}" ]]; then
    env_args+=("SDL_VULKAN_LIBRARY=$LOADER")
    cx_env+=("SDL_VULKAN_LIBRARY=$LOADER")
  fi
  env_args+=("DYLD_FALLBACK_LIBRARY_PATH=$APP_ROOT/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}")
fi
if (( crossover )); then
  icd="${MACNV_VULKAN_ICD:-}"
  if [[ -z "$icd" ]]; then
    for icd_name in macnv_nouveau_icd.json nouveau_icd.json; do
      if [[ -f "$PREFIX/share/vulkan/icd.d/$icd_name" ]]; then icd="$PREFIX/share/vulkan/icd.d/$icd_name"; break; fi
    done
  fi
  if [[ -n "$icd" ]]; then cx_env+=("VK_DRIVER_FILES=$icd" "VK_ICD_FILENAMES=$icd"); fi
  cx_env_str=""
  for setting in ${cx_env[@]+"${cx_env[@]}"}; do
    cx_env_str="${cx_env_str:+$cx_env_str }$(cx_env_quote "$setting")"
  done
  if [[ -n "$cx_env_str" ]]; then
    env_args+=("CX_ENV=${CX_ENV:+$CX_ENV }$cx_env_str")
  fi
fi

cmd=("$MACNV_BIN" exec vulkan -- "$LAUNCHER" "$@")
if (( dry_run )); then
  printf '%q ' ${env_args[@]+"${env_args[@]}"} "${cmd[@]}"
  printf '\n'
  exit 0
fi

[[ -x "$MACNV_BIN" ]] || die "macnv CLI not found: $MACNV_BIN"
[[ -x "$LAUNCHER" ]] || die "gaming recipe not installed ($LAUNCHER). Run: macnv app install $APP"
if (( crossover )) && [[ ! -x "$wine_bin" ]]; then die "CrossOver's wine not found: $wine_bin (set MACNV_CROSSOVER_WINE or pass --wine)"; fi
for setting in ${env_args[@]+"${env_args[@]}"}; do export "${setting?}"; done
exec "${cmd[@]}"
