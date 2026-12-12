#!/usr/bin/env bash
#
# recipes/llama/run.sh — run the installed llama.cpp tools on the NVIDIA GPU
# through the macnv SDK (<prefix>/bin/macnv exec cuda).
#
# Only <prefix>/apps/llama/bin and <prefix>/bin/macnv are used.

set -euo pipefail
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

APP="llama"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage: run.sh [--prefix <dir>] [--dry-run] <mode> [options] [-- <tool args...>]

Modes:
  run       llama-completion (one-shot generation)
  cli       llama-cli (interactive chat)
  serve     llama-server (OpenAI-compatible HTTP server)
  bench     llama-bench
  test-ops  test-backend-ops (ADD, MUL_MAT)

Options:
  --prefix <dir>        macnv SDK prefix (default: $MACNV_HOME, else the prefix
                        this script is installed in, else ~/.local/macnv)
  --dry-run             print the command instead of running it
  -m, --model <gguf>    model file (run, cli, serve, bench)
  --dev, -dev <devices> llama.cpp devices (default: CUDA0)
                          CUDA0        NVIDIA GPU only
                          CUDA0,MTL0   NVIDIA GPU + Apple GPU, split by layer
  --split               shorthand for --dev CUDA0,MTL0
  --ts, -ts <nv>,<mac>  tensor split across the devices (e.g. 3,1)
  --sm, -sm <mode>      split mode (default: layer when several devices are used)
  --ngl, -ngl <n>       GPU layers (default: 99)
  -h, --help            show this help

Arguments after the mode that are not recognized, and everything after `--`,
go to the tool unchanged.

Examples:
  run.sh bench -m model.gguf
  run.sh bench --split --ts 3,1 -m model.gguf
  run.sh serve -m model.gguf -- --port 8080 -c 8192
  run.sh run -m model.gguf -- -p "Hello" -n 64
  run.sh cli -m model.gguf
  run.sh test-ops
EOF
}

usage_error() { printf 'run.sh (%s): %s (see --help)\n' "$APP" "$*" >&2; exit 2; }
die() { printf 'run.sh (%s): error: %s\n' "$APP" "$*" >&2; exit 1; }

# Prefix: --prefix, then $MACNV_HOME, then the prefix this script is installed
# in (<prefix>/libexec/macnv/recipes/llama), then ~/.local/macnv.
default_prefix() {
  if [[ -n "${MACNV_HOME:-}" ]]; then printf '%s\n' "$MACNV_HOME"; return; fi
  local installed
  installed="$(if cd "$SCRIPT_DIR/../../../.." 2>/dev/null; then pwd; fi)"
  if [[ -n "$installed" && -x "$installed/bin/macnv" ]]; then printf '%s\n' "$installed"; return; fi
  printf '%s\n' "$HOME/.local/macnv"
}

PREFIX=""
dry_run=0
mode=""
model=""
dev="CUDA0"
ts=""
sm=""
ngl=99
passthrough=()

while (( $# )); do
  case "$1" in
    --prefix) [[ $# -ge 2 && -n "$2" ]] || usage_error "--prefix needs a directory"; PREFIX="$2"; shift 2 ;;
    --prefix=*) PREFIX="${1#--prefix=}"; shift ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -m|--model) [[ $# -ge 2 ]] || usage_error "$1 needs a file"; model="$2"; shift 2 ;;
    --dev|-dev) [[ $# -ge 2 ]] || usage_error "$1 needs a device list"; dev="$2"; shift 2 ;;
    --split) dev="CUDA0,MTL0"; shift ;;
    --ts|-ts) [[ $# -ge 2 ]] || usage_error "$1 needs a split such as 3,1"; ts="$2"; shift 2 ;;
    --sm|-sm) [[ $# -ge 2 ]] || usage_error "$1 needs a split mode such as layer"; sm="$2"; shift 2 ;;
    --ngl|-ngl) [[ $# -ge 2 ]] || usage_error "$1 needs a number"; ngl="$2"; shift 2 ;;
    --) shift; passthrough+=("$@"); break ;;
    run|cli|serve|bench|test-ops)
      if [[ -z "$mode" ]]; then mode="$1"; else passthrough+=("$1"); fi
      shift ;;
    *)
      if [[ -z "$mode" ]]; then usage_error "unknown mode or option: $1"; fi
      passthrough+=("$1"); shift ;;
  esac
done

[[ -n "$mode" ]] || { usage >&2; exit 2; }
[[ -n "$PREFIX" ]] || PREFIX="$(default_prefix)"
case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
PREFIX="${PREFIX%/}"

MACNV="$PREFIX/bin/macnv"
BIN="$PREFIX/apps/$APP/bin"

device_args=()
build_device_args() {
  local eff_dev="$dev"
  local eff_ts="$ts"
  local eff_sm="$sm"
  if [[ "$mode" == "bench" ]]; then
    # llama-bench uses ',' to sweep separate configs and '/' to combine devices in one run.
    eff_dev="${dev//,//}"
    eff_ts="${ts//,//}"
  fi
  if [[ -z "$eff_sm" && ( "$dev" == *,* || "$dev" == */* ) ]]; then eff_sm="layer"; fi
  device_args=(-dev "$eff_dev" -ngl "$ngl")
  if [[ -n "$eff_sm" ]]; then device_args+=(-sm "$eff_sm"); fi
  if [[ -n "$eff_ts" ]]; then device_args+=(-ts "$eff_ts"); fi
}

need_model() { [[ -n "$model" ]] || usage_error "$mode needs --model <gguf>"; }

# launch <tool> <args...>: run one installed tool through `macnv exec cuda`.
launch() {
  local tool="$1"; shift
  local cmd=("$MACNV" exec cuda -- "$BIN/$tool" "$@")
  if (( dry_run )); then
    printf '%q ' "${cmd[@]}"; printf '\n'
    return 0
  fi
  [[ -x "$MACNV" ]] || die "$MACNV not found; install the macnv SDK or pass --prefix"
  [[ -x "$BIN/$tool" ]] || die "$BIN/$tool is not installed; run: $MACNV app install $APP"
  "${cmd[@]}"
}

# run_model_tool <tool>: launch a model-driven tool with the device preset.
run_model_tool() {
  need_model; build_device_args
  launch "$1" -m "$model" "${device_args[@]}" ${passthrough[@]+"${passthrough[@]}"}
}

case "$mode" in
  run) run_model_tool llama-completion ;;
  cli) run_model_tool llama-cli ;;
  serve) run_model_tool llama-server ;;
  bench) run_model_tool llama-bench ;;
  test-ops)
    if (( ${#passthrough[@]} )); then
      launch test-backend-ops test "${passthrough[@]}"
    else
      launch test-backend-ops test -o ADD
      launch test-backend-ops test -o MUL_MAT
    fi
    ;;
esac
