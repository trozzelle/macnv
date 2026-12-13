#!/usr/bin/env bash
#
# scripts/macnv-service.sh — repo-local helper; `macnv service` is the
# primary user-facing command. Renders packaging/macos/com.macnv.macnvd.plist.in
# and manages the macnvd launchd LaunchAgent (com.macnv.macnvd).
#
# macnvd is located, in order, from --macnvd PATH, then
# $MACNV_HOME (or ~/.local/macnv)/libexec/macnv/macnvd, then
# <repo>/build/macnvd.

set -euo pipefail
shopt -u patsub_replacement 2>/dev/null || true
export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TEMPLATE="$ROOT/packaging/macos/com.macnv.macnvd.plist.in"
PREFIX="${MACNV_HOME:-$HOME/.local/macnv}"
AGENTS_DIR="${MACNV_LAUNCH_AGENTS_DIR:-$HOME/Library/LaunchAgents}"
LOGS_DIR="$HOME/Library/Logs/macnv"
UID_NUM="$(id -u)"

LABEL="com.macnv.macnvd"
PLIST="$AGENTS_DIR/$LABEL.plist"

SOCK="${MACNV_SOCKET:-/tmp/macnvd.sock}"
SLABS="2"
MAX_SLABS="8"
MAX_SLABS_PER_CLIENT=""
SLAB_MIB="64"
SLABS_SET=0
MAX_SLABS_SET=0
SLAB_MIB_SET=0
GAMING=0
DEVICE="${MACNV_DEVICE:-}"
FIRMWARE_DIR=""
POWER_LIMIT=""
NO_POWER_CONTROL=0
MACNVD=""

usage() {
  cat <<EOT
Usage: $0 <command> [options]

Commands:
  install    Write the LaunchAgent plist and bootstrap macnvd
  uninstall  Bootout and remove the LaunchAgent plist
  start      Start the installed LaunchAgent
  stop       Stop the installed LaunchAgent
  restart    Restart the installed LaunchAgent
  status     Show launchd state and macnv-stat summary
  logs       Tail recent logs from $LOGS_DIR
  render     Print the rendered plist to stdout (no launchctl calls)

Install/render options:
  --macnvd PATH                 macnvd binary (default: installed prefix, then build/macnvd)
  --socket PATH                 macnvd Unix socket (default: $SOCK)
  --gaming                      Use the macnvd gaming DART preset (4..12 x 128 MiB; explicit slab flags override it)
  --slabs N                     Pinned-memory DART slabs mapped at startup (default: $SLABS)
  --max-slabs M                 Slab growth ceiling (default: $MAX_SLABS)
  --max-slabs-per-client N      Slabs one client process may hold (default: macnvd's max(1, M / 2))
  --slab-mib S                  Slab size in MiB (default: $SLAB_MIB)
  --device SEL                  GPU selector: auto | index:N | pci:10de:XXXX
  --firmware-dir DIR            NVIDIA GSP firmware root (default: macnvd's search order)
  --power-limit WATTS           Boot-time power cap override (not persisted)
  --no-power-control            Keep macnvd's power manager read-only

Environment:
  MACNV_HOME                Installed prefix (default: ~/.local/macnv)
  MACNV_LAUNCH_AGENTS_DIR   LaunchAgents directory (default: ~/Library/LaunchAgents)
  MACNV_TINYGPU_APP         Forwarded to macnvd when set
  MACNV_FW_DIR              Forwarded to macnvd when set
  MACNV_POWER_CONFIG        Forwarded to macnvd when set
  MACNV_LOCK_PATH           Forwarded to macnvd when set
  TINYNV_SOCKET             Forwarded to macnvd when set
EOT
}

die() { printf 'macnv-service: error: %s\n' "$*" >&2; exit 1; }

require_arg() {
  [[ "$2" -ge 2 ]] || die "$1 requires a value"
}

xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"
  s="${s//</&lt;}"
  s="${s//>/&gt;}"
  printf '%s' "$s"
}

# require_xml_text <what> <value>: XML 1.0 cannot carry C0 controls other than TAB, LF, CR,
# U+FFFE, or U+FFFF (and macnv also rejects DEL), so refuse such values before writing a plist.
require_xml_text() {
  local stripped
  stripped="$(printf '%sx' "$2" | LC_ALL=C tr -d '\001-\010\013\014\016-\037\177')"
  stripped="${stripped%x}"
  [[ "$stripped" == "$2" ]] || die "$1 contains control characters that a LaunchAgent plist cannot hold"
  local nonchar_fffe=$'\357\277\276'
  local nonchar_ffff=$'\357\277\277'
  case "$2" in
    *"$nonchar_fffe"*|*"$nonchar_ffff"*)
      die "$1 contains XML 1.0 forbidden non-characters (U+FFFE/U+FFFF)"
      ;;
  esac
}

resolve_macnvd() {
  if [[ -n "$MACNVD" ]]; then
    :
  elif [[ -x "$PREFIX/libexec/macnv/macnvd" ]]; then
    MACNVD="$PREFIX/libexec/macnv/macnvd"
  elif [[ -x "$ROOT/build/macnvd" ]]; then
    MACNVD="$ROOT/build/macnvd"
  else
    die "macnvd not found (install the SDK prefix, run 'make all', or pass --macnvd PATH)"
  fi
  [[ -x "$MACNVD" ]] || die "macnvd is not executable: $MACNVD"
}

# Render the plist template to stdout.
render_plist() {
  [[ -f "$TEMPLATE" ]] || die "missing template: $TEMPLATE"
  local sock_len
  sock_len="$(LC_ALL=C printf '%s' "$SOCK" | wc -c)"
  (( sock_len > 0 && sock_len < 104 )) || die "--socket path must be 1..103 bytes (got $sock_len)"
  local eff_slabs="$SLABS" eff_max="$MAX_SLABS"
  if (( GAMING != 0 )); then
    (( SLABS_SET != 0 )) || eff_slabs=4
    (( MAX_SLABS_SET != 0 )) || eff_max=12
  fi
  [[ "$eff_slabs" =~ ^[0-9]+$ && "$eff_max" =~ ^[0-9]+$ ]] || die "--slabs and --max-slabs must be integers"
  (( 10#$eff_max >= 10#$eff_slabs )) || die "--max-slabs must be >= --slabs (the --gaming preset is 4..12)"
  local args=("$MACNVD" --socket "$SOCK")
  # --gaming comes first so explicit slab flags override the gaming preset.
  (( GAMING == 0 )) || args+=(--gaming)
  (( GAMING != 0 && SLABS_SET == 0 )) || args+=(--slabs "$SLABS")
  (( GAMING != 0 && MAX_SLABS_SET == 0 )) || args+=(--max-slabs "$MAX_SLABS")
  (( GAMING != 0 && SLAB_MIB_SET == 0 )) || args+=(--slab-mib "$SLAB_MIB")
  [[ -z "$MAX_SLABS_PER_CLIENT" ]] || args+=(--max-slabs-per-client "$MAX_SLABS_PER_CLIENT")
  [[ -z "$DEVICE" ]] || args+=(--device "$DEVICE")
  [[ -z "$FIRMWARE_DIR" ]] || args+=(--firmware-dir "$FIRMWARE_DIR")
  [[ -z "$POWER_LIMIT" ]] || args+=(--power-limit "$POWER_LIMIT")
  (( NO_POWER_CONTROL == 0 )) || args+=(--no-power-control)

  local program_arguments="" environment="" arg
  for arg in "${args[@]}"; do
    require_xml_text "macnvd argument" "$arg"
    program_arguments+="$(printf '\t\t<string>%s</string>' "$(xml_escape "$arg")")"$'\n'
  done
  program_arguments="${program_arguments%$'\n'}"

  require_xml_text "prefix" "$PREFIX"
  require_xml_text "HOME" "$HOME"
  require_xml_text "log directory" "$LOGS_DIR"
  environment+="$(printf '\t\t<key>MACNV_HOME</key>\n\t\t<string>%s</string>' "$(xml_escape "$PREFIX")")"$'\n'
  environment+="$(printf '\t\t<key>MACNV_SOCKET</key>\n\t\t<string>%s</string>' "$(xml_escape "$SOCK")")"$'\n'
  local var
  for var in MACNV_TINYGPU_APP MACNV_FW_DIR MACNV_POWER_CONFIG MACNV_LOCK_PATH TINYNV_SOCKET; do
    if [[ -n "${!var:-}" ]]; then
      require_xml_text "$var" "${!var}"
      environment+="$(printf '\t\t<key>%s</key>\n\t\t<string>%s</string>' "$var" "$(xml_escape "${!var}")")"$'\n'
    fi
  done
  environment="${environment%$'\n'}"

  local path_value="${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
      '@PROGRAM_ARGUMENTS@') printf '%s\n' "$program_arguments" ;;
      '@ENVIRONMENT@')       printf '%s\n' "$environment" ;;
      *)
        line="${line//@PATH@/$(xml_escape "$path_value")}"
        line="${line//@WORKING_DIRECTORY@/$(xml_escape "$HOME")}"
        line="${line//@LOG_PATH@/$(xml_escape "$LOGS_DIR/macnvd.log")}"
        printf '%s\n' "$line"
        ;;
    esac
  done <"$TEMPLATE"
}

bootout_label() {
  local i
  launchctl bootout "gui/$UID_NUM/$LABEL" 2>/dev/null || true
  if [[ -f "$PLIST" ]]; then
    launchctl bootout "gui/$UID_NUM" "$PLIST" 2>/dev/null || true
  fi
  for ((i = 0; i < 60; i++)); do
    if ! launchctl print "gui/$UID_NUM/$LABEL" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  echo "macnv-service: warning: $LABEL still loaded after 30s" >&2
}

bootstrap_label() {
  [[ -f "$PLIST" ]] || die "$LABEL is not installed (run: $0 install)"
  bootout_label
  launchctl bootstrap "gui/$UID_NUM" "$PLIST"
}

cmd="${1:-}"
if [[ -z "$cmd" || "$cmd" == "-h" || "$cmd" == "--help" ]]; then
  usage
  exit 0
fi
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --macnvd)               require_arg "$1" $#; MACNVD="$2"; shift 2 ;;
    --socket)               require_arg "$1" $#; SOCK="$2"; shift 2 ;;
    --slabs)                require_arg "$1" $#; SLABS="$2"; SLABS_SET=1; shift 2 ;;
    --max-slabs)            require_arg "$1" $#; MAX_SLABS="$2"; MAX_SLABS_SET=1; shift 2 ;;
    --max-slabs-per-client) require_arg "$1" $#; MAX_SLABS_PER_CLIENT="$2"; shift 2 ;;
    --slab-mib)             require_arg "$1" $#; SLAB_MIB="$2"; SLAB_MIB_SET=1; shift 2 ;;
    --device)               require_arg "$1" $#; DEVICE="$2"; shift 2 ;;
    --firmware-dir)         require_arg "$1" $#; FIRMWARE_DIR="$2"; shift 2 ;;
    --power-limit)          require_arg "$1" $#; POWER_LIMIT="$2"; shift 2 ;;
    --gaming)               GAMING=1; shift ;;
    --no-power-control)     NO_POWER_CONTROL=1; shift ;;
    -h|--help)              usage; exit 0 ;;
    *)                      die "unknown option: $1" ;;
  esac
done

case "$cmd" in
  render)
    resolve_macnvd
    render_plist
    ;;

  install)
    resolve_macnvd
    plist_xml="$(render_plist)"
    mkdir -p "$AGENTS_DIR" "$LOGS_DIR"
    bootout_label
    plist_tmp="$(mktemp "$AGENTS_DIR/.${LABEL}.plist.XXXXXX")"
    printf '%s\n' "$plist_xml" >"$plist_tmp"
    chmod 0644 "$plist_tmp"
    mv -f "$plist_tmp" "$PLIST"
    echo "Wrote $PLIST"
    bootstrap_label
    ;;

  uninstall)
    bootout_label
    rm -f "$PLIST"
    echo "Removed $LABEL"
    ;;

  start)
    bootstrap_label
    echo "Started $LABEL"
    ;;

  stop)
    bootout_label
    echo "Stopped $LABEL"
    ;;

  restart)
    bootout_label
    sleep 1
    bootstrap_label
    echo "Restarted $LABEL"
    ;;

  status)
    echo "=== launchd service ==="
    if print_out="$(launchctl print "gui/$UID_NUM/$LABEL" 2>/dev/null)"; then
      pid="$(awk '/pid = / && !done {print $3; done=1}' <<<"$print_out")"
      state="$(awk '/state = / && !done {print $3; done=1}' <<<"$print_out")"
      printf '  %-24s state=%-10s pid=%s\n' "$LABEL" "${state:-unknown}" "${pid:--}"
    elif [[ -f "$PLIST" ]]; then
      printf '  %-24s installed (stopped)\n' "$LABEL"
    else
      printf '  %-24s not installed\n' "$LABEL"
    fi
    echo "=== macnv-stat ==="
    stat_bin=""
    for cand in "$PREFIX/bin/macnv-stat" "$ROOT/build/macnv-stat"; do
      if [[ -x "$cand" ]]; then stat_bin="$cand"; break; fi
    done
    if [[ -n "$stat_bin" ]]; then
      "$stat_bin" --socket "$SOCK" || true
    else
      echo "  macnv-stat not found"
    fi
    ;;

  logs)
    tail -n 40 "$LOGS_DIR"/*.log 2>/dev/null || echo "No logs in $LOGS_DIR yet"
    ;;

  *)
    usage
    exit 2
    ;;
esac
