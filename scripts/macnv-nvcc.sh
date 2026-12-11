#!/usr/bin/env bash
#
# scripts/macnv-nvcc.sh — macOS arm64 driver for compiling CUDA device code
# objects (.cubin) for macnv.
#
# Runner priority:
#   1. MACNV_NVCC_SSH=user@host   syncs inputs, runs nvcc remotely over SSH
#                                 (with ControlPath under /tmp), and streams
#                                 the .cubin back atomically.
#   2. MACNV_CONTAINER_BIN        explicit container CLI path.
#   3. Apple `container`          local container runtime.
#   4. `docker`                   local Docker runtime.
#
# ISA resolution priority:
#   1. Explicit -arch / --gpu-architecture flag
#   2. $MACNV_CUDA_ARCH
#   3. Live `macnv-stat --sm-arch` (alongside this script or on PATH)
#   4. `ioreg` PCI ID map (fallback: sm_86)
#
# Environment overrides:
#   MACNV_CUDA_ARCH          target SM architecture (e.g. sm_86, sm_89, sm_120)
#   MACNV_NVCC_SSH           optional SSH target (user@host) with nvcc
#   MACNV_NVCC_REMOTE_BIN    nvcc executable on SSH host (default: nvcc)
#   MACNV_CONTAINER_BIN      explicit container CLI path
#   MACNV_CUDA_IMAGE         container image override
#   MACNV_CUDA_PLATFORM      optional --platform=<arch> flag for container runtime

set -euo pipefail

export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

SELF="$0"
while [[ -L "$SELF" ]]; do
  TARGET="$(readlink "$SELF")"
  if [[ "$TARGET" = /* ]]; then
    SELF="$TARGET"
  else
    SELF="$(dirname "$SELF")/$TARGET"
  fi
done
SCRIPT_DIR="$(cd "$(dirname "$SELF")" && pwd -P)"

usage() {
  cat <<'EOF'
usage: macnv-nvcc.sh [options] <input.cu|input.hip> -o <out.cubin>

Options:
  -cubin, --cubin                Compile to CUBIN (default)
  -arch=sm_XY, -arch sm_XY,
  --gpu-architecture=sm_XY       Target SM architecture (or "auto")
  -o OUT                         Output file path (required)
  -I DIR                         Add include directory
  -D DEF                         Define preprocessor macro
  -O N                           Optimization level (default: -O3)
  --print-arch                   Print resolved SM architecture and exit
  --dry-run                      Print the runner command without executing
  -h, --help                     Show this help message
EOF
}

normalize_arch() {
  local raw="$1"
  if [[ "$raw" =~ ^sm([0-9]+)$ ]]; then
    printf 'sm_%s\n' "${BASH_REMATCH[1]}"
    return
  fi
  printf '%s\n' "$raw"
}

detect_arch_from_stat() {
  local stat_bin=""
  if [[ -x "$SCRIPT_DIR/macnv-stat" ]]; then
    stat_bin="$SCRIPT_DIR/macnv-stat"
  elif command -v macnv-stat >/dev/null 2>&1; then
    stat_bin="$(command -v macnv-stat)"
  else
    return 1
  fi

  local out=""
  if out="$("$stat_bin" --sm-arch 2>/dev/null)"; then
    out="$(printf '%s' "$out" | tr -d '[:space:]')"
    if [[ "$out" =~ ^sm_?[0-9]+$ ]]; then
      normalize_arch "$out"
      return 0
    fi
  fi
  return 1
}

detect_arch_from_ioreg() {
  local ioreg_cmd=""
  if [[ -x /usr/sbin/ioreg ]]; then
    ioreg_cmd="/usr/sbin/ioreg"
  elif command -v ioreg >/dev/null 2>&1; then
    ioreg_cmd="ioreg"
  fi

  {
    if [[ -n "$ioreg_cmd" ]]; then
      "$ioreg_cmd" -r -c IOPCIDevice -l 2>/dev/null || true
    fi
  } | python3 -c '
import re
import sys

text = sys.stdin.read()
ARCH_MAP = {
    "2204": "sm_86",   # RTX 3090
    "2206": "sm_86",   # RTX 3080
    "2208": "sm_86",   # RTX 3080 Ti
    "220a": "sm_86",   # RTX 3080 12GB
    "2684": "sm_89",   # RTX 4090
    "2b85": "sm_120",  # RTX 5090
}

fallback = ""
for line in text.splitlines():
    if "\"compatible\"" not in line:
        continue
    cls = re.search(r"pciclass,([0-9a-fA-F]+)", line)
    if cls and not cls.group(1).startswith("03"):
        continue
    tokens = re.findall(r"\"pci10de,([0-9a-fA-F]{1,4})\"", line, flags=re.IGNORECASE)
    if not tokens:
        continue
    dev_id = tokens[-1].lower().zfill(4)
    if dev_id in ARCH_MAP:
        print(ARCH_MAP[dev_id])
        sys.exit(0)
    if not fallback:
        fallback = "sm_86"

print(fallback or "sm_86")
'
}

resolve_arch() {
  local explicit="$1"
  if [[ -n "$explicit" && "$explicit" != "auto" ]]; then
    normalize_arch "$explicit"
    return
  fi
  if [[ -n "${MACNV_CUDA_ARCH:-}" && "${MACNV_CUDA_ARCH}" != "auto" ]]; then
    normalize_arch "${MACNV_CUDA_ARCH}"
    return
  fi
  local from_stat=""
  if from_stat="$(detect_arch_from_stat)"; then
    printf '%s\n' "$from_stat"
    return
  fi
  detect_arch_from_ioreg
}

default_cuda_image() {
  local arch="$1"
  if [[ "$arch" == sm_120* ]]; then
    printf 'nvidia/cuda:13.0.3-devel-ubuntu24.04\n'
  else
    printf 'nvidia/cuda:12.8.1-devel-ubuntu24.04\n'
  fi
}

abspath() {
  local p="$1"
  local d b
  d="$(dirname "$p")"
  b="$(basename "$p")"
  if [[ -d "$d" ]]; then
    if [[ "$b" == "." || "$b" == ".." ]]; then
      (cd "$p" && pwd -P) 2>/dev/null && return
    fi
    (cd "$d" && printf '%s/%s\n' "$(pwd -P)" "$b")
    return
  fi
  python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$p"
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 1
fi

print_arch=0
dry_run=0
explicit_arch=""
out_path=""
saw_cubin=0
saw_opt=0
saw_x=0
saw_std=0
saw_input=0
expect_arg=""

nvcc_extra_args=()
stage_host_paths=()
stage_rel_names=()
stage_is_dir=()
stage_idx=0
REGISTERED_PATH=""

register_path_arg() {
  local raw="$1"
  local is_dir="$2"
  local abs
  abs="$(abspath "$raw")"
  if (( is_dir )); then
    [[ -d "$abs" ]] || { echo "macnv-nvcc: include directory not found: $raw" >&2; exit 1; }
  else
    [[ -f "$abs" ]] || { echo "macnv-nvcc: input file not found: $raw" >&2; exit 1; }
  fi
  local rel
  rel="_stage/${stage_idx}/$(basename "$abs")"
  stage_host_paths+=("$abs")
  stage_rel_names+=("$rel")
  stage_is_dir+=("$is_dir")
  stage_idx=$((stage_idx + 1))
  REGISTERED_PATH="$rel"
}

for arg in "$@"; do
  if [[ -n "$expect_arg" ]]; then
    case "$expect_arg" in
      out)
        out_path="$arg"
        ;;
      arch)
        explicit_arch="$arg"
        ;;
      inc)
        register_path_arg "$arg" 1
        nvcc_extra_args+=("-I${REGISTERED_PATH}")
        ;;
      def)
        nvcc_extra_args+=("-D${arg}")
        ;;
      opt)
        nvcc_extra_args+=("-O${arg}")
        saw_opt=1
        ;;
      x)
        nvcc_extra_args+=("-x" "$arg")
        saw_x=1
        ;;
    esac
    expect_arg=""
    continue
  fi

  case "$arg" in
    -h|--help)
      usage
      exit 0
      ;;
    --print-arch)
      print_arch=1
      ;;
    --dry-run)
      dry_run=1
      ;;
    -o)
      expect_arg="out"
      ;;
    -o*)
      out_path="${arg#-o}"
      ;;
    -cubin|--cubin)
      saw_cubin=1
      ;;
    -arch=*)
      explicit_arch="${arg#-arch=}"
      ;;
    --arch=*)
      explicit_arch="${arg#--arch=}"
      ;;
    --gpu-architecture=*)
      explicit_arch="${arg#--gpu-architecture=}"
      ;;
    -arch|--arch|--gpu-architecture)
      expect_arg="arch"
      ;;
    -I)
      expect_arg="inc"
      ;;
    -I*)
      register_path_arg "${arg#-I}" 1
      nvcc_extra_args+=("-I${REGISTERED_PATH}")
      ;;
    -D)
      expect_arg="def"
      ;;
    -D*)
      nvcc_extra_args+=("$arg")
      ;;
    -O)
      expect_arg="opt"
      ;;
    -O*)
      nvcc_extra_args+=("$arg")
      saw_opt=1
      ;;
    -x)
      expect_arg="x"
      ;;
    -std=*|--std=*)
      nvcc_extra_args+=("$arg")
      saw_std=1
      ;;
    *.cu|*.hip|*.c|*.cc|*.cpp)
      register_path_arg "$arg" 0
      nvcc_extra_args+=("$REGISTERED_PATH")
      saw_input=1
      ;;
    *)
      nvcc_extra_args+=("$arg")
      ;;
  esac
done

if [[ -n "$expect_arg" ]]; then
  echo "macnv-nvcc: missing argument after flag" >&2
  exit 1
fi

resolved_arch="$(resolve_arch "$explicit_arch")"

if (( print_arch )); then
  printf '%s\n' "$resolved_arch"
  exit 0
fi

if (( ! saw_input )); then
  echo "macnv-nvcc: missing required input file (.cu/.hip)" >&2
  exit 1
fi
if [[ -z "$out_path" ]]; then
  echo "macnv-nvcc: missing required -o <output.cubin>" >&2
  exit 1
fi

cmd_args=()
if (( ! saw_x )); then
  cmd_args+=("-x" "cu")
fi
cmd_args+=("-cubin" "-arch=${resolved_arch}")
if (( ! saw_std )); then
  cmd_args+=("-std=c++17")
fi
if (( ! saw_opt )); then
  cmd_args+=("-O3")
fi
if (( ${#nvcc_extra_args[@]} > 0 )); then
  cmd_args+=("${nvcc_extra_args[@]}")
fi
# Mark saw_cubin as intentionally referenced (always emitted above).
: "$saw_cubin"

out_abs="$(abspath "$out_path")"
out_dir="$(dirname "$out_abs")"
out_base="$(basename "$out_abs")"

if [[ -n "${MACNV_NVCC_SSH:-}" ]]; then
  nvcc_remote="${MACNV_NVCC_REMOTE_BIN:-nvcc}"
  ctl_dir="${TMPDIR:-/tmp}/macnv-nvcc-$(id -u)"
  if (( ! dry_run )); then
    mkdir -p "$ctl_dir"
    chmod 0700 "$ctl_dir"
  fi
  ssh_opts=(
    -o ControlMaster=auto
    -o ControlPersist=60
    -o "ControlPath=${ctl_dir}/ctl-%C"
  )
  quoted_args=""
  for a in "${cmd_args[@]}"; do
    quoted_args+=" $(printf '%q' "$a")"
  done

  if (( dry_run )); then
    printf 'ssh'
    for o in "${ssh_opts[@]}"; do
      printf ' %q' "$o"
    done
    printf ' %q %q\n' \
      "$MACNV_NVCC_SSH" \
      "cd /tmp/macnv-nvcc.XXXXXX && ${nvcc_remote}${quoted_args} -o /tmp/macnv-nvcc.XXXXXX/out.cubin"
    exit 0
  fi

  mkdir -p "$out_dir"
  local_tmp="${out_abs}.tmp.$$"
  stage_dir=""
  remote_dir=""
  # shellcheck disable=SC2329
  cleanup_ssh() {
    if [[ -n "${local_tmp:-}" && -f "$local_tmp" ]]; then
      rm -f "$local_tmp"
    fi
    if [[ -n "${stage_dir:-}" && -d "$stage_dir" ]]; then
      rm -rf "$stage_dir"
    fi
    if [[ -n "${remote_dir:-}" ]]; then
      # shellcheck disable=SC2029
      ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "rm -rf '$remote_dir'" >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_ssh EXIT

  remote_dir="$(ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "mktemp -d /tmp/macnv-nvcc.XXXXXX")"
  stage_dir="$(mktemp -d "${TMPDIR:-/tmp}/macnv-nvcc-stage.XXXXXX")"
  for ((i = 0; i < ${#stage_host_paths[@]}; i++)); do
    dst="$stage_dir/${stage_rel_names[$i]}"
    mkdir -p "$(dirname "$dst")"
    if (( stage_is_dir[i] )); then
      cp -R "${stage_host_paths[$i]}" "$dst"
    else
      cp "${stage_host_paths[$i]}" "$dst"
    fi
  done
  # shellcheck disable=SC2029
  tar -C "$stage_dir" -cf - _stage | ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "tar -xf - -C '$remote_dir'"

  # shellcheck disable=SC2029
  ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" \
    "cd '$remote_dir' && ${nvcc_remote}${quoted_args} -o '$remote_dir/out.cubin'"
  # shellcheck disable=SC2029
  ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "cat '$remote_dir/out.cubin'" > "$local_tmp"
  chmod 0644 "$local_tmp"
  mv -f "$local_tmp" "$out_abs"
  local_tmp=""
  exit 0
fi

container_bin=""
if [[ -n "${MACNV_CONTAINER_BIN:-}" ]]; then
  container_bin="$MACNV_CONTAINER_BIN"
elif command -v container >/dev/null 2>&1; then
  container_bin="$(command -v container)"
elif command -v docker >/dev/null 2>&1; then
  container_bin="$(command -v docker)"
else
  echo "macnv-nvcc: neither MACNV_NVCC_SSH nor container/docker runtime found" >&2
  exit 1
fi

cuda_image="${MACNV_CUDA_IMAGE:-$(default_cuda_image "$resolved_arch")}"
local_tmp="${out_abs}.tmp.$$"
tmp_name="${out_base}.tmp.$$"

run_args=(run --rm)
if [[ -n "${MACNV_CUDA_PLATFORM:-}" ]]; then
  run_args+=("--platform=${MACNV_CUDA_PLATFORM}")
fi
run_args+=(-v "$out_dir:/out:rw")
for ((i = 0; i < ${#stage_host_paths[@]}; i++)); do
  run_args+=(-v "${stage_host_paths[$i]}:/work/${stage_rel_names[$i]}:ro")
done
run_args+=(
  -w /work
  "$cuda_image"
  nvcc "${cmd_args[@]}" -o "/out/$tmp_name"
)

if (( dry_run )); then
  printf '%q' "$container_bin"
  for a in "${run_args[@]}"; do
    printf ' %q' "$a"
  done
  printf '\n'
  exit 0
fi

mkdir -p "$out_dir"
cleanup_container() {
  if [[ -n "${local_tmp:-}" && -f "$local_tmp" ]]; then
    rm -f "$local_tmp"
  fi
}
trap cleanup_container EXIT

"$container_bin" "${run_args[@]}"
chmod 0644 "$local_tmp"
mv -f "$local_tmp" "$out_abs"
local_tmp=""
