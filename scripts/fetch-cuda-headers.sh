#!/usr/bin/env bash
#
# scripts/fetch-cuda-headers.sh — Stage NVIDIA CUDA Toolkit headers into a
# macnv CUDA sysroot for local Clang --cuda-host-only compilation.
#
# Source priority:
#   1. MACNV_CUDA_INCLUDE_SRC=<dir>   Local CUDA include/ directory copy
#   2. MACNV_NVCC_SSH=user@host       tar-over-SSH (dereferencing symlinks)
#   3. Container runtime              MACNV_CONTAINER_BIN -> container -> docker
#                                     (--network=none, tar cfh - include)

set -euo pipefail

export PATH="$PATH:${HOMEBREW_PREFIX:+$HOMEBREW_PREFIX/bin:}/opt/homebrew/bin:/usr/local/bin"

usage() {
  cat <<'EOF'
usage: fetch-cuda-headers.sh [options]

Stage NVIDIA CUDA Toolkit headers into a macnv CUDA sysroot.

Options:
  --prefix DIR    Stage into DIR/share/macnv/cuda-sysroot
  --dest DIR      Stage directly into DIR (overrides --prefix)
  --force         Re-stage even if include/cuda_runtime.h already exists
  --dry-run       Print the staging command without modifying files
  -h, --help      Show this help message

Environment overrides:
  MACNV_CUDA_SYSROOT          Explicit destination sysroot directory
  MACNV_HOME                  Fallback prefix if --prefix is not set
  MACNV_CUDA_INCLUDE_SRC      Local CUDA include/ directory to copy from
  MACNV_NVCC_SSH              SSH user@host to fetch headers from
  MACNV_NVCC_REMOTE_CUDA_INC  Remote CUDA include dir (default: /usr/local/cuda/include)
  MACNV_CONTAINER_BIN         Explicit container CLI path
  MACNV_CUDA_IMAGE            Container image override
  MACNV_CUDA_PLATFORM         Optional --platform=<arch> flag for container runtime
EOF
}

default_cuda_image() {
  local arch="${1:-sm_86}"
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

shell_quote() {
  local s="$1"
  if [[ -z "$s" ]]; then
    printf "''"
  elif [[ "$s" =~ ^[A-Za-z0-9_./:=+,@-]+$ ]]; then
    printf '%s' "$s"
  elif [[ "$s" != *"'"* ]]; then
    printf "'%s'" "$s"
  else
    printf '%q' "$s"
  fi
}

arg_prefix=""
arg_dest=""
force=0
dry_run=0
expect_arg=""

for arg in "$@"; do
  if [[ -n "$expect_arg" ]]; then
    case "$expect_arg" in
      prefix) arg_prefix="$arg" ;;
      dest) arg_dest="$arg" ;;
    esac
    expect_arg=""
    continue
  fi

  case "$arg" in
    -h|--help)
      usage
      exit 0
      ;;
    --prefix)
      expect_arg="prefix"
      ;;
    --prefix=*)
      arg_prefix="${arg#--prefix=}"
      ;;
    --dest)
      expect_arg="dest"
      ;;
    --dest=*)
      arg_dest="${arg#--dest=}"
      ;;
    --force)
      force=1
      ;;
    --dry-run)
      dry_run=1
      ;;
    *)
      echo "fetch-cuda-headers: unknown option: $arg" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -n "$expect_arg" ]]; then
  echo "fetch-cuda-headers: missing argument after --$expect_arg" >&2
  exit 1
fi

if [[ -n "$arg_dest" ]]; then
  dest="$arg_dest"
elif [[ -n "$arg_prefix" ]]; then
  dest="${arg_prefix%/}/share/macnv/cuda-sysroot"
else
  default_prefix="${PREFIX:-${MACNV_HOME:-$HOME/.local/macnv}}"
  dest="${MACNV_CUDA_SYSROOT:-${default_prefix%/}/share/macnv/cuda-sysroot}"
fi

if (( ! force )) && [[ -f "$dest/include/cuda_runtime.h" ]]; then
  echo "CUDA headers already staged at $dest/include (use --force to overwrite)"
  exit 0
fi

dest_abs="$(abspath "$dest")"
stage_tmp=""
# shellcheck disable=SC2329
cleanup() {
  if [[ -n "${stage_tmp:-}" && -d "$stage_tmp" ]]; then
    rm -rf "$stage_tmp"
  fi
}
trap cleanup EXIT

if [[ -n "${MACNV_CUDA_INCLUDE_SRC:-}" ]]; then
  src_inc="${MACNV_CUDA_INCLUDE_SRC%/}"
  if (( dry_run )); then
    printf 'mkdir -p %s %s && cp -RL %s %s\n' \
      "$(shell_quote "$dest_abs/bin")" \
      "$(shell_quote "$dest_abs/include")" \
      "$(shell_quote "${src_inc}/.")" \
      "$(shell_quote "$dest_abs/include/")"
    exit 0
  fi
  if [[ ! -d "$src_inc" ]]; then
    echo "fetch-cuda-headers: MACNV_CUDA_INCLUDE_SRC directory not found: $src_inc" >&2
    exit 1
  fi
  mkdir -p "$dest_abs/bin"
  stage_tmp="$(mktemp -d "$dest_abs/.include.tmp.XXXXXX")"
  chmod 0755 "$stage_tmp"
  cp -RL "${src_inc}/." "$stage_tmp/"
  rm -rf "$dest_abs/include"
  mv "$stage_tmp" "$dest_abs/include"
  stage_tmp=""
elif [[ -n "${MACNV_NVCC_SSH:-}" ]]; then
  remote_inc="${MACNV_NVCC_REMOTE_CUDA_INC:-/usr/local/cuda/include}"
  ctl_dir="/tmp/macnv-nvcc-$(id -u)"
  ssh_opts=(
    -o ControlMaster=auto
    -o ControlPersist=60
    -o "ControlPath=${ctl_dir}/c-%C"
  )
  remote_tar_cmd="cd $(shell_quote "$remote_inc") && tar cfh - ."

  if (( dry_run )); then
    printf 'ssh'
    for o in "${ssh_opts[@]}"; do
      printf ' %s' "$(shell_quote "$o")"
    done
    printf ' %s %s | tar -C %s -xf -\n' \
      "$(shell_quote "$MACNV_NVCC_SSH")" \
      "$(shell_quote "$remote_tar_cmd")" \
      "$(shell_quote "$dest_abs/include")"
    exit 0
  fi

  mkdir -p "$ctl_dir"
  chmod 0700 "$ctl_dir"
  mkdir -p "$dest_abs/bin"
  stage_tmp="$(mktemp -d "$dest_abs/.include.tmp.XXXXXX")"
  chmod 0755 "$stage_tmp"
  # shellcheck disable=SC2029
  ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "$remote_tar_cmd" | tar -C "$stage_tmp" -xf -
  rm -rf "$dest_abs/include"
  mv "$stage_tmp" "$dest_abs/include"
  stage_tmp=""
else
  container_bin=""
  if [[ -n "${MACNV_CONTAINER_BIN:-}" ]]; then
    container_bin="$MACNV_CONTAINER_BIN"
  elif command -v container >/dev/null 2>&1; then
    container_bin="$(command -v container)"
  elif command -v docker >/dev/null 2>&1; then
    container_bin="$(command -v docker)"
  else
    echo "fetch-cuda-headers: neither MACNV_CUDA_INCLUDE_SRC, MACNV_NVCC_SSH, nor container/docker runtime found" >&2
    exit 1
  fi

  cuda_image="${MACNV_CUDA_IMAGE:-$(default_cuda_image "${MACNV_CUDA_ARCH:-sm_86}")}"
  run_args=(run --rm --network=none)
  if [[ -n "${MACNV_CUDA_PLATFORM:-}" ]]; then
    run_args+=("--platform=${MACNV_CUDA_PLATFORM}")
  fi
  run_args+=(
    -v "$dest_abs:/dest"
    "$cuda_image"
    sh -c 'cd /usr/local/cuda && tar cfh - include | (cd /dest && tar xf -)'
  )

  if (( dry_run )); then
    printf '%s' "$(shell_quote "$container_bin")"
    for a in "${run_args[@]}"; do
      printf ' %s' "$(shell_quote "$a")"
    done
    printf '\n'
    exit 0
  fi

  mkdir -p "$dest_abs/bin"
  if (( force )) && [[ -d "$dest_abs/include" ]]; then
    rm -rf "$dest_abs/include"
  fi
  "$container_bin" "${run_args[@]}"
fi

mkdir -p "$dest_abs/bin"
# Fix CCCL's __APPLE__ semaphore definitions in staged headers (missing _LIBCUDACXX_THREAD_ABI_VISIBILITY
# causes Clang --cuda-host-only overload errors when compiling <cooperative_groups.h> on macOS).
_cccl_ts="$dest_abs/include/cuda/std/detail/libcxx/include/__threading_support"
if [[ -f "$_cccl_ts" ]]; then
  python3 - "$_cccl_ts" <<'PYEOF'
import re, sys
p = sys.argv[1]
with open(p, "r", encoding="utf-8") as fh:
    src = fh.read()
pat = re.compile(
    r'(#\s*if defined\(__APPLE__\)\s*\n)(.*?)(#\s*else\b)',
    re.S,
)
def repl(m):
    body = m.group(2)
    if "_LIBCUDACXX_THREAD_ABI_VISIBILITY\nbool __libcpp_semaphore_init" in body:
        return m.group(0)
    body = re.sub(
        r'^(bool __libcpp_semaphore_(?:init|destroy|post|wait|wait_timed)\()',
        r'_LIBCUDACXX_THREAD_ABI_VISIBILITY\n\1',
        body,
        flags=re.M,
    )
    return m.group(1) + body + m.group(3)
new_src = pat.sub(repl, src)
if new_src != src:
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(new_src)
PYEOF
fi
printf 'CUDA Version 12.8.0\n' > "$dest_abs/version.txt"
printf '{"cuda":{"name":"CUDA SDK","version":"12.8.0"}}\n' > "$dest_abs/version.json"
echo "CUDA headers staged at $dest_abs/include"
