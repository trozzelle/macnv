#!/usr/bin/env bash
#
# scripts/macnv-nvcc.sh — macOS arm64 driver for compiling CUDA device code
# (.cubin) and split host+device object files (.o) for macnv.
#
# Modes:
#   -cubin (default)            Compile device code to .cubin via nvcc runner.
#   -c / -o *.o (split mode)    Device pass via nvcc runner (--fatbin) + local
#                               host pass via Clang (--cuda-host-only) embedding
#                               the fatbin via -fcuda-include-gpubinary.
#
# Runner priority:
#   1. MACNV_NVCC_SSH=user@host   syncs inputs, runs nvcc remotely over SSH
#                                 (with ControlPath under /tmp), and streams
#                                 the .cubin/.fatbin back atomically.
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
#   MACNV_HOST_CXX           local Clang++ override for split-mode host pass
#   MACNV_CUDA_SYSROOT       CUDA sysroot override for --cuda-path
#   MACNV_MACOS_SDK          macOS SDK path override for -isysroot
#   MACNV_HOME               macnv SDK prefix override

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
usage: macnv-nvcc.sh [options] <input.cu|input.hip> -o <out.cubin|out.o>

Options:
  -cubin, --cubin                Compile to CUBIN (default)
  -c, --compile                  Split host+device compile to Mach-O .o
  -arch=sm_XY, -arch sm_XY,
  --gpu-architecture=sm_XY       Target SM architecture (or "auto")
  -o OUT                         Output file path (required)
  -I DIR                         Add include directory
  -isystem DIR                   Add system include directory
  -D DEF                         Define preprocessor macro
  -U DEF                         Undefine preprocessor macro
  -O N                           Optimization level (default: -O3 device / -O2 host)
  -Xcompiler OPT[,OPT...]        Forward host compiler options
  --print-arch                   Print resolved SM architecture and exit
  --dry-run                      Print the runner command(s) without executing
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

# Prints one dry-run command line: an optional "[label]" followed by the shell-quoted argv.
print_dry_run_cmd() {
  local label="$1"
  shift
  local sep="" a=""
  if [[ -n "$label" ]]; then
    printf '%s' "$label"
    sep=" "
  fi
  for a in "$@"; do
    printf '%s%s' "$sep" "$(shell_quote "$a")"
    sep=" "
  done
  printf '\n'
}

resolve_host_cxx() {
  if [[ -n "${MACNV_HOST_CXX:-}" ]]; then
    if [[ -x "$MACNV_HOST_CXX" ]]; then
      printf '%s\n' "$MACNV_HOST_CXX"
      return 0
    fi
    if command -v "$MACNV_HOST_CXX" >/dev/null 2>&1; then
      command -v "$MACNV_HOST_CXX"
      return 0
    fi
    echo "macnv-nvcc: MACNV_HOST_CXX not found or not executable: $MACNV_HOST_CXX" >&2
    return 1
  fi

  local cand=""
  for cand in \
    /opt/homebrew/opt/llvm/bin/clang++ \
    /opt/homebrew/opt/llvm*/bin/clang++ \
    /usr/local/opt/llvm/bin/clang++ \
    /usr/local/opt/llvm*/bin/clang++; do
    if [[ -x "$cand" ]]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done

  if command -v clang++ >/dev/null 2>&1; then
    command -v clang++
    return 0
  fi

  echo "macnv-nvcc: no host clang++ found (set MACNV_HOST_CXX or install Homebrew llvm)" >&2
  return 1
}

resolve_prefix() {
  if [[ -n "${MACNV_HOME:-}" ]]; then
    printf '%s\n' "${MACNV_HOME%/}"
    return 0
  fi
  (cd "$SCRIPT_DIR/.." && pwd -P)
}

resolve_cuda_sysroot() {
  local prefix="$1"
  if [[ -n "${MACNV_CUDA_SYSROOT:-}" ]]; then
    printf '%s\n' "$MACNV_CUDA_SYSROOT"
    return 0
  fi
  if [[ -d "$prefix/share/macnv/cuda-sysroot" ]]; then
    printf '%s\n' "$prefix/share/macnv/cuda-sysroot"
    return 0
  fi
  if [[ -n "${HOME:-}" && -d "$HOME/.local/macnv/share/macnv/cuda-sysroot" ]]; then
    printf '%s\n' "$HOME/.local/macnv/share/macnv/cuda-sysroot"
    return 0
  fi
  printf '%s\n' "$prefix/share/macnv/cuda-sysroot"
}

resolve_macos_sdk() {
  if [[ -n "${MACNV_MACOS_SDK:-}" ]]; then
    printf '%s\n' "$MACNV_MACOS_SDK"
    return 0
  fi
  local sdk=""
  if command -v xcrun >/dev/null 2>&1; then
    sdk="$(xcrun --show-sdk-path 2>/dev/null || true)"
  fi
  if [[ -n "$sdk" ]]; then
    printf '%s\n' "$sdk"
    return 0
  fi
  if [[ -d "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk" ]]; then
    printf '/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk\n'
    return 0
  fi
  return 0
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
saw_c=0
saw_v=0
saw_version=0
saw_dlink=0
saw_cmake_determine=0
saw_opt=0
saw_x=0
saw_std=0
saw_input=0
saw_link_obj=0
saw_cmake_compiler_id=0
expect_arg=""
pending_flag=""

nvcc_extra_args=()
host_extra_args=()
host_inputs=()
link_inputs=()
link_flags=()
xcompiler_probe_args=()
stage_host_paths=()
stage_rel_names=()
stage_is_dir=()
stage_idx=0
REGISTERED_PATH=""
# Original compile arguments (minus inputs, outputs, mode and link flags), forwarded when host
# link mode compiles .cu inputs to temporary objects.
compile_fwd_args=()
pair_fwd=0
# Script-global so a split macOS-only pair (-Xcompiler=-isysroot -Xcompiler=<sdk>) is skipped
# on the Linux nvcc pass even when its value arrives in a later -Xcompiler argument.
xcompiler_skip_next_nvcc=0

strip_trailing_slashes() {
  local p="$1"
  while [[ "$p" == */ && "$p" != / ]]; do
    p="${p%/}"
  done
  printf '%s\n' "$p"
}

# Home and temporary directories (as given and fully resolved): neither they nor any of their
# ancestors may be bind-mounted wholesale into the container.
protected_mount_paths=()
add_protected_mount_path() {
  local p=""
  [[ -n "$1" ]] || return 0
  p="$(strip_trailing_slashes "$1")"
  [[ "$p" == /* ]] || return 0
  protected_mount_paths+=("$p")
  if [[ -d "$p" ]]; then
    protected_mount_paths+=("$(cd "$p" && pwd -P)")
  fi
}
add_protected_mount_path "${HOME:-}"
add_protected_mount_path "${TMPDIR:-}"

# Account homes, volume roots and the per-user temporary tree under /var/folders/<a>/<b>/<T>.
UNSAFE_MOUNT_ROOT_RE='^/(Users/[^/]+|Volumes/[^/]+|(private/)?var/folders(/[^/]+){0,3})$'

is_safe_mount_root() {
  local p="$1" q=""
  case "$p" in
    ""|/|/tmp|/private|/private/tmp|/Users|/var|/private/var|/Volumes|/Library|/System|/opt|/usr) return 1 ;;
  esac
  if [[ "$p" =~ $UNSAFE_MOUNT_ROOT_RE ]]; then
    return 1
  fi
  if (( ${#protected_mount_paths[@]} > 0 )); then
    for q in "${protected_mount_paths[@]}"; do
      if [[ "$p" == "$q" || "$q" == "$p/"* ]]; then
        return 1
      fi
    done
  fi
  return 0
}

find_project_root() {
  local dir="$1"
  local cur="$dir"
  local best=""
  local depth=0
  while (( depth < 8 )) && is_safe_mount_root "$cur"; do
    if [[ -e "$cur/.git" || -f "$cur/CMakeLists.txt" ]]; then
      best="$cur"
    fi
    local parent
    parent="$(dirname "$cur")"
    [[ "$parent" != "$cur" ]] || break
    cur="$parent"
    depth=$((depth + 1))
  done
  if [[ -n "$best" ]]; then
    printf '%s\n' "$best"
  elif is_safe_mount_root "$dir"; then
    printf '%s\n' "$dir"
  else
    printf ''
  fi
}

# Points REGISTERED_PATH at host path $1 inside an existing directory mount whose host path is
# $2 or one of its ancestors; returns non-zero when no such mount exists.
reuse_stage_mount() {
  local abs="$1"
  local cover="$2"
  local i=0 base=""
  for ((i = 0; i < ${#stage_host_paths[@]}; i++)); do
    (( stage_is_dir[i] )) || continue
    base="${stage_host_paths[$i]}"
    if [[ "$cover" == "$base" || "$cover" == "$base/"* ]]; then
      if [[ "$abs" == "$base" ]]; then
        REGISTERED_PATH="${stage_rel_names[$i]}"
      else
        REGISTERED_PATH="${stage_rel_names[$i]}/${abs#"$base/"}"
      fi
      return 0
    fi
  done
  return 1
}

add_stage_mount() {
  stage_host_paths+=("$1")
  stage_is_dir+=("$2")
  stage_rel_names+=("$3")
  stage_idx=$((stage_idx + 1))
}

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

  # In local container/docker mode, mount a source file's project or parent directory so
  # relative #include "..." directives (e.g. "common.cuh", "../ggml-impl.h") resolve. The root
  # is resolved before reusing mounts so an earlier, narrower -I<project>/sub mount cannot
  # hide the rest of the project.
  if (( ! is_dir )) && [[ -z "${MACNV_NVCC_SSH:-}" ]]; then
    local root_dir
    root_dir="$(find_project_root "$(dirname "$abs")")"
    if [[ -n "$root_dir" && "$abs" == "$root_dir/"* ]]; then
      if ! reuse_stage_mount "$abs" "$root_dir"; then
        local rel_root="_stage/${stage_idx}"
        add_stage_mount "$root_dir" 1 "$rel_root"
        REGISTERED_PATH="${rel_root}/${abs#"$root_dir/"}"
      fi
      return 0
    fi
  fi

  # Reuse an already-mounted directory tree when possible (preserves relative #include paths
  # and avoids redundant container bind mounts).
  if reuse_stage_mount "$abs" "$abs"; then
    return 0
  fi

  local rel
  rel="_stage/${stage_idx}/$(basename "$abs")"
  add_stage_mount "$abs" "$is_dir" "$rel"
  REGISTERED_PATH="$rel"
}

is_macos_only_host_flag() {
  case "$1" in
    -isysroot|-isysroot=*|-mmacosx-version-min=*|-arch|arm64|x86_64|-fobjc-*|-iframework|-iframework=*|-F*|-mcpu=*|-Wno-gnu-*|-Wno-c++11-extensions|-Wno-unused-command-line-argument|-Wunreachable-code-*|-Wextra-semi|-Wmissing-prototypes)
      return 0
      ;;
  esac
  return 1
}

# Arguments that only select inputs, outputs, the driver mode or final link flags; all other
# arguments are forwarded when host link mode compiles .cu inputs to temporary objects.
is_link_only_arg() {
  case "$1" in
    -lineinfo)
      return 1
      ;;
    -h|--help|-V|--version|__cmake_determine_cuda|--print-arch|--dry-run|-dlink|--device-link|-o|-o*|-cubin|--cubin|-c|--compile)
      return 0
      ;;
    -arch|-arch=*|--arch|--arch=*|--gpu-architecture|--gpu-architecture=*)
      return 0
      ;;
    -L|-L*|-l|-l*|-Xlinker|-Xlinker=*|-framework|-Wl,*|-F*|-ccbin|-ccbin=*|--compiler-bindir|--compiler-bindir=*)
      return 0
      ;;
    -*)
      return 1
      ;;
    *.o|*.a|*.dylib|*.so|*.cu|*.hip|*.c|*.cc|*.cpp)
      return 0
      ;;
  esac
  return 1
}

append_xcompiler_flags() {
  local flag_name="$1"
  local raw="$2"
  local -a parts=()
  local -a subparts=()
  local -a nvcc_keep=()
  local tok="" sub=""
  IFS=',' read -r -a parts <<< "$raw"
  if (( ${#parts[@]} > 0 )); then
    for tok in "${parts[@]}"; do
      if [[ -z "$tok" ]]; then
        continue
      fi
      # Split whitespace-separated flags inside a single -Xcompiler "..." argument (used by ggml-cuda).
      read -r -a subparts <<< "$tok"
      (( ${#subparts[@]} > 0 )) || continue
      for sub in "${subparts[@]}"; do
        [[ -n "$sub" ]] || continue
        host_extra_args+=("$sub")
        xcompiler_probe_args+=("$sub")
        if (( xcompiler_skip_next_nvcc )); then
          xcompiler_skip_next_nvcc=0
          continue
        fi
        case "$sub" in
          -isysroot|-arch|-iframework|-F)
            xcompiler_skip_next_nvcc=1
            continue
            ;;
        esac
        if ! is_macos_only_host_flag "$sub"; then
          nvcc_keep+=("$sub")
        fi
      done
    done
  fi
  if (( ${#nvcc_keep[@]} > 0 )); then
    local joined=""
    local k=""
    for k in "${nvcc_keep[@]}"; do
      if [[ -n "$joined" ]]; then
        joined+=",${k}"
      else
        joined="$k"
      fi
    done
    nvcc_extra_args+=("$flag_name" "$joined")
  fi
}

append_opt_flag() {
  local level="$1"
  local full="-O${level}"
  host_extra_args+=("$full")
  case "$level" in
    s|fast|z)
      nvcc_extra_args+=("-O3")
      ;;
    *)
      nvcc_extra_args+=("$full")
      ;;
  esac
  saw_opt=1
}

resolve_cuda_version_tuple() {
  local arch="$1"
  local sysroot="$2"
  if [[ -f "$sysroot/include/cuda_runtime_api.h" ]]; then
    local ver_num=""
    ver_num="$(awk '/^#define[[:space:]]+CUDART_VERSION[[:space:]]+[0-9]+/ { print $3; exit }' \
      "$sysroot/include/cuda_runtime_api.h" 2>/dev/null || true)"
    if [[ "$ver_num" =~ ^[0-9]+$ ]] && (( ver_num >= 1000 )); then
      local maj=$((ver_num / 1000))
      local min=$(((ver_num % 1000) / 10))
      local patch=$((ver_num % 10))
      printf '%d %d %d\n' "$maj" "$min" "$patch"
      return 0
    fi
  fi
  if [[ "$arch" == sm_120* ]]; then
    printf '13 0 3\n'
  else
    printf '12 8 1\n'
  fi
}

print_cmake_nvcc_verbose() {
  local pfx="$1"
  local sysroot="$2"
  printf '#$ PATH=%s\n' "$PATH"
  printf '#$ TOP=%s\n' "$pfx"
  printf '#$ NVVMIR_LIBRARY_DIR=%s/nvvm/libdevice\n' "$sysroot"
  printf '#$ INCLUDES="-I%s/include"\n' "$sysroot"
  # Quoted like nvcc's own output; CMake finds the host link line by searching for this exact
  # LIBRARIES value, so the CMakeCUDACompilerId verbose link line repeats it verbatim.
  printf '#$ LIBRARIES="-L%s/lib"\n' "$pfx"
}

prefix_early="$(resolve_prefix)"
sysroot_early="$(resolve_cuda_sysroot "$prefix_early")"
sysroot_inc_abs=""
if [[ -d "${sysroot_early}/include" ]]; then
  sysroot_inc_abs="$(abspath "${sysroot_early}/include")"
fi

is_sysroot_include() {
  [[ -n "$sysroot_inc_abs" ]] || return 1
  local a
  a="$(abspath "$1")"
  [[ "$a" == "$sysroot_inc_abs" || "$a" == "$sysroot_inc_abs/cccl" ]]
}
OPTF_SENTINEL="__macnv_nvcc_options_file_end__"

# Appends the shell-style tokens of an nvcc options file to expanded_args. A missing file,
# unreadable file or unbalanced quote aborts; the trailing sentinel proves the tokenizer ran to
# completion, because a process substitution's exit status is not observable.
expand_options_file() {
  local opt_file="$1"
  local -a toks=()
  local tok=""
  local n=0 i=0
  if [[ ! -f "$opt_file" ]]; then
    echo "macnv-nvcc: options file not found: $opt_file" >&2
    exit 1
  fi
  while IFS= read -r -d '' tok; do
    toks+=("$tok")
  done < <(python3 -c 'import shlex, sys
path, sentinel = sys.argv[1], sys.argv[2]
try:
    with open(path, "r", encoding="utf-8") as fh:
        toks = shlex.split(fh.read())
except (OSError, UnicodeDecodeError, ValueError) as exc:
    sys.stderr.write("macnv-nvcc: cannot parse options file %s: %s\n" % (path, exc))
    sys.exit(1)
for t in toks + [sentinel]:
    sys.stdout.write(t + "\0")
' "$opt_file" "$OPTF_SENTINEL")
  n=${#toks[@]}
  if (( n == 0 )) || [[ "${toks[n - 1]}" != "$OPTF_SENTINEL" ]]; then
    echo "macnv-nvcc: failed to read options file: $opt_file" >&2
    exit 1
  fi
  for ((i = 0; i < n - 1; i++)); do
    expanded_args+=("${toks[$i]}")
  done
}

expanded_args=()
expect_optf=0
for _raw_arg in "$@"; do
  if (( expect_optf )); then
    expect_optf=0
    expand_options_file "$_raw_arg"
    continue
  fi
  case "$_raw_arg" in
    --options-file|-optf)
      expect_optf=1
      ;;
    --options-file=*|-optf=*)
      expand_options_file "${_raw_arg#*=}"
      ;;
    @*)
      if [[ -f "${_raw_arg#@}" ]]; then
        expand_options_file "${_raw_arg#@}"
      else
        expanded_args+=("$_raw_arg")
      fi
      ;;
    *)
      expanded_args+=("$_raw_arg")
      ;;
  esac
done
if (( expect_optf )); then
  echo "macnv-nvcc: missing file after --options-file" >&2
  exit 1
fi
if (( ${#expanded_args[@]} == 0 )); then
  usage >&2
  exit 1
fi

for arg in "${expanded_args[@]}"; do
  if [[ -n "$expect_arg" ]]; then
    case "$expect_arg" in
      out)
        out_path="$arg"
        ;;
      arch)
        explicit_arch="$arg"
        ;;
      inc)
        host_extra_args+=("-I${arg}")
        if ! is_sysroot_include "$arg"; then
          register_path_arg "$arg" 1
          nvcc_extra_args+=("-I${REGISTERED_PATH}")
        fi
        ;;
      isystem)
        host_extra_args+=("-isystem" "$arg")
        if ! is_sysroot_include "$arg"; then
          register_path_arg "$arg" 1
          nvcc_extra_args+=("-isystem" "${REGISTERED_PATH}")
        fi
        ;;
      def)
        nvcc_extra_args+=("-D${arg}")
        host_extra_args+=("-D${arg}")
        ;;
      undef)
        nvcc_extra_args+=("-U${arg}")
        host_extra_args+=("-U${arg}")
        ;;
      opt)
        append_opt_flag "$arg"
        ;;
      std)
        nvcc_extra_args+=("-std=${arg}")
        host_extra_args+=("-std=${arg}")
        saw_std=1
        ;;
      x)
        nvcc_extra_args+=("-x" "$arg")
        saw_x=1
        ;;
      xcompiler)
        append_xcompiler_flags "$pending_flag" "$arg"
        ;;
      nvcc_pair)
        nvcc_extra_args+=("$pending_flag" "$arg")
        ;;
      host_pair)
        host_extra_args+=("$pending_flag" "$arg")
        ;;
      drop_pair)
        ;;
      link_pair)
        link_flags+=("$pending_flag" "$arg")
        ;;
    esac
    if (( pair_fwd )); then
      compile_fwd_args+=("$arg")
    fi
    expect_arg=""
    pending_flag=""
    continue
  fi

  if is_link_only_arg "$arg"; then
    pair_fwd=0
  else
    pair_fwd=1
    compile_fwd_args+=("$arg")
  fi

  case "$arg" in
    -h|--help)
      usage
      exit 0
      ;;
    -V|--version)
      saw_version=1
      ;;
    -v|--verbose)
      saw_v=1
      ;;
    __cmake_determine_cuda)
      saw_cmake_determine=1
      ;;
    --print-arch)
      print_arch=1
      ;;
    --dry-run)
      dry_run=1
      ;;
    -dlink|--device-link)
      saw_dlink=1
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
    -c|--compile)
      saw_c=1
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
      inc_dir="${arg#-I}"
      host_extra_args+=("$arg")
      if ! is_sysroot_include "$inc_dir"; then
        register_path_arg "$inc_dir" 1
        nvcc_extra_args+=("-I${REGISTERED_PATH}")
      fi
      ;;
    -isystem)
      expect_arg="isystem"
      ;;
    -isystem=*)
      isys_dir="${arg#*=}"
      host_extra_args+=("-isystem" "$isys_dir")
      if ! is_sysroot_include "$isys_dir"; then
        register_path_arg "$isys_dir" 1
        nvcc_extra_args+=("-isystem" "${REGISTERED_PATH}")
      fi
      ;;
    -D)
      expect_arg="def"
      ;;
    -D*)
      nvcc_extra_args+=("$arg")
      host_extra_args+=("$arg")
      ;;
    -U)
      expect_arg="undef"
      ;;
    -U*)
      nvcc_extra_args+=("$arg")
      host_extra_args+=("$arg")
      ;;
    -O)
      expect_arg="opt"
      ;;
    -O*)
      append_opt_flag "${arg#-O}"
      ;;
    -x)
      expect_arg="x"
      ;;
    -std=*|--std=*)
      nvcc_extra_args+=("$arg")
      host_extra_args+=("-std=${arg#*=}")
      saw_std=1
      ;;
    -std|--std)
      expect_arg="std"
      ;;
    -Xcompiler=*|--compiler-options=*)
      append_xcompiler_flags "${arg%%=*}" "${arg#*=}"
      ;;
    -Xcompiler,*)
      append_xcompiler_flags "-Xcompiler" "${arg#-Xcompiler,}"
      ;;
    -Xcompiler|--compiler-options)
      expect_arg="xcompiler"
      pending_flag="$arg"
      ;;
    -MD|-MMD|-MP)
      host_extra_args+=("$arg")
      ;;
    -MT|-MQ|-MF|-isysroot|-iframework)
      expect_arg="host_pair"
      pending_flag="$arg"
      ;;
    -ccbin|--compiler-bindir|-compress-mode|--compress-mode)
      expect_arg="drop_pair"
      ;;
    -ccbin=*|--compiler-bindir=*|-compress-mode=*|--compress-mode=*)
      ;;
    -forward-unknown-to-host-compiler|--forward-unknown-to-host-compiler|-allow-unsupported-compiler|--allow-unsupported-compiler)
      nvcc_extra_args+=("$arg")
      ;;
    -gencode=*|--generate-code=*|--ptxas-options=*|-ptxas-options=*|-Xptxas=*|-Xptxas,*|--diag-suppress=*|-diag-suppress=*|-rdc=*|--rdc=*|--relocatable-device-code=*|-maxrregcount=*|--maxrregcount=*)
      nvcc_extra_args+=("$arg")
      ;;
    -gencode|--generate-code|--ptxas-options|-ptxas-options|-Xptxas|--diag-suppress|-diag-suppress|--relocatable-device-code|-rdc|-maxrregcount|--maxrregcount)
      expect_arg="nvcc_pair"
      pending_flag="$arg"
      ;;
    --use_fast_math|-use_fast_math|--expt-relaxed-constexpr|-expt-relaxed-constexpr|--expt-extended-lambda|-expt-extended-lambda|--extended-lambda|-extended-lambda|-lineinfo|--lineinfo|-G|--device-debug|-fatbin|--fatbin|-ptx|--ptx|-dc|--device-c|-dw|--device-w)
      nvcc_extra_args+=("$arg")
      ;;
    -L|-l|-Xlinker|-framework)
      expect_arg="link_pair"
      pending_flag="$arg"
      ;;
    -L*|-l*|-Wl,*|-Xlinker=*|-F*)
      link_flags+=("$arg")
      ;;
    -fPIC|-fpic|-fPIE|-fpie|-fno-*|-fvisibility=*|-ffast-math|-pthread|-W*|-mmacosx-version-min=*|-mcpu=*|-march=*)
      host_extra_args+=("$arg")
      ;;
    -w|-g|-g0|-g1|-g2|-g3)
      nvcc_extra_args+=("$arg")
      host_extra_args+=("$arg")
      ;;
    .c)
      # ggml-cuda probes host compiler via `nvcc .c -Xcompiler --version`
      ;;
    *.o|*.a|*.dylib|*.so)
      link_inputs+=("$arg")
      saw_link_obj=1
      ;;
    *.cu|*.hip|*.c|*.cc|*.cpp)
      if [[ "$(basename "$arg")" == CMakeCUDACompilerId.* ]]; then
        saw_cmake_compiler_id=1
        host_inputs+=("$arg")
        saw_input=1
      else
        register_path_arg "$arg" 0
        nvcc_extra_args+=("$REGISTERED_PATH")
        host_inputs+=("$arg")
        saw_input=1
      fi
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

# Handle `macnv-nvcc .c -Xcompiler --version` / `-dumpfullversion` host-compiler probes.
if (( ! saw_input && ! saw_link_obj && ${#xcompiler_probe_args[@]} > 0 )); then
  for _xa in "${xcompiler_probe_args[@]}"; do
    case "$_xa" in
      --version|-dumpversion|-dumpfullversion)
        host_cxx="$(resolve_host_cxx)"
        exec "$host_cxx" "${xcompiler_probe_args[@]}"
        ;;
    esac
  done
fi

if (( saw_version )); then
  read -r _maj _min _patch <<< "$(resolve_cuda_version_tuple "$resolved_arch" "$sysroot_early")"
  printf 'nvcc: NVIDIA (R) Cuda compiler driver\n'
  printf 'Copyright (c) 2005-2025 NVIDIA Corporation\n'
  printf 'Built on macnv-nvcc\n'
  printf 'Cuda compilation tools, release %s.%s, V%s.%s.%s\n' "$_maj" "$_min" "$_maj" "$_min" "$_patch"
  printf 'Build cuda_%s.%s.r%s.%s/compiler.macnv\n' "$_maj" "$_min" "$_maj" "$_min"
  exit 0
fi

if (( saw_cmake_determine )); then
  print_cmake_nvcc_verbose "$prefix_early" "$sysroot_early"
  exit 0
fi

if (( saw_dlink )); then
  if [[ -z "$out_path" ]]; then
    echo "macnv-nvcc: missing required -o <output> for -dlink" >&2
    exit 1
  fi
  host_cxx="$(resolve_host_cxx)"
  out_abs="$(abspath "$out_path")"
  macos_sdk="$(resolve_macos_sdk)"
  dlink_cmd=("$host_cxx" -mmacosx-version-min=15.0 -x c -c /dev/null -o "$out_abs")
  if [[ -n "$macos_sdk" ]]; then
    dlink_cmd+=(-isysroot "$macos_sdk")
  fi
  if (( dry_run )); then
    print_dry_run_cmd "[dlink]" "${dlink_cmd[@]}"
    exit 0
  fi
  mkdir -p "$(dirname "$out_abs")"
  exec "${dlink_cmd[@]}"
fi

if (( saw_cmake_compiler_id )); then
  host_cxx="$(resolve_host_cxx)"
  macos_sdk="$(resolve_macos_sdk)"
  read -r _maj _min _patch <<< "$(resolve_cuda_version_tuple "$resolved_arch" "$sysroot_early")"
  id_out="${out_path:-a.out}"
  if (( saw_v )); then
    print_cmake_nvcc_verbose "$prefix_early" "$sysroot_early"
    printf '#$ ptxas -arch compute_%s\n' "${resolved_arch#sm_}"
    printf '#$ %s -o %s "-L%s/lib" -lcudart -lcuda\n' \
      "$(shell_quote "$host_cxx")" "$(shell_quote "$id_out")" "$prefix_early"
  fi
  id_out_abs="$(abspath "$id_out")"
  id_cmd=(
    "$host_cxx" -mmacosx-version-min=15.0 -x c++
    -D__NVCC__ -D__CUDACC__
    "-D__CUDACC_VER_MAJOR__=${_maj}"
    "-D__CUDACC_VER_MINOR__=${_min}"
    "-D__CUDACC_VER_BUILD__=${_patch}"
  )
  if [[ -n "$macos_sdk" ]]; then
    id_cmd+=(-isysroot "$macos_sdk")
  fi
  if (( saw_c )); then
    id_cmd+=(-c)
  fi
  if (( ${#host_inputs[@]} > 0 )); then
    id_cmd+=("${host_inputs[@]}")
  fi
  id_cmd+=(-o "$id_out_abs")
  if (( dry_run )); then
    print_dry_run_cmd "[host]" "${id_cmd[@]}"
    exit 0
  fi
  mkdir -p "$(dirname "$id_out_abs")"
  exec "${id_cmd[@]}"
fi

# Host executable link mode (e.g. CMakeTestCUDACompiler linking .cu.o -> executable).
want_link_mode=0
if (( ! saw_c && ! saw_cubin )); then
  if (( saw_link_obj )); then
    want_link_mode=1
  elif (( saw_input )) && [[ -n "$out_path" ]]; then
    case "$out_path" in
      *.cubin|*.o|*.fatbin|*.ptx) ;;
      *) want_link_mode=1 ;;
    esac
  fi
fi
if (( want_link_mode )); then
  host_cxx="$(resolve_host_cxx)"
  macos_sdk="$(resolve_macos_sdk)"
  link_out_abs="$(abspath "${out_path:-a.out}")"
  # The linker runs as a child (never exec) so this trap removes the temporary objects.
  link_tmp_dir=""
  trap 'if [[ -n "$link_tmp_dir" ]]; then rm -rf "$link_tmp_dir"; fi' EXIT
  compiled_objs=()
  if (( ${#host_inputs[@]} > 0 )); then
    if (( dry_run )); then
      obj_dir="/tmp/macnv-nvcc-link.XXXXXX"
    else
      link_tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/macnv-nvcc-link.XXXXXX")"
      obj_dir="$link_tmp_dir"
    fi
    obj_idx=0
    for _src in "${host_inputs[@]}"; do
      _obj="${obj_dir}/obj_${obj_idx}.o"
      sub_cmd=("$0")
      if (( dry_run )); then
        sub_cmd+=(--dry-run)
      fi
      sub_cmd+=(-c "-arch=${resolved_arch}")
      if (( ${#compile_fwd_args[@]} > 0 )); then
        sub_cmd+=("${compile_fwd_args[@]}")
      fi
      sub_cmd+=("$_src" -o "$_obj")
      "${sub_cmd[@]}"
      compiled_objs+=("$_obj")
      obj_idx=$((obj_idx + 1))
    done
  fi
  link_cmd=("$host_cxx" -mmacosx-version-min=15.0)
  if [[ -n "$macos_sdk" ]]; then
    link_cmd+=(-isysroot "$macos_sdk")
  fi
  if (( ${#compiled_objs[@]} > 0 )); then
    link_cmd+=("${compiled_objs[@]}")
  fi
  if (( ${#link_inputs[@]} > 0 )); then
    link_cmd+=("${link_inputs[@]}")
  fi
  if (( ${#link_flags[@]} > 0 )); then
    for _lf in "${link_flags[@]}"; do
      case "$_lf" in
        -lcudadevrt|-lcudart_static) continue ;;
        *) link_cmd+=("$_lf") ;;
      esac
    done
  fi
  link_cmd+=("-L${prefix_early}/lib" "-Wl,-rpath,${prefix_early}/lib" -lcudart -lcuda -o "$link_out_abs")
  if (( dry_run )); then
    print_dry_run_cmd "[link]" "${link_cmd[@]}"
    exit 0
  fi
  mkdir -p "$(dirname "$link_out_abs")"
  link_rc=0
  "${link_cmd[@]}" || link_rc=$?
  exit "$link_rc"
fi

if (( ! saw_input )); then
  echo "macnv-nvcc: missing required input file (.cu/.hip)" >&2
  exit 1
fi
if [[ -z "$out_path" ]]; then
  echo "macnv-nvcc: missing required -o <output>" >&2
  exit 1
fi

split_mode=0
if (( saw_c )) || [[ "$out_path" == *.o && "$saw_cubin" -eq 0 ]]; then
  split_mode=1
fi

cmd_args=()
if (( ! saw_x )); then
  cmd_args+=("-x" "cu")
fi
if (( split_mode )); then
  arch_num="${resolved_arch#sm_}"
  cmd_args+=("--fatbin" "-compress-mode=none" "-gencode" "arch=compute_${arch_num},code=${resolved_arch}")
else
  cmd_args+=("-cubin" "-arch=${resolved_arch}")
fi
if (( ! saw_std )); then
  cmd_args+=("-std=c++17")
fi
if (( ! saw_opt )); then
  cmd_args+=("-O3")
fi
if (( ${#nvcc_extra_args[@]} > 0 )); then
  cmd_args+=("${nvcc_extra_args[@]}")
fi

out_abs="$(abspath "$out_path")"
out_dir="$(dirname "$out_abs")"
out_base="$(basename "$out_abs")"

host_cxx=""
prefix=""
cuda_sysroot=""
macos_sdk=""
fatbin_dir=""
fatbin_tmp=""
host_cmd=()

if (( split_mode )); then
  host_cxx="$(resolve_host_cxx)"
  prefix="$(resolve_prefix)"
  cuda_sysroot="$(resolve_cuda_sysroot "$prefix")"
  macos_sdk="$(resolve_macos_sdk)"

  if (( dry_run )); then
    fatbin_tmp="/tmp/macnv-nvcc.XXXXXX/device.fatbin"
  else
    fatbin_dir="$(mktemp -d "${TMPDIR:-/tmp}/macnv-nvcc-fatbin.XXXXXX")"
    fatbin_tmp="${fatbin_dir}/device.fatbin"
  fi

  host_cmd=(
    "$host_cxx"
    -x cuda
    --cuda-host-only
    "--offload-arch=${resolved_arch}"
    "--cuda-path=${cuda_sysroot}"
    -nocudalib
    -Wno-unknown-cuda-version
  )
  if [[ -n "$macos_sdk" ]]; then
    host_cmd+=(-isysroot "$macos_sdk")
  fi
  host_cmd+=("-I${prefix}/include" -D__CORRECT_ISO_CPP_STRING_H_PROTO)
  if [[ -d "${cuda_sysroot}/include/cccl" ]]; then
    host_cmd+=("-I${cuda_sysroot}/include/cccl")
  fi
  if (( ! saw_std )); then
    host_cmd+=("-std=c++17")
  fi
  if (( ! saw_opt )); then
    host_cmd+=("-O2")
  fi
  if (( ${#host_extra_args[@]} > 0 )); then
    host_cmd+=("${host_extra_args[@]}")
  fi
  read -r _cuda_maj _cuda_min _cuda_patch <<< "$(resolve_cuda_version_tuple "$resolved_arch" "$cuda_sysroot")"
  # Restore the CUDA SDK version after Darwin's -target-sdk-version=<macOS> so Clang emits
  # CUDA 9.2+ __cudaPushCallConfiguration instead of the obsolete CUDA 7 cudaConfigureCall.
  host_cmd+=(
    -Xclang "-target-sdk-version=${_cuda_maj}.${_cuda_min}"
    -Xclang -fcuda-include-gpubinary
    -Xclang "$fatbin_tmp"
    -c "${host_inputs[@]}"
    -o "$out_abs"
  )
fi

local_tmp=""
stage_dir=""
remote_dir=""
ssh_opts=()
# shellcheck disable=SC2329
cleanup_all() {
  if [[ -n "${local_tmp:-}" && -f "$local_tmp" ]]; then
    rm -f "$local_tmp"
  fi
  if [[ -n "${fatbin_dir:-}" && -d "$fatbin_dir" ]]; then
    rm -rf "$fatbin_dir"
  fi
  if [[ -n "${stage_dir:-}" && -d "$stage_dir" ]]; then
    rm -rf "$stage_dir"
  fi
  if [[ -n "${remote_dir:-}" && -n "${MACNV_NVCC_SSH:-}" ]]; then
    # shellcheck disable=SC2029
    ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "rm -rf '$remote_dir'" >/dev/null 2>&1 || true
  fi
}
trap cleanup_all EXIT

print_host_dry_run() {
  print_dry_run_cmd "[host]" "${host_cmd[@]}"
}

run_host_pass() {
  mkdir -p "$out_dir"
  if ! "${host_cmd[@]}"; then
    if [[ ! -f "${cuda_sysroot}/include/cuda_runtime.h" ]]; then
      echo "macnv-nvcc: hint: CUDA sysroot headers not found at ${cuda_sysroot}; run fetch-cuda-headers.sh" >&2
    fi
    return 1
  fi
}

if [[ -n "${MACNV_NVCC_SSH:-}" ]]; then
  nvcc_remote="${MACNV_NVCC_REMOTE_BIN:-nvcc}"
  ctl_dir="/tmp/macnv-nvcc-$(id -u)"
  if (( ! dry_run )); then
    mkdir -p "$ctl_dir"
    chmod 0700 "$ctl_dir"
  fi
  ssh_opts=(
    -o ControlMaster=auto
    -o ControlPersist=60
    -o "ControlPath=${ctl_dir}/c-%C"
  )
  quoted_args=""
  for a in "${cmd_args[@]}"; do
    quoted_args+=" $(shell_quote "$a")"
  done

  if (( dry_run )); then
    if (( split_mode )); then
      printf '[device] ssh'
      for o in "${ssh_opts[@]}"; do
        printf ' %s' "$(shell_quote "$o")"
      done
      printf ' %s %s\n' \
        "$(shell_quote "$MACNV_NVCC_SSH")" \
        "$(shell_quote "cd /tmp/macnv-nvcc.XXXXXX && ${nvcc_remote}${quoted_args} -o /tmp/macnv-nvcc.XXXXXX/out.fatbin")"
      print_host_dry_run
    else
      printf 'ssh'
      for o in "${ssh_opts[@]}"; do
        printf ' %s' "$(shell_quote "$o")"
      done
      printf ' %s %s\n' \
        "$(shell_quote "$MACNV_NVCC_SSH")" \
        "$(shell_quote "cd /tmp/macnv-nvcc.XXXXXX && ${nvcc_remote}${quoted_args} -o /tmp/macnv-nvcc.XXXXXX/out.cubin")"
    fi
    exit 0
  fi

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

  if (( split_mode )); then
    # shellcheck disable=SC2029
    ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" \
      "cd '$remote_dir' && ${nvcc_remote}${quoted_args} -o '$remote_dir/out.fatbin'"
    # shellcheck disable=SC2029
    ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "cat '$remote_dir/out.fatbin'" > "$fatbin_tmp"
    run_host_pass
  else
    mkdir -p "$out_dir"
    local_tmp="${out_abs}.tmp.$$"
    # shellcheck disable=SC2029
    ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" \
      "cd '$remote_dir' && ${nvcc_remote}${quoted_args} -o '$remote_dir/out.cubin'"
    # shellcheck disable=SC2029
    ssh "${ssh_opts[@]}" "$MACNV_NVCC_SSH" "cat '$remote_dir/out.cubin'" > "$local_tmp"
    chmod 0644 "$local_tmp"
    mv -f "$local_tmp" "$out_abs"
    local_tmp=""
  fi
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

run_args=(run --rm)
if [[ "$(basename "$container_bin")" == "docker" ]]; then
  run_args+=(--entrypoint=)
fi
if [[ -n "${MACNV_CUDA_PLATFORM:-}" ]]; then
  run_args+=("--platform=${MACNV_CUDA_PLATFORM}")
fi

if (( split_mode )); then
  device_mount_dir="${fatbin_dir:-/tmp/macnv-nvcc.XXXXXX}"
  device_out_name="device.fatbin"
  run_args+=(-v "${device_mount_dir}:/out:rw")
else
  local_tmp="${out_abs}.tmp.$$"
  tmp_name="${out_base}.tmp.$$"
  run_args+=(-v "$out_dir:/out:rw")
  device_out_name="$tmp_name"
fi

for ((i = 0; i < ${#stage_host_paths[@]}; i++)); do
  run_args+=(-v "${stage_host_paths[$i]}:/work/${stage_rel_names[$i]}:ro")
done
run_args+=(
  -w /work
  "$cuda_image"
  nvcc "${cmd_args[@]}" -o "/out/${device_out_name}"
)

if (( dry_run )); then
  if (( split_mode )); then
    printf '[device] %s' "$(shell_quote "$container_bin")"
    for a in "${run_args[@]}"; do
      printf ' %s' "$(shell_quote "$a")"
    done
    printf '\n'
    print_host_dry_run
  else
    printf '%s' "$(shell_quote "$container_bin")"
    for a in "${run_args[@]}"; do
      printf ' %s' "$(shell_quote "$a")"
    done
    printf '\n'
  fi
  exit 0
fi

if (( split_mode )); then
  "$container_bin" "${run_args[@]}"
  run_host_pass
else
  mkdir -p "$out_dir"
  "$container_bin" "${run_args[@]}"
  chmod 0644 "$local_tmp"
  mv -f "$local_tmp" "$out_abs"
  local_tmp=""
fi
