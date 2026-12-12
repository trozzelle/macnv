#!/usr/bin/env bash
#
# tests/test_macnv_nvcc.sh — offline unit tests for scripts/macnv-nvcc.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
NVCC_SCRIPT="$REPO_ROOT/scripts/macnv-nvcc.sh"
FETCH_SCRIPT="$REPO_ROOT/scripts/fetch-cuda-headers.sh"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/test-macnv-nvcc.XXXXXX")"
cleanup() {
  rm -rf "$TMP_ROOT"
}
trap cleanup EXIT

STUB_BIN="$TMP_ROOT/bin"
mkdir -p "$STUB_BIN"

cat > "$STUB_BIN/macnv-stat" <<'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" == "--sm-arch" ]]; then
  printf '%s\n' "${FAKE_STAT_ARCH:-sm_86}"
  exit 0
fi
exit 1
EOF
chmod +x "$STUB_BIN/macnv-stat"

for tool in ssh container docker; do
  cat > "$STUB_BIN/$tool" <<EOF
#!/usr/bin/env bash
echo "unexpected invocation of stub $tool: \$*" >&2
exit 99
EOF
  chmod +x "$STUB_BIN/$tool"
done

SAMPLE_CU="$TMP_ROOT/kernel.cu"
cat > "$SAMPLE_CU" <<'EOF'
extern "C" __global__ void noop(void) {}
EOF
OUT_CUBIN="$TMP_ROOT/out/kernel.cubin"

PASS=0
FAIL=0

assert_eq() {
  local label="$1"
  local got="$2"
  local want="$3"
  if [[ "$got" == "$want" ]]; then
    PASS=$((PASS + 1))
  else
    printf 'FAIL [%s]: got %q, want %q\n' "$label" "$got" "$want" >&2
    FAIL=$((FAIL + 1))
  fi
}

assert_contains() {
  local label="$1"
  local haystack="$2"
  local needle="$3"
  if [[ "$haystack" == *"$needle"* ]]; then
    PASS=$((PASS + 1))
  else
    printf 'FAIL [%s]: expected %q in:\n%s\n' "$label" "$needle" "$haystack" >&2
    FAIL=$((FAIL + 1))
  fi
}

assert_not_contains() {
  local label="$1"
  local haystack="$2"
  local needle="$3"
  if [[ "$haystack" != *"$needle"* ]]; then
    PASS=$((PASS + 1))
  else
    printf 'FAIL [%s]: did not expect %q in:\n%s\n' "$label" "$needle" "$haystack" >&2
    FAIL=$((FAIL + 1))
  fi
}

assert_fails() {
  local label="$1"
  shift
  if "$@" >/dev/null 2>&1; then
    printf 'FAIL [%s]: expected non-zero exit\n' "$label" >&2
    FAIL=$((FAIL + 1))
  else
    PASS=$((PASS + 1))
  fi
}

# 1. --print-arch priority: explicit > MACNV_CUDA_ARCH > macnv-stat
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" FAKE_STAT_ARCH=sm_86 \
  "$NVCC_SCRIPT" --print-arch)"
assert_eq "print-arch from macnv-stat" "$got" "sm_86"

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" FAKE_STAT_ARCH=sm_86 MACNV_CUDA_ARCH=sm_89 \
  "$NVCC_SCRIPT" --print-arch)"
assert_eq "print-arch env overrides macnv-stat" "$got" "sm_89"

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" FAKE_STAT_ARCH=sm_86 MACNV_CUDA_ARCH=sm_89 \
  "$NVCC_SCRIPT" --gpu-architecture=sm_120 --print-arch)"
assert_eq "print-arch explicit --gpu-architecture overrides env" "$got" "sm_120"

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" FAKE_STAT_ARCH=sm_89 MACNV_CUDA_ARCH=sm_120 \
  "$NVCC_SCRIPT" -arch sm_86 --print-arch)"
assert_eq "print-arch explicit -arch SPACE overrides env" "$got" "sm_86"

# 2. --dry-run SSH path: /tmp ControlPath and -cubin -arch=sm_86
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" MACNV_NVCC_SSH=dev@gpu-box \
  "$NVCC_SCRIPT" --dry-run -cubin -arch=sm_86 "$SAMPLE_CU" -o "$OUT_CUBIN")"
assert_contains "ssh dry-run uses ssh" "$got" "ssh "
assert_contains "ssh dry-run uses /tmp ControlPath" "$got" "ControlPath=/tmp/"
assert_contains "ssh dry-run passes -cubin" "$got" "-cubin"
assert_contains "ssh dry-run passes -arch=sm_86" "$got" "-arch=sm_86"

# 3. --dry-run container > docker preference and CUDA image selection
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  "$NVCC_SCRIPT" --dry-run -arch=sm_86 "$SAMPLE_CU" -o "$OUT_CUBIN")"
assert_contains "container preferred over docker" "$got" "$STUB_BIN/container"
assert_contains "sm_86 selects cuda 12.8.1 image" "$got" "nvidia/cuda:12.8.1-devel-ubuntu24.04"

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  "$NVCC_SCRIPT" --dry-run -arch=sm_120 "$SAMPLE_CU" -o "$OUT_CUBIN")"
assert_contains "sm_120 selects cuda 13.0.3 image" "$got" "nvidia/cuda:13.0.3-devel-ubuntu24.04"

# Fallback to docker when container is absent
DOCKER_ONLY_BIN="$TMP_ROOT/docker-only-bin"
mkdir -p "$DOCKER_ONLY_BIN"
cp "$STUB_BIN/docker" "$DOCKER_ONLY_BIN/docker"
cp "$STUB_BIN/macnv-stat" "$DOCKER_ONLY_BIN/macnv-stat"
got="$(env -i PATH="$DOCKER_ONLY_BIN:/usr/bin:/bin" \
  "$NVCC_SCRIPT" --dry-run -arch=sm_86 "$SAMPLE_CU" -o "$OUT_CUBIN")"
assert_contains "falls back to docker when container absent" "$got" "$DOCKER_ONLY_BIN/docker"

# 4. Error exit on missing input or missing -o
assert_fails "missing input file exits non-zero" \
  env -i PATH="$STUB_BIN:/usr/bin:/bin" "$NVCC_SCRIPT" --dry-run -o "$OUT_CUBIN"
assert_fails "missing -o exits non-zero" \
  env -i PATH="$STUB_BIN:/usr/bin:/bin" "$NVCC_SCRIPT" --dry-run "$SAMPLE_CU"
assert_fails "no args exits non-zero" \
  env -i PATH="$STUB_BIN:/usr/bin:/bin" "$NVCC_SCRIPT"

# 5. Phase 2 split -c mode --dry-run (container + SSH)
INC_DIR="$TMP_ROOT/user_inc"
SYS_INC_DIR="$TMP_ROOT/user_sys_inc"
SYSROOT_DIR="$TMP_ROOT/cuda-sysroot"
SDK_DIR="$TMP_ROOT/MacOSX.sdk"
OUT_OBJ="$TMP_ROOT/out/kernel.o"
mkdir -p "$INC_DIR" "$SYS_INC_DIR" "$SYSROOT_DIR/include" "$SYSROOT_DIR/bin" "$SDK_DIR"

FAKE_CXX="$TMP_ROOT/fake-clang++"
cat > "$FAKE_CXX" <<'EOF'
#!/usr/bin/env bash
echo "unexpected invocation of fake clang++: $*" >&2
exit 98
EOF
chmod +x "$FAKE_CXX"

split_args=(
  --dry-run -c -arch=sm_89
  -I"$INC_DIR" -isystem "$SYS_INC_DIR" -DFOO=1 -UBAR -O2 -std=c++20 -fPIC -g -Wall
  -Xcompiler "-fno-rtti,-Wextra"
  --use_fast_math --expt-relaxed-constexpr --expt-extended-lambda
  -gencode "arch=compute_89,code=sm_89" "--generate-code=arch=compute_89,code=sm_89"
  -lineinfo --ptxas-options=-v -Xptxas -v --diag-suppress=177
  -rdc=true --relocatable-device-code=true -maxrregcount=64
  "$SAMPLE_CU" -o "$OUT_OBJ"
)

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  MACNV_HOST_CXX="$FAKE_CXX" MACNV_CUDA_SYSROOT="$SYSROOT_DIR" MACNV_MACOS_SDK="$SDK_DIR" \
  "$NVCC_SCRIPT" "${split_args[@]}")"
device_line="$(printf '%s\n' "$got" | sed -n '1p')"
host_line="$(printf '%s\n' "$got" | sed -n '2p')"

assert_contains "split container dry-run has [device]" "$device_line" "[device] "
assert_contains "split container device has --fatbin" "$device_line" "--fatbin"
assert_contains "split container device has -gencode" "$device_line" "-gencode arch=compute_89,code=sm_89"
assert_contains "split container device preserves --use_fast_math" "$device_line" "--use_fast_math"
assert_contains "split container device preserves -DFOO=1" "$device_line" "-DFOO=1"

assert_contains "split container dry-run has [host]" "$host_line" "[host] "
assert_contains "split container host uses MACNV_HOST_CXX" "$host_line" "$FAKE_CXX"
assert_contains "split container host has -x cuda" "$host_line" "-x cuda"
assert_contains "split container host has --cuda-host-only" "$host_line" "--cuda-host-only"
assert_contains "split container host has --offload-arch=sm_89" "$host_line" "--offload-arch=sm_89"
assert_contains "split container host has --cuda-path" "$host_line" "--cuda-path=$SYSROOT_DIR"
assert_contains "split container host has -isysroot" "$host_line" "-isysroot $SDK_DIR"
assert_contains "split container host has -I<prefix>/include" "$host_line" "-I$REPO_ROOT/include"
assert_contains "split container host has -fcuda-include-gpubinary" "$host_line" "-Xclang -fcuda-include-gpubinary"
assert_contains "split container host forwards -I" "$host_line" "-I$INC_DIR"
assert_contains "split container host forwards -isystem" "$host_line" "-isystem $SYS_INC_DIR"
assert_contains "split container host forwards -DFOO=1" "$host_line" "-DFOO=1"
assert_contains "split container host forwards -UBAR" "$host_line" "-UBAR"
assert_contains "split container host forwards -O2" "$host_line" "-O2"
assert_contains "split container host forwards -std=c++20" "$host_line" "-std=c++20"
assert_contains "split container host forwards -fPIC" "$host_line" "-fPIC"
assert_contains "split container host forwards -g" "$host_line" " -g "
assert_contains "split container host forwards -Wall" "$host_line" "-Wall"
assert_contains "split container host unwraps -Xcompiler -fno-rtti" "$host_line" "-fno-rtti"
assert_contains "split container host unwraps -Xcompiler -Wextra" "$host_line" "-Wextra"
assert_not_contains "split host filters -Xcompiler itself" "$host_line" "-Xcompiler"
assert_not_contains "split host filters --use_fast_math" "$host_line" "--use_fast_math"
assert_not_contains "split host filters --expt-relaxed-constexpr" "$host_line" "--expt-relaxed-constexpr"
assert_not_contains "split host filters --expt-extended-lambda" "$host_line" "--expt-extended-lambda"
assert_not_contains "split host filters -arch=" "$host_line" " -arch="
assert_not_contains "split host filters -gencode" "$host_line" "-gencode"
assert_not_contains "split host filters --generate-code" "$host_line" "--generate-code"
assert_not_contains "split host filters -lineinfo" "$host_line" "-lineinfo"
assert_not_contains "split host filters --ptxas-options" "$host_line" "--ptxas-options"
assert_not_contains "split host filters -Xptxas" "$host_line" "-Xptxas"
assert_not_contains "split host filters --diag-suppress" "$host_line" "--diag-suppress"
assert_not_contains "split host filters -rdc=" "$host_line" "-rdc="
assert_not_contains "split host filters --relocatable-device-code" "$host_line" "--relocatable-device-code"
assert_not_contains "split host filters -maxrregcount" "$host_line" "-maxrregcount"

# Split SSH --dry-run
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" MACNV_NVCC_SSH=dev@gpu-box \
  MACNV_HOST_CXX="$FAKE_CXX" MACNV_CUDA_SYSROOT="$SYSROOT_DIR" MACNV_MACOS_SDK="$SDK_DIR" \
  "$NVCC_SCRIPT" --dry-run -c -arch=sm_86 -Xcompiler=-fPIC,-Wall --use_fast_math "$SAMPLE_CU" -o "$OUT_OBJ")"
ssh_device_line="$(printf '%s\n' "$got" | sed -n '1p')"
ssh_host_line="$(printf '%s\n' "$got" | sed -n '2p')"
assert_contains "split ssh dry-run has [device] ssh" "$ssh_device_line" "[device] ssh "
assert_contains "split ssh dry-run has --fatbin" "$ssh_device_line" "--fatbin"
assert_contains "split ssh dry-run has -gencode" "$ssh_device_line" "-gencode"
assert_contains "split ssh dry-run has compute_86,code=sm_86" "$ssh_device_line" "arch=compute_86,code=sm_86"
assert_contains "split ssh dry-run has [host]" "$ssh_host_line" "[host] "
assert_contains "split ssh dry-run unwraps -Xcompiler=" "$ssh_host_line" "-fPIC -Wall"
assert_not_contains "split ssh host filters --use_fast_math" "$ssh_host_line" "--use_fast_math"

# -o *.o without -cubin triggers split mode; -cubin -o *.o stays cubin mode
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  MACNV_HOST_CXX="$FAKE_CXX" MACNV_CUDA_SYSROOT="$SYSROOT_DIR" MACNV_MACOS_SDK="$SDK_DIR" \
  "$NVCC_SCRIPT" --dry-run -arch=sm_86 "$SAMPLE_CU" -o "$OUT_OBJ")"
assert_contains "-o *.o without -cubin enters split mode" "$got" "--cuda-host-only"

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  MACNV_HOST_CXX="$FAKE_CXX" MACNV_CUDA_SYSROOT="$SYSROOT_DIR" MACNV_MACOS_SDK="$SDK_DIR" \
  "$NVCC_SCRIPT" --dry-run -cubin -arch=sm_86 "$SAMPLE_CU" -o "$OUT_OBJ")"
assert_contains "-cubin -o *.o stays in cubin mode" "$got" "-cubin"
assert_not_contains "-cubin -o *.o skips host pass" "$got" "--cuda-host-only"

# 6. End-to-end mock split compile with fake MACNV_CONTAINER_BIN + fake MACNV_HOST_CXX
MOCK_CONTAINER="$TMP_ROOT/mock-container"
cat > "$MOCK_CONTAINER" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
out_mount=""
out_arg=""
saw_fatbin=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -v)
      if [[ "$2" == *:/out:rw ]]; then
        out_mount="${2%:/out:rw}"
      fi
      shift 2
      ;;
    -o)
      out_arg="$2"
      shift 2
      ;;
    --fatbin)
      saw_fatbin=1
      shift
      ;;
    *)
      shift
      ;;
  esac
done
[[ "$saw_fatbin" -eq 1 ]] || { echo "mock-container: missing --fatbin" >&2; exit 2; }
[[ -n "$out_mount" && "$out_arg" == /out/* ]] || { echo "mock-container: missing /out mount" >&2; exit 3; }
printf 'MOCK_FATBIN_PAYLOAD' > "${out_mount}/${out_arg#/out/}"
EOF
chmod +x "$MOCK_CONTAINER"

FATBIN_LOG="$TMP_ROOT/fatbin_path.log"
MOCK_CXX="$TMP_ROOT/mock-clang++"
cat > "$MOCK_CXX" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
fatbin=""
out_file=""
saw_host_only=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda-host-only)
      saw_host_only=1
      shift
      ;;
    -Xclang)
      if [[ "${2:-}" != "-fcuda-include-gpubinary" ]]; then
        fatbin="$2"
      fi
      shift 2
      ;;
    -o)
      out_file="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done
[[ "$saw_host_only" -eq 1 ]] || { echo "mock-clang++: missing --cuda-host-only" >&2; exit 2; }
[[ -s "$fatbin" ]] || { echo "mock-clang++: missing fatbin at $fatbin" >&2; exit 3; }
printf '%s\n' "$fatbin" > "$MOCK_FATBIN_LOG"
printf 'MOCK_MACHO_OBJ:%s\n' "$(cat "$fatbin")" > "$out_file"
EOF
chmod +x "$MOCK_CXX"

E2E_OBJ="$TMP_ROOT/e2e/kernel.o"
env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  MACNV_CONTAINER_BIN="$MOCK_CONTAINER" \
  MACNV_HOST_CXX="$MOCK_CXX" \
  MACNV_CUDA_SYSROOT="$SYSROOT_DIR" \
  MACNV_MACOS_SDK="$SDK_DIR" \
  MOCK_FATBIN_LOG="$FATBIN_LOG" \
  "$NVCC_SCRIPT" -c -arch=sm_86 "$SAMPLE_CU" -o "$E2E_OBJ"

assert_eq "e2e split compile writes out.o" "$(cat "$E2E_OBJ")" "MOCK_MACHO_OBJ:MOCK_FATBIN_PAYLOAD"
logged_fatbin="$(cat "$FATBIN_LOG")"
if [[ ! -e "$logged_fatbin" ]]; then
  PASS=$((PASS + 1))
else
  printf 'FAIL [e2e temp fatbin cleaned up]: %s still exists\n' "$logged_fatbin" >&2
  FAIL=$((FAIL + 1))
fi

# Host failure still cleans up temp .fatbin
FAIL_CXX="$TMP_ROOT/fail-clang++"
cat > "$FAIL_CXX" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
fatbin=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -Xclang)
      if [[ "${2:-}" != "-fcuda-include-gpubinary" ]]; then
        fatbin="$2"
      fi
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done
printf '%s\n' "$fatbin" > "$MOCK_FATBIN_LOG"
exit 42
EOF
chmod +x "$FAIL_CXX"
assert_fails "e2e host failure exits non-zero" \
  env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  MACNV_CONTAINER_BIN="$MOCK_CONTAINER" \
  MACNV_HOST_CXX="$FAIL_CXX" \
  MACNV_CUDA_SYSROOT="$SYSROOT_DIR" \
  MACNV_MACOS_SDK="$SDK_DIR" \
  MOCK_FATBIN_LOG="$FATBIN_LOG" \
  "$NVCC_SCRIPT" -c -arch=sm_86 "$SAMPLE_CU" -o "$TMP_ROOT/e2e/fail.o"
logged_fail_fatbin="$(cat "$FATBIN_LOG")"
if [[ ! -e "$logged_fail_fatbin" ]]; then
  PASS=$((PASS + 1))
else
  printf 'FAIL [host failure cleans up temp fatbin]: %s still exists\n' "$logged_fail_fatbin" >&2
  FAIL=$((FAIL + 1))
fi

# 7. fetch-cuda-headers.sh tests
SRC_CUDA_INC="$TMP_ROOT/src-cuda-inc"
mkdir -p "$SRC_CUDA_INC/crt"
printf '/* cuda_runtime.h */\n' > "$SRC_CUDA_INC/cuda_runtime.h"
printf '/* cublas_v2.h */\n' > "$SRC_CUDA_INC/cublas_v2.h"
printf '/* target_hdr.h */\n' > "$SRC_CUDA_INC/crt/real.h"
ln -s "crt/real.h" "$SRC_CUDA_INC/linked.h"

STAGE_PREFIX="$TMP_ROOT/stage-prefix"
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  MACNV_CUDA_INCLUDE_SRC="$SRC_CUDA_INC" \
  "$FETCH_SCRIPT" --prefix "$STAGE_PREFIX")"
STAGE_DEST="$(cd "$STAGE_PREFIX" && pwd -P)/share/macnv/cuda-sysroot"
assert_contains "fetch-cuda-headers prints staged path" "$got" "$STAGE_DEST/include"
assert_eq "fetch-cuda-headers copies cuda_runtime.h" \
  "$(cat "$STAGE_DEST/include/cuda_runtime.h")" "/* cuda_runtime.h */"
assert_eq "fetch-cuda-headers dereferences symlinked header" \
  "$(cat "$STAGE_DEST/include/linked.h")" "/* target_hdr.h */"
if [[ ! -L "$STAGE_DEST/include/linked.h" ]]; then
  PASS=$((PASS + 1))
else
  printf 'FAIL [fetch-cuda-headers dereferences symlink]: %s is still a symlink\n' "$STAGE_DEST/include/linked.h" >&2
  FAIL=$((FAIL + 1))
fi
assert_contains "fetch-cuda-headers writes version.txt" \
  "$(cat "$STAGE_DEST/version.txt")" "CUDA Version 12.8.0"
assert_contains "fetch-cuda-headers writes version.json" \
  "$(cat "$STAGE_DEST/version.json")" '"version":"12.8.0"'

# Idempotent skip without --force
printf '/* customized */\n' > "$STAGE_DEST/include/cublas_v2.h"
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  MACNV_CUDA_INCLUDE_SRC="$SRC_CUDA_INC" \
  "$FETCH_SCRIPT" --prefix "$STAGE_PREFIX")"
assert_contains "fetch-cuda-headers idempotent notice" "$got" "already staged"
assert_eq "fetch-cuda-headers idempotent does not overwrite" \
  "$(cat "$STAGE_DEST/include/cublas_v2.h")" "/* customized */"

# --force overwrites existing staged headers
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  MACNV_CUDA_INCLUDE_SRC="$SRC_CUDA_INC" \
  "$FETCH_SCRIPT" --prefix "$STAGE_PREFIX" --force)"
assert_eq "fetch-cuda-headers --force overwrites" \
  "$(cat "$STAGE_DEST/include/cublas_v2.h")" "/* cublas_v2.h */"

# --dest and --dry-run container & SSH tests
DRY_DEST="$TMP_ROOT/dry-sysroot"
got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  "$FETCH_SCRIPT" --dest "$DRY_DEST" --dry-run)"
assert_contains "fetch-cuda-headers container dry-run uses container" "$got" "$STUB_BIN/container"
assert_contains "fetch-cuda-headers container dry-run uses --network=none" "$got" "--network=none"
assert_contains "fetch-cuda-headers container dry-run uses tar cfh - include" "$got" "tar cfh - include"

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  MACNV_NVCC_SSH=dev@gpu-box \
  "$FETCH_SCRIPT" --dest "$DRY_DEST" --dry-run)"
assert_contains "fetch-cuda-headers ssh dry-run uses ssh" "$got" "ssh "
assert_contains "fetch-cuda-headers ssh dry-run uses tar cfh" "$got" "tar cfh - ."
assert_contains "fetch-cuda-headers ssh dry-run uses /usr/local/cuda/include" "$got" "/usr/local/cuda/include"

got="$(env -i PATH="$DOCKER_ONLY_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  "$FETCH_SCRIPT" --dest "$DRY_DEST" --dry-run)"
assert_contains "fetch-cuda-headers falls back to docker" "$got" "$DOCKER_ONLY_BIN/docker"

got="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  MACNV_CONTAINER_BIN="$MOCK_CONTAINER" \
  "$FETCH_SCRIPT" --dest "$DRY_DEST" --dry-run)"
assert_contains "fetch-cuda-headers honors MACNV_CONTAINER_BIN" "$got" "$MOCK_CONTAINER"

# 8. CMake CUDA compiler probes (--version, -v __cmake_determine_cuda, -Xcompiler --version,
#    --options-file, -compress-mode=none, -Xclang -target-sdk-version=, CCCL macOS fixup)
ver_out="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" MACNV_CUDA_SYSROOT="$SYSROOT_DIR" \
  "$NVCC_SCRIPT" --version)"
assert_contains "nvcc --version banner" "$ver_out" "nvcc: NVIDIA (R) Cuda compiler driver"
assert_contains "nvcc --version release" "$ver_out" "Cuda compilation tools, release 12.8"

det_out="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" MACNV_HOME="$TMP_ROOT/pfx" \
  MACNV_CUDA_SYSROOT="$SYSROOT_DIR" "$NVCC_SCRIPT" -v __cmake_determine_cuda)"
assert_contains "cmake determine TOP" "$det_out" "#\$ TOP=$TMP_ROOT/pfx"
assert_contains "cmake determine NVVMIR_LIBRARY_DIR" "$det_out" "#\$ NVVMIR_LIBRARY_DIR=$SYSROOT_DIR/nvvm/libdevice"
assert_contains "cmake determine INCLUDES" "$det_out" "#\$ INCLUDES=\"-I$SYSROOT_DIR/include\""
assert_contains "cmake determine LIBRARIES" "$det_out" "#\$ LIBRARIES=-L$TMP_ROOT/pfx/lib"

PROBE_CXX="$TMP_ROOT/probe-clang++"
cat > "$PROBE_CXX" <<'EOF'
#!/usr/bin/env bash
echo "Homebrew clang version 22.1.8 ($*)"
EOF
chmod +x "$PROBE_CXX"
xc_out="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" MACNV_HOST_CXX="$PROBE_CXX" \
  "$NVCC_SCRIPT" .c -Xcompiler --version)"
assert_contains "ggml-cuda -Xcompiler --version probe" "$xc_out" "Homebrew clang version 22.1.8 (--version)"

RSP_FILE="$TMP_ROOT/includes_CUDA.rsp"
printf -- '-I"%s" -isystem "%s"\n' "$INC_DIR" "$SYS_INC_DIR" > "$RSP_FILE"
rsp_out="$(env -i PATH="$STUB_BIN:/usr/bin:/bin" \
  MACNV_HOST_CXX="$FAKE_CXX" MACNV_CUDA_SYSROOT="$SYSROOT_DIR" MACNV_MACOS_SDK="$SDK_DIR" \
  "$NVCC_SCRIPT" --dry-run -c -arch=sm_86 --options-file "$RSP_FILE" -compress-mode=size \
  -Xcompiler "-Wall -Wunreachable-code-break -Wno-pedantic" "$SAMPLE_CU" -o "$OUT_OBJ")"
rsp_dev="$(printf '%s\n' "$rsp_out" | sed -n '1p')"
rsp_host="$(printf '%s\n' "$rsp_out" | sed -n '2p')"
assert_contains "split forces -compress-mode=none" "$rsp_dev" "-compress-mode=none"
assert_not_contains "split strips -compress-mode=size" "$rsp_dev" "-compress-mode=size"
assert_not_contains "device filters clang-only -Wunreachable-code-break" "$rsp_dev" "-Wunreachable-code-break"
assert_contains "host keeps -Wunreachable-code-break" "$rsp_host" "-Wunreachable-code-break"
assert_contains "host passes -target-sdk-version" "$rsp_host" "-Xclang -target-sdk-version=12.8"
assert_contains "host defines __CORRECT_ISO_CPP_STRING_H_PROTO" "$rsp_host" "-D__CORRECT_ISO_CPP_STRING_H_PROTO"
assert_contains "options-file -I reaches host" "$rsp_host" "-I$INC_DIR"
assert_contains "options-file -isystem reaches host" "$rsp_host" "-isystem $SYS_INC_DIR"

# fetch-cuda-headers CCCL __APPLE__ semaphore visibility patch
CCCL_SRC="$TMP_ROOT/cccl-inc"
mkdir -p "$CCCL_SRC/cuda/std/detail/libcxx/include"
printf '/* cuda_runtime.h */\n' > "$CCCL_SRC/cuda_runtime.h"
cat > "$CCCL_SRC/cuda/std/detail/libcxx/include/__threading_support" <<'EOF'
#      if defined(__APPLE__)

bool __libcpp_semaphore_init(__libcpp_semaphore_t* __sem, int __init)
{ return true; }
bool __libcpp_semaphore_destroy(__libcpp_semaphore_t* __sem)
{ return true; }
#      else
EOF
CCCL_DEST="$TMP_ROOT/cccl-sysroot"
env -i PATH="$STUB_BIN:/usr/bin:/bin" HOME="$TMP_ROOT" \
  MACNV_CUDA_INCLUDE_SRC="$CCCL_SRC" "$FETCH_SCRIPT" --dest "$CCCL_DEST" >/dev/null
patched_ts="$(cat "$CCCL_DEST/include/cuda/std/detail/libcxx/include/__threading_support")"
assert_contains "fetch-cuda-headers patches CCCL __APPLE__ semaphore_init" \
  "$patched_ts" $'_LIBCUDACXX_THREAD_ABI_VISIBILITY\nbool __libcpp_semaphore_init('
assert_contains "fetch-cuda-headers patches CCCL __APPLE__ semaphore_destroy" \
  "$patched_ts" $'_LIBCUDACXX_THREAD_ABI_VISIBILITY\nbool __libcpp_semaphore_destroy('

printf 'test_macnv_nvcc: %d passed, %d failed\n' "$PASS" "$FAIL"
if (( FAIL > 0 )); then
  exit 1
fi
