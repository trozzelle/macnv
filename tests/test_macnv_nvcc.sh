#!/usr/bin/env bash
#
# tests/test_macnv_nvcc.sh — offline unit tests for scripts/macnv-nvcc.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
NVCC_SCRIPT="$REPO_ROOT/scripts/macnv-nvcc.sh"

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

printf 'test_macnv_nvcc: %d passed, %d failed\n' "$PASS" "$FAIL"
if (( FAIL > 0 )); then
  exit 1
fi
