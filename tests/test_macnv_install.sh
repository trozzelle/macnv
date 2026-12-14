#!/usr/bin/env bash
#
# tests/test_macnv_install.sh — offline verification of the installer and
# packaging tooling:
#   - packaging plist templates (plutil -lint) and script syntax/permissions
#   - ./install.sh --dry-run planning, flag handling, and TinyGPU.zip tamper rejection
#   - scripts/render-homebrew-formula.sh (ruby -c, placeholder and input checks)
#   - scripts/macnv-service.sh --help and plist rendering
#   - scripts/install-release.sh against a local fake release archive
#   - scripts/sign-release.sh ordering, notarization handling (stubbed codesign/xcrun),
#     and --verify-dir on ad-hoc signed Mach-O files
#   - packaging/cmake/macnvConfig.cmake.in rendered into a relocated prefix
#   - scripts/install-prefix.sh --stage-existing / --dist-dir output (when supported and built)
#   - scripts/build-pkg.sh (real unsigned .pkg + stubbed signing/notarization/stapling)
#   - repository hygiene for installer, packaging, CI, and documentation files

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

TMP_ROOT="$(cd "$(mktemp -d "${TMPDIR:-/tmp}/macnv_install_test.XXXXXX")" && pwd -P)"
# Restore permissions first so refusal tests that lock directories never block the cleanup.
cleanup() { chmod -R u+rwx "$TMP_ROOT" 2>/dev/null || true; rm -rf "$TMP_ROOT"; }
trap cleanup EXIT

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

echo "=== test_macnv_install.sh ==="

# 1. Script syntax, executability, and plist templates
echo "  [1/11] checking script syntax, permissions, and plist templates"
for script in \
  "$ROOT/install.sh" \
  "$ROOT/scripts/sign-release.sh" \
  "$ROOT/scripts/build-pkg.sh" \
  "$ROOT/scripts/render-homebrew-formula.sh" \
  "$ROOT/scripts/macnv-service.sh" \
  "$ROOT/tests/test_macnv_install.sh"; do
  bash -n "$script" || fail "bash syntax error in $script"
  [[ -x "$script" ]] || fail "$script is not executable"
done
sh -n "$ROOT/scripts/install-release.sh" || fail "POSIX sh syntax error in scripts/install-release.sh"
[[ -x "$ROOT/scripts/install-release.sh" ]] || fail "scripts/install-release.sh is not executable"
LAUNCHD_TEMPLATE_RENDERED="$TMP_ROOT/template-lint.plist"
sed \
  -e 's|^@PROGRAM_ARGUMENTS@$|		<string>/opt/macnv/libexec/macnv/macnvd</string>|' \
  -e 's|^@ENVIRONMENT@$|		<key>MACNV_HOME</key>\n		<string>/opt/macnv</string>|' \
  -e 's|@PATH@|/usr/bin:/bin|' \
  -e 's|@WORKING_DIRECTORY@|/var/empty|' \
  -e 's|@LOG_PATH@|/var/empty/macnvd.log|' \
  "$ROOT/packaging/macos/com.macnv.macnvd.plist.in" > "$LAUNCHD_TEMPLATE_RENDERED"
plutil -lint "$LAUNCHD_TEMPLATE_RENDERED" >/dev/null ||
  fail "packaging/macos/com.macnv.macnvd.plist.in does not render to a valid plist"
[[ "$(plutil -extract Label raw "$LAUNCHD_TEMPLATE_RENDERED")" == "com.macnv.macnvd" ]] ||
  fail "LaunchAgent template label must be com.macnv.macnvd"

# 2. ./install.sh --dry-run (default stack)
echo "  [2/11] testing ./install.sh --dry-run (default: core + CUDA SDK + Metal fabric + GSP firmware)"
dry_default="$(bash "$ROOT/install.sh" --dry-run)"
grep -q "TinyGPU.app" <<<"$dry_default" || fail "default dry-run missing TinyGPU.app"
grep -q "TeamIdentifier=9YG3G8543N" <<<"$dry_default" || fail "default dry-run missing TeamIdentifier"
grep -q "Pinned SHA-256: 0c47285e2232643210555cf30ce08289b9e55da261c300e0c82e8448a359a21f" <<<"$dry_default" ||
  fail "default dry-run missing pinned TinyGPU.zip SHA-256"
grep -q "tinygpu_releases/raw/c0d024f9ff0e1dc8fdf217f255da7101d91e8323/TinyGPU.zip" <<<"$dry_default" ||
  fail "default dry-run missing pinned TinyGPU.zip commit URL"
grep -q "NVIDIA GSP firmware 570.144" <<<"$dry_default" || fail "default dry-run missing GSP firmware step"
grep -q "never embedded in macnvd" <<<"$dry_default" || fail "default dry-run must state firmware stays external"
grep -q "install-prefix.sh" <<<"$dry_default" || fail "default dry-run missing install-prefix.sh"
for comp in macnvd macnv-stat macnv-nvcc libmacnv_wire libcuda libcudart libcublas libmacnv_metal; do
  grep -q "$comp" <<<"$dry_default" || fail "default dry-run missing core component $comp"
done
grep -q -- "macnv -> .*/bin/macnv" <<<"$dry_default" || fail "default dry-run missing macnv symlink plan"
grep -q "macnv sdk register" <<<"$dry_default" || fail "default dry-run missing discovery registration plan"
fw_dry="$(MACNV_FW_DIR="$TMP_ROOT/fw" bash "$ROOT/install.sh" --dry-run)"
grep -q "Destination: $TMP_ROOT/fw" <<<"$fw_dry" || fail "install.sh dry-run must honor MACNV_FW_DIR"

# 3. Flag handling
echo "  [3/11] testing install.sh flags (--prefix, --bin-dir, --no-symlink, --no-firmware, --no-deps, --stage-existing)"
dry_min="$(bash "$ROOT/install.sh" --dry-run --prefix "$TMP_ROOT/pfx" --no-symlink --stage-existing --no-firmware)"
grep -q "Prefix:     $TMP_ROOT/pfx" <<<"$dry_min" || fail "--prefix not honored"
grep -q "disabled (--no-symlink)" <<<"$dry_min" || fail "--no-symlink not honored"
grep -q -- "--prefix $TMP_ROOT/pfx" <<<"$dry_min" || fail "--prefix not forwarded to install-prefix.sh"
grep -q -- "--no-symlink" <<<"$dry_min" || fail "--no-symlink not forwarded to install-prefix.sh"
grep -q -- "--stage-existing" <<<"$dry_min" || fail "--stage-existing not forwarded to install-prefix.sh"
grep -q "GSP firmware: skipped (--no-firmware)" <<<"$dry_min" || fail "--no-firmware not honored"
if grep -Eq -- 'Stage cmd:.*(--with-nvk|--universal)|--no-nvk|build-nvk\.sh' <<<"$dry_default"; then
  fail "default install must neither build NVK nor opt out of staging it"
fi
grep -q 'NVK:.*build/nvk/install.*if present' <<<"$dry_default" || fail "default plan must describe cached NVK staging"
dry_nvk="$("$ROOT/install.sh" --dry-run --with-nvk)"
grep -q "Vulkan driver (scripts/build-nvk.sh)" <<<"$dry_nvk" || fail "--with-nvk must plan the NVK build"
grep -q -- "Stage cmd:.*--with-nvk" <<<"$dry_nvk" || fail "--with-nvk not forwarded to install-prefix.sh"
dry_nonvk="$(bash "$ROOT/install.sh" --dry-run --no-nvk)"
grep -q "skipped (--no-nvk)" <<<"$dry_nonvk" || fail "--no-nvk not honored in dry-run"
grep -q -- "Stage cmd:.*--no-nvk" <<<"$dry_nonvk" || fail "--no-nvk not forwarded to install-prefix.sh"
if grep -q -- "--with-nvk" <<<"$dry_nonvk"; then fail "--no-nvk must not forward --with-nvk"; fi
dry_uni="$(bash "$ROOT/install.sh" --dry-run --universal)"
grep -q -- "Stage cmd:.*--universal" <<<"$dry_uni" || fail "--universal not forwarded to install-prefix.sh"
grep -q "universal arm64 + x86_64" <<<"$dry_uni" || fail "--universal dry-run missing universal NVK plan"
dry_stage_nvk="$(bash "$ROOT/install.sh" --dry-run --stage-existing)"
if grep -Eq -- '--with-nvk|--no-nvk' <<<"$dry_stage_nvk"; then fail "--stage-existing must stage any existing NVK build"; fi
if bash "$ROOT/install.sh" --dry-run --with-nvk --no-nvk >/dev/null 2>&1; then
  fail "install.sh should reject --with-nvk with --no-nvk"
fi
if bash "$ROOT/install.sh" --dry-run --no-nvk --universal >/dev/null 2>&1; then
  fail "install.sh should reject --no-nvk with --universal"
fi
if bash "$ROOT/scripts/install-prefix.sh" --no-nvk --with-nvk --stage-existing --prefix "$TMP_ROOT/x" >/dev/null 2>&1; then
  fail "install-prefix.sh should reject --no-nvk with --with-nvk"
fi
dry_bin="$(bash "$ROOT/install.sh" --dry-run --bin-dir "$TMP_ROOT/custom-bin")"
grep -q "Symlink:    $TMP_ROOT/custom-bin/macnv -> " <<<"$dry_bin" || fail "--bin-dir not honored"
dry_nodeps="$(bash "$ROOT/install.sh" --dry-run --no-deps)"
grep -q "skipped (--no-deps)" <<<"$dry_nodeps" || fail "--no-deps not honored"
grep -q -- "--no-deps" <<<"$dry_nodeps" || fail "--no-deps not forwarded to install-prefix.sh"
if grep -q "TeamIdentifier" <<<"$dry_nodeps"; then fail "--no-deps must skip TinyGPU.app installation"; fi
install_help="$(bash "$ROOT/install.sh" --help)"
for flag in --prefix --bin-dir --no-symlink --no-firmware --no-deps --with-nvk --no-nvk --universal --stage-existing --no-register --dry-run; do
  grep -q -- "$flag" <<<"$install_help" || fail "install.sh --help missing $flag"
done
dry_noreg="$(bash "$ROOT/install.sh" --dry-run --no-register)"
grep -q "skipped (--no-register)" <<<"$dry_noreg" || fail "install.sh --no-register not honored in dry-run"
if bash "$ROOT/install.sh" --bogus >/dev/null 2>&1; then fail "install.sh should reject unknown options"; fi
if bash "$ROOT/install.sh" --prefix >/dev/null 2>&1; then fail "install.sh should reject --prefix without a value"; fi
if MACNV_TINYGPU_APP="/" bash "$ROOT/install.sh" --dry-run >/dev/null 2>&1; then
  fail "install.sh should reject MACNV_TINYGPU_APP=/"
fi

# Tampered TinyGPU.zip must be rejected before extraction and leak no temp dirs.
FAKE_TINYGPU_ZIP="$TMP_ROOT/fake-TinyGPU.zip"
printf 'tampered TinyGPU.zip payload\n' > "$FAKE_TINYGPU_ZIP"
TINYGPU_TMP_SANDBOX="$TMP_ROOT/tinygpu-tmp"
mkdir -p "$TINYGPU_TMP_SANDBOX"
TAMPER_TINYGPU_APP="$TMP_ROOT/TamperTinyGPU.app"
TAMPER_FW_DIR="$TMP_ROOT/tamper-fw"
if tiny_out="$(PATH=/usr/bin:/bin TMPDIR="$TINYGPU_TMP_SANDBOX" \
    MACNV_TINYGPU_APP="$TAMPER_TINYGPU_APP" \
    MACNV_TINYGPU_ZIP_URL="file://$FAKE_TINYGPU_ZIP" \
    MACNV_FW_DIR="$TAMPER_FW_DIR" \
    bash "$ROOT/install.sh" --no-symlink --prefix "$TMP_ROOT/tiny-prefix" 2>&1)"; then
  fail "install.sh should reject tampered TinyGPU.zip payload"
fi
grep -q "TinyGPU.zip SHA-256 mismatch" <<<"$tiny_out" || fail "expected TinyGPU.zip SHA-256 mismatch, got: $tiny_out"
[[ ! -e "$TAMPER_TINYGPU_APP" ]] || fail "install.sh must not install TinyGPU.app on SHA-256 mismatch"
[[ -z "$(ls -A "$TINYGPU_TMP_SANDBOX")" ]] || fail "install.sh leaked temp dir on TinyGPU.zip SHA-256 mismatch"
[[ ! -e "$TMP_ROOT/tiny-prefix" ]] || fail "install.sh must not stage a prefix after a failed TinyGPU.zip check"
[[ ! -e "$TAMPER_FW_DIR" ]] || fail "install.sh must not fetch firmware after a failed TinyGPU.zip check"

# 4. Homebrew formula rendering
echo "  [4/11] testing scripts/render-homebrew-formula.sh"
SHA="$(printf 'macnv' | shasum -a 256 | awk '{print $1}')"
SHA_UPPER="$(printf '%s' "$SHA" | tr '[:lower:]' '[:upper:]')"
RENDERED="$TMP_ROOT/Formula/macnv.rb"
bash "$ROOT/scripts/render-homebrew-formula.sh" \
  --version "0.1.0-test" --sha256 "$SHA_UPPER" --output "$RENDERED"
[[ -f "$RENDERED" ]] || fail "rendered Homebrew formula missing"
if grep -qE '@[A-Z0-9_]+@' "$RENDERED"; then fail "rendered formula still contains @...@ placeholders"; fi
grep -q 'version "0.1.0-test"' "$RENDERED" || fail "rendered formula missing version"
grep -q 'https://github.com/trozzelle/macnv/releases/download/v0.1.0-test/macnv-0.1.0-test-macos-arm64.tar.gz' "$RENDERED" ||
  fail "rendered formula missing expected release url"
grep -q "sha256 \"${SHA}\"" "$RENDERED" || fail "rendered formula missing lowercase sha256"
grep -q 'depends_on macos: :sequoia' "$RENDERED" || fail "rendered formula missing depends_on macos: :sequoia"
grep -q 'depends_on arch: :arm64' "$RENDERED" || fail "rendered formula missing depends_on arch: :arm64"
grep -q '^  preserve_rpath$' "$RENDERED" || fail "rendered formula missing preserve_rpath"
grep -q 'license "MIT"' "$RENDERED" || fail "rendered formula must declare license \"MIT\""
grep -q 'class Macnv < Formula' "$RENDERED" || fail "rendered formula missing class Macnv"
for exe in macnv macnv-stat macnv-nvcc; do
  grep -q "libexec/\"bin/$exe\" => \"$exe\"" "$RENDERED" || fail "rendered formula missing $exe symlink"
done
grep -q 'lib/"pkgconfig"' "$RENDERED" || fail "rendered formula missing pkg-config registration"
grep -q 'lib/"cmake/macnv"' "$RENDERED" || fail "rendered formula missing CMake registration"
grep -q 'libexec.install_symlink var/"macnv/apps" => "apps"' "$RENDERED" || fail "rendered formula missing persistent var/macnv/apps symlink"
! grep -q 'def post_install' "$RENDERED" || fail "rendered formula must not use deprecated def post_install"
grep -q '(var/"macnv/apps").mkpath' "$RENDERED" || fail "rendered formula missing var/macnv/apps mkpath"
grep -q 'macnv setup' "$RENDERED" || fail "rendered formula caveats missing macnv setup"
grep -q 'macnv service restart' "$RENDERED" || fail "rendered formula caveats missing macnv service restart"
grep -q 'macnv-stat --help' "$RENDERED" || fail "rendered formula test missing macnv-stat smoke check"
grep -q 'macnvd --help' "$RENDERED" || fail "rendered formula test missing macnvd smoke check"
grep -q 'assert_predicate libexec/"apps", :symlink?' "$RENDERED" || fail "rendered formula test missing libexec/apps symlink check"
if command -v ruby >/dev/null 2>&1; then
  ruby -c "$RENDERED" >/dev/null || fail "rendered formula failed ruby -c"
fi
[[ ! -e "$ROOT/packaging/homebrew/macnv.rb" ]] || fail "placeholder packaging/homebrew/macnv.rb must not be checked in"
RENDERED_STDOUT="$TMP_ROOT/macnv_stdout.rb"
bash "$ROOT/scripts/render-homebrew-formula.sh" --version "0.1.0-test" --sha256 "$SHA" > "$RENDERED_STDOUT"
cmp -s "$RENDERED" "$RENDERED_STDOUT" || fail "stdout render differs from --output file"
REPO_FORMULA="$TMP_ROOT/macnv_repo.rb"
bash "$ROOT/scripts/render-homebrew-formula.sh" \
  --version "0.1.0-test" --sha256 "$SHA" --repo "example-org/macnv" > "$REPO_FORMULA"
grep -q 'homepage "https://github.com/example-org/macnv"' "$REPO_FORMULA" || fail "--repo missing from homepage"
for bad_repo in "macnv" "a/b/c" "../foo" "owner/.." "/macnv" "owner/" 'owner/ma|cnv' 'own"er/macnv' ""; do
  if bash "$ROOT/scripts/render-homebrew-formula.sh" --version "0.1.0" --sha256 "$SHA" --repo "$bad_repo" >/dev/null 2>&1; then
    fail "render-homebrew-formula should reject invalid repo '$bad_repo'"
  fi
done
for bad_ver in "v0.1.0" "0.1" "not-a-version" "1.2.3+build" "1.2.3-" ""; do
  if bash "$ROOT/scripts/render-homebrew-formula.sh" --version "$bad_ver" --sha256 "$SHA" >/dev/null 2>&1; then
    fail "render-homebrew-formula should reject invalid version '$bad_ver'"
  fi
done
for bad_sha in "deadbeef" "$(printf 'z%.0s' {1..64})" "${SHA}0" ""; do
  if bash "$ROOT/scripts/render-homebrew-formula.sh" --version "0.1.0" --sha256 "$bad_sha" >/dev/null 2>&1; then
    fail "render-homebrew-formula should reject invalid sha256 '$bad_sha'"
  fi
done
BAD_TEMPLATE="$TMP_ROOT/bad.rb.in"
printf 'class Bad < Formula\n  url "@UNREPLACED_TOKEN@"\nend\n' > "$BAD_TEMPLATE"
if bash "$ROOT/scripts/render-homebrew-formula.sh" --version "0.1.0" --sha256 "$SHA" --template "$BAD_TEMPLATE" >/dev/null 2>&1; then
  fail "render-homebrew-formula should reject template with unreplaced placeholders"
fi

# 5. launchd service helper
echo "  [5/11] testing scripts/macnv-service.sh (--help, render)"
svc_help="$(bash "$ROOT/scripts/macnv-service.sh" --help)"
grep -q "macnvd" <<<"$svc_help" || fail "macnv-service.sh --help missing macnvd"
for sub in install uninstall start stop restart status logs render; do
  grep -qE "^  $sub " <<<"$svc_help" || fail "macnv-service.sh --help missing '$sub'"
done
if bash "$ROOT/scripts/macnv-service.sh" bogus >/dev/null 2>&1; then fail "macnv-service.sh should reject unknown commands"; fi
if bash "$ROOT/scripts/macnv-service.sh" render --bogus >/dev/null 2>&1; then fail "macnv-service.sh should reject unknown options"; fi
FAKE_DAEMON="$TMP_ROOT/fake-macnvd"
printf '#!/bin/sh\nexit 0\n' > "$FAKE_DAEMON"
chmod +x "$FAKE_DAEMON"
PLIST_OUT="$TMP_ROOT/rendered.plist"
MACNV_FW_DIR="$TMP_ROOT/fw<dir>" bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" \
  --socket "/tmp/a&b.sock" --device "pci:10de:2204" --slabs 4 --max-slabs 12 --max-slabs-per-client 3 \
  --slab-mib 128 --power-limit 300 --no-power-control > "$PLIST_OUT"
plutil -lint "$PLIST_OUT" >/dev/null || fail "rendered plist failed plutil -lint"
if grep -qE '@[A-Z_]+@' "$PLIST_OUT"; then fail "rendered plist still contains placeholders"; fi
python3 - "$PLIST_OUT" "$FAKE_DAEMON" "$TMP_ROOT" <<'PYEOF'
import plistlib, sys
path, daemon, tmp = sys.argv[1:4]
with open(path, "rb") as fh:
    p = plistlib.load(fh)
assert p["Label"] == "com.macnv.macnvd", p
assert p["ProgramArguments"] == [
    daemon, "--socket", "/tmp/a&b.sock", "--slabs", "4", "--max-slabs", "12",
    "--slab-mib", "128", "--max-slabs-per-client", "3", "--device", "pci:10de:2204",
    "--power-limit", "300", "--no-power-control",
], p["ProgramArguments"]
env = p["EnvironmentVariables"]
assert env["MACNV_SOCKET"] == "/tmp/a&b.sock", env
assert env["MACNV_FW_DIR"] == tmp + "/fw<dir>", env
assert "MACNV_HOME" in env and "PATH" in env, env
assert p["RunAtLoad"] is True and p["KeepAlive"] is True, p
assert p["StandardOutPath"].endswith("/Library/Logs/macnv/macnvd.log"), p
PYEOF
if MACNV_FW_DIR="$TMP_ROOT/fw"$'\x01'"dir" bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" >/dev/null 2>&1; then
  fail "macnv-service.sh must refuse values a plist cannot hold (control characters)"
fi
if bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" --device $'pci:10de:\x1b' >/dev/null 2>&1; then
  fail "macnv-service.sh must refuse control characters in macnvd arguments"
fi
if MACNV_FW_DIR="$TMP_ROOT/fw"$'\357\277\276'"dir" bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" >/dev/null 2>&1; then
  fail "macnv-service.sh must refuse U+FFFE in environment values"
fi
if MACNV_FW_DIR="$TMP_ROOT/fw"$'\357\277\277'"dir" bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" >/dev/null 2>&1; then
  fail "macnv-service.sh must refuse U+FFFF in environment values"
fi
LONG_SOCK="/tmp/$(printf 'a%.0s' {1..105}).sock"
if bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" --socket "$LONG_SOCK" >/dev/null 2>&1; then
  fail "macnv-service.sh must reject socket paths >= 104 bytes"
fi
GAMING_PLIST="$TMP_ROOT/gaming.plist"
env -u MACNV_SOCKET -u MACNV_DEVICE MACNV_TINYGPU_APP="$TMP_ROOT/Custom TinyGPU.app" \
  bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" --gaming > "$GAMING_PLIST"
plutil -lint "$GAMING_PLIST" >/dev/null || fail "gaming rendered plist failed plutil -lint"
python3 - "$GAMING_PLIST" "$FAKE_DAEMON" "$TMP_ROOT" <<'PYEOF'
import plistlib, sys
path, daemon, tmp = sys.argv[1:4]
with open(path, "rb") as fh:
    p = plistlib.load(fh)
assert p["ProgramArguments"] == [daemon, "--socket", "/tmp/macnvd.sock", "--gaming"], p["ProgramArguments"]
assert p["EnvironmentVariables"]["MACNV_TINYGPU_APP"] == tmp + "/Custom TinyGPU.app", p["EnvironmentVariables"]
PYEOF
if bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" --gaming --max-slabs 3 >/dev/null 2>&1; then
  fail "macnv-service.sh must reject --gaming with --max-slabs < 4"
fi
DEFAULT_PLIST="$TMP_ROOT/default.plist"
env -u MACNV_SOCKET -u MACNV_DEVICE bash "$ROOT/scripts/macnv-service.sh" render --macnvd "$FAKE_DAEMON" > "$DEFAULT_PLIST"
plutil -lint "$DEFAULT_PLIST" >/dev/null || fail "default rendered plist failed plutil -lint"
grep -q '<string>/tmp/macnvd.sock</string>' "$DEFAULT_PLIST" || fail "default rendered plist missing /tmp/macnvd.sock"
if grep -q -- '--device' "$DEFAULT_PLIST"; then fail "default rendered plist must not force --device"; fi

# 6. Binary release installer against a local fake release
echo "  [6/11] testing scripts/install-release.sh (rendered, relative prefix, upgrade, dangling symlink, tamper)"
REL_VER="0.1.0-test"
REL_NAME="macnv-${REL_VER}-macos-arm64"
REL_DIST="$TMP_ROOT/dist"
mkdir -p "$REL_DIST" "$TMP_ROOT/archive_src/$REL_NAME/bin" "$TMP_ROOT/archive_src/$REL_NAME/share/macnv"
printf '%s\n' "$REL_VER" > "$TMP_ROOT/archive_src/$REL_NAME/share/macnv/VERSION"
cat > "$TMP_ROOT/archive_src/$REL_NAME/bin/macnv" <<EOF
#!/bin/sh
if [ "\${1:-}" = "sdk" ] && [ "\${2:-}" = "register" ] && [ -n "\${TEST_REG_LOG:-}" ]; then
  printf 'registered\n' >> "\$TEST_REG_LOG"
fi
echo "macnv ${REL_VER}"
EOF
chmod +x "$TMP_ROOT/archive_src/$REL_NAME/bin/macnv"
COPYFILE_DISABLE=1 tar -czf "$REL_DIST/$REL_NAME.tar.gz" -C "$TMP_ROOT/archive_src" "$REL_NAME"
(cd "$REL_DIST" && shasum -a 256 "$REL_NAME.tar.gz" > SHA256SUMS)

RENDERED_INSTALL="$TMP_ROOT/release-install.sh"
sed -e "s|@VERSION@|$REL_VER|g" -e 's|@GITHUB_REPO@|example-org/macnv|g' \
  "$ROOT/scripts/install-release.sh" > "$RENDERED_INSTALL"
sh -n "$RENDERED_INSTALL" || fail "rendered install-release.sh failed sh -n"
if grep -qE '@[A-Z0-9_]+@' "$RENDERED_INSTALL"; then fail "rendered install-release.sh still has placeholders"; fi
rel_dry="$(sh "$RENDERED_INSTALL" --dry-run)"
grep -q "$REL_NAME.tar.gz" <<<"$rel_dry" || fail "release dry-run missing archive name"
grep -q "https://github.com/example-org/macnv/releases/download/v$REL_VER/SHA256SUMS" <<<"$rel_dry" ||
  fail "release dry-run missing rendered repository checksum URL"
grep -q "macnv sdk register" <<<"$rel_dry" || fail "release dry-run missing discovery registration plan"
rel_dry_noreg="$(sh "$RENDERED_INSTALL" --dry-run --no-register)"
grep -q "skipped (--no-register)" <<<"$rel_dry_noreg" || fail "release --no-register not honored in dry-run"
rel_dry_tmpl="$(sh "$ROOT/scripts/install-release.sh" --version 0.2.0 --dry-run --prefix "$TMP_ROOT/rp" --no-symlink)"
grep -q "Repository: trozzelle/macnv" <<<"$rel_dry_tmpl" || fail "unrendered install-release.sh must default to trozzelle/macnv"
grep -q "macnv-0.2.0-macos-arm64.tar.gz" <<<"$rel_dry_tmpl" || fail "install-release.sh --version not honored"
grep -q "Prefix:     $TMP_ROOT/rp" <<<"$rel_dry_tmpl" || fail "install-release.sh --prefix not honored"
grep -q "disabled (--no-symlink)" <<<"$rel_dry_tmpl" || fail "install-release.sh --no-symlink not honored"
# Every network call in the release installer, including the latest-release lookup, is bounded.
untimed_curl="$(grep -n '/usr/bin/curl' "$ROOT/scripts/install-release.sh" |
  grep -vE -- '--connect-timeout [0-9]+ --max-time [0-9]+' || true)"
[[ -z "$untimed_curl" ]] || fail "install-release.sh curl calls without timeouts: $untimed_curl"

# Paths and SHA-256 digests of every entry below $1 (restricted to $2... when given).
tree_digest() {
  local dir="$1"
  shift
  (cd "$dir" && find "${@:-.}" -print | LC_ALL=C sort &&
    find "${@:-.}" -type f -exec shasum -a 256 {} + | LC_ALL=C sort)
}

REL_BIN="$TMP_ROOT/rel_bin"
mkdir -p "$TMP_ROOT/rel_cwd" "$REL_BIN" "$TMP_ROOT/dummy_dir"
ln -s "$TMP_ROOT/dummy_dir" "$REL_BIN/macnv"
REL_REG_LOG="$TMP_ROOT/rel_reg.log"
(cd "$TMP_ROOT/rel_cwd" && \
  TEST_REG_LOG="$REL_REG_LOG" \
  MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "./rel_prefix" --bin-dir "$REL_BIN" >/dev/null)
[[ -s "$REL_REG_LOG" ]] || fail "install-release.sh did not invoke 'macnv sdk register' by default"
REL_NOREG_LOG="$TMP_ROOT/rel_noreg.log"
TEST_REG_LOG="$REL_NOREG_LOG" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$TMP_ROOT/rel_noreg_prefix" --no-symlink --no-register >/dev/null
[[ ! -e "$REL_NOREG_LOG" ]] || fail "install-release.sh --no-register must skip 'macnv sdk register'"
REL_PREFIX="$TMP_ROOT/rel_cwd/rel_prefix"
[[ -L "$REL_BIN/macnv" ]] || fail "install-release.sh did not create symlink"
[[ "$(readlink "$REL_BIN/macnv")" == /* ]] || fail "relative --prefix produced non-absolute symlink target"
[[ ! -e "$TMP_ROOT/dummy_dir/macnv" ]] || fail "ln -sfn followed existing directory symlink"
grep -q "$REL_VER" <<<"$("$REL_BIN/macnv")" || fail "installed release binary output mismatch"
printf 'stale\n' > "$REL_PREFIX/share/macnv/stale-file"
# User state inside the prefix (recipe apps, CUDA headers) survives an upgrade byte for byte.
mkdir -p "$REL_PREFIX/apps/llama/bin" "$REL_PREFIX/share/macnv/cuda-sysroot/include"
printf '#!/bin/sh\necho llama-server\n' > "$REL_PREFIX/apps/llama/bin/llama-server"
chmod +x "$REL_PREFIX/apps/llama/bin/llama-server"
printf '/* cuda_runtime.h */\n' > "$REL_PREFIX/share/macnv/cuda-sysroot/include/cuda_runtime.h"
user_state_before="$(tree_digest "$REL_PREFIX" apps share/macnv/cuda-sysroot)"
upgrade_out="$(MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$REL_PREFIX" --bin-dir "$REL_BIN")"
grep -q 'Upgraded an existing macnv installation' <<<"$upgrade_out" ||
  fail "in-place upgrade output must print upgrade banner"
grep -q 'macnv service restart' <<<"$upgrade_out" ||
  fail "in-place upgrade output must remind user to run macnv service restart"
[[ -x "$REL_PREFIX/bin/macnv" ]] || fail "in-place upgrade lost bin/macnv"
[[ ! -e "$REL_PREFIX/share/macnv/stale-file" ]] || fail "upgrade must replace the old macnv SDK files"
[[ "$(tree_digest "$REL_PREFIX" apps share/macnv/cuda-sysroot)" == "$user_state_before" ]] ||
  fail "upgrade must preserve apps/ and share/macnv/cuda-sysroot/ byte for byte"
[[ -x "$REL_PREFIX/apps/llama/bin/llama-server" ]] || fail "upgrade dropped the llama-server executable bit"
if ls -d "$REL_PREFIX".bak.* "$REL_PREFIX".tmp.* >/dev/null 2>&1; then
  fail "upgrade left a backup or staging directory behind"
fi
if [[ "$(id -u)" -ne 0 ]]; then
  # A failure while carrying user state (an unwritable share/macnv) restores the old prefix intact.
  prefix_before="$(tree_digest "$REL_PREFIX")"
  chmod 555 "$REL_PREFIX/share/macnv"
  if carry_out="$(MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
    sh "$RENDERED_INSTALL" --prefix "$REL_PREFIX" --no-symlink --no-register 2>&1)"; then
    fail "install-release.sh must fail when user state cannot be carried over: $carry_out"
  fi
  chmod 755 "$REL_PREFIX/share/macnv"
  grep -q "keeping the previous installation" <<<"$carry_out" ||
    fail "expected a carry-over failure, got: $carry_out"
  [[ "$(tree_digest "$REL_PREFIX")" == "$prefix_before" ]] ||
    fail "failed upgrade must restore the previous installation, including user state"
  if ls -d "$REL_PREFIX".bak.* "$REL_PREFIX".tmp.* >/dev/null 2>&1; then
    fail "failed upgrade left a backup or staging directory behind"
  fi
fi
# A signal arriving immediately after carrying user state (and a second signal during cleanup)
# must still restore the previous installation intact with no leftover staging directories.
sig_before="$(tree_digest "$REL_PREFIX")"
SIG_BIN="$TMP_ROOT/sig_bin"
mkdir -p "$SIG_BIN"
cat > "$SIG_BIN/mv" <<'MVEOF'
#!/bin/sh
/bin/mv "$@"
rc=$?
case "${1:-}" in
  *.bak.*/apps) kill -TERM "$PPID" 2>/dev/null || true ;;
  *.tmp.*/apps) kill -TERM "$PPID" 2>/dev/null || true ;;
esac
exit "$rc"
MVEOF
chmod +x "$SIG_BIN/mv"
if PATH="$SIG_BIN:$PATH" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$REL_PREFIX" --no-symlink --no-register >/dev/null 2>&1; then
  fail "install-release.sh should exit non-zero on SIGTERM during upgrade carry"
fi
[[ "$(tree_digest "$REL_PREFIX")" == "$sig_before" ]] ||
  fail "SIGTERM during upgrade carry/cleanup must restore the previous installation intact"
if ls -d "$REL_PREFIX".bak.* "$REL_PREFIX".tmp.* >/dev/null 2>&1; then
  fail "SIGTERM during upgrade left a backup or staging directory behind"
fi

# The installer never replaces a directory that is not a macnv installation: an arbitrary
# directory, a source checkout reached through a stale MACNV_HOME, or the home directory.
assert_refused_untouched() {
  local what="$1" dir="$2" out
  shift 2
  local before after
  before="$(tree_digest "$dir")"
  if out="$("$@" 2>&1)"; then
    fail "install-release.sh replaced $what: $out"
  fi
  grep -q "refusing" <<<"$out" || fail "install-release.sh gave no refusal for $what: $out"
  after="$(tree_digest "$dir")"
  [[ "$before" == "$after" ]] || fail "install-release.sh modified $what"
  if ls -d "$dir".bak.* "$dir".tmp.* >/dev/null 2>&1; then
    fail "install-release.sh left staging next to $what"
  fi
}
USER_DIR="$TMP_ROOT/user-data"
mkdir -p "$USER_DIR/notes"
printf 'precious\n' > "$USER_DIR/notes/todo.txt"
printf 'keep\n' > "$USER_DIR/readme"
assert_refused_untouched "a non-macnv directory" "$USER_DIR" \
  env MACNV_RELEASE_BASE_URL="file://$REL_DIST" sh "$RENDERED_INSTALL" --prefix "$USER_DIR" --no-symlink --no-register
CHECKOUT="$TMP_ROOT/macnv-src"
mkdir -p "$CHECKOUT/src" "$CHECKOUT/share/macnv/python" "$CHECKOUT/libexec/macnv"
printf 'all:\n' > "$CHECKOUT/Makefile"
printf 'int main(void) { return 0; }\n' > "$CHECKOUT/src/macnvd.c"
printf '/* uncommitted work */\n' > "$CHECKOUT/src/work.c"
printf '0.1.0\n' > "$CHECKOUT/share/macnv/VERSION"
assert_refused_untouched "a source checkout (MACNV_HOME)" "$CHECKOUT" \
  env MACNV_HOME="$CHECKOUT" MACNV_RELEASE_BASE_URL="file://$REL_DIST" sh "$RENDERED_INSTALL" --no-symlink --no-register
GIT_TREE="$TMP_ROOT/git-tree"
mkdir -p "$GIT_TREE/libexec/macnv"
printf 'gitdir: elsewhere\n' > "$GIT_TREE/.git"
printf '#!/bin/sh\n' > "$GIT_TREE/libexec/macnv/macnvd"
assert_refused_untouched "a git work tree" "$GIT_TREE" \
  env MACNV_RELEASE_BASE_URL="file://$REL_DIST" sh "$RENDERED_INSTALL" --prefix "$GIT_TREE" --no-symlink --no-register
FAKE_HOME="$TMP_ROOT/fake-home"
# Protected HOME directories are refused even when they look installable: ~/.local carries
# macnv markers and ~/Documents is empty, so only the protected-path check stops them.
mkdir -p "$FAKE_HOME/.local/share/macnv" "$FAKE_HOME/Documents"
printf 'dotfile\n' > "$FAKE_HOME/.profile"
printf '0.1.0\n' > "$FAKE_HOME/.local/share/macnv/VERSION"
assert_refused_untouched "the home directory" "$FAKE_HOME" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" sh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/" --no-symlink --no-register
assert_refused_untouched "the HOME/.local directory" "$FAKE_HOME/.local" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" sh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/.local" --no-symlink --no-register
assert_refused_untouched "the HOME/Documents directory" "$FAKE_HOME/Documents" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" sh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/Documents" --no-symlink --no-register
# '.' and '..' segments, relative prefixes, and symlinked parents or HOME never slip past the
# protected-path check: the prefix is compared in its physical form.
in_dir() { local dir="$1"; shift; (cd "$dir" && "$@"); }
mkdir -p "$FAKE_HOME/Downloads"
HOME_LINK="$TMP_ROOT/home-link"
ln -s "$FAKE_HOME" "$HOME_LINK"
assert_refused_untouched "HOME/Documents via ./Documents from HOME" "$FAKE_HOME/Documents" \
  in_dir "$FAKE_HOME" env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix ./Documents --no-symlink --no-register
assert_refused_untouched "HOME/.local via ./.local from HOME" "$FAKE_HOME/.local" \
  in_dir "$FAKE_HOME" env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix ./.local --no-symlink --no-register
assert_refused_untouched "HOME/Documents via ../Documents from HOME/Downloads" "$FAKE_HOME/Documents" \
  in_dir "$FAKE_HOME/Downloads" env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix ../Documents --no-symlink --no-register
assert_refused_untouched "HOME/.local via HOME/./.local" "$FAKE_HOME/.local" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/./.local" --no-symlink --no-register
assert_refused_untouched "HOME/.local via a symlinked parent" "$FAKE_HOME/.local" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$HOME_LINK/.local" --no-symlink --no-register
assert_refused_untouched "HOME/Documents when HOME is a symlink" "$FAKE_HOME/Documents" \
  env HOME="$HOME_LINK" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/Documents" --no-symlink --no-register
# Case variants (the default APFS volume is case-insensitive), Unicode normalization variants, a
# symlink to '/' among the parents, and a symlink prefix naming a protected directory are refused
# by spelling or by file identity.
mkdir -p "$FAKE_HOME/Desktop"
assert_refused_untouched "HOME/Documents via HOME/documents" "$FAKE_HOME/Documents" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/documents" --no-symlink --no-register
assert_refused_untouched "HOME/.local via HOME/.LOCAL" "$FAKE_HOME/.local" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/.LOCAL" --no-symlink --no-register
ROOT_LINK="$TMP_ROOT/root-link"
ln -s / "$ROOT_LINK"
assert_refused_untouched "HOME/Desktop through a symlink to /" "$FAKE_HOME/Desktop" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$ROOT_LINK$FAKE_HOME/Desktop" --no-symlink --no-register
DOCS_LINK="$TMP_ROOT/documents-link"
ln -s "$FAKE_HOME/Documents" "$DOCS_LINK"
assert_refused_untouched "a symlink prefix naming HOME/Documents" "$FAKE_HOME/Documents" \
  env HOME="$FAKE_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$DOCS_LINK" --no-symlink --no-register
[[ -L "$DOCS_LINK" ]] || fail "install-release.sh replaced a symlink prefix naming HOME/Documents"
NFC_HOME="$TMP_ROOT/caf$(printf '\303\251')-home"
NFD_HOME="$TMP_ROOT/cafe$(printf '\314\201')-home"
mkdir -p "$NFC_HOME/Documents"
if [[ -d "$NFD_HOME/Documents" ]]; then
  # Only on a normalization-insensitive volume (APFS) do both spellings name one directory.
  assert_refused_untouched "HOME/Documents via a Unicode normalization variant" "$NFC_HOME/Documents" \
    env HOME="$NFC_HOME" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
    sh "$RENDERED_INSTALL" --prefix "$NFD_HOME/Documents" --no-symlink --no-register
fi
SYS_LINK="$TMP_ROOT/usr-link"
ln -s /usr "$SYS_LINK"
for sys_prefix in /usr/local /opt /Applications /Library /System/Library /usr/bin/macnv \
  /opt/./homebrew /usr/./local /usr/local/../bin/macnv "$SYS_LINK/local" /USR/LOCAL \
  /system/library /Opt/Homebrew "$ROOT_LINK/usr/local" "$ROOT_LINK/usr/bin/macnv"; do
  if sys_out="$(sh "$RENDERED_INSTALL" --prefix "$sys_prefix" --dry-run 2>&1)"; then
    fail "install-release.sh must refuse system prefix $sys_prefix"
  fi
  grep -q "refusing to install into system directory" <<<"$sys_out" ||
    fail "expected a system-directory refusal for $sys_prefix, got: $sys_out"
done
if command -v zsh >/dev/null 2>&1; then
  # Native zsh (e.g. 'curl ... | zsh') must emulate sh word splitting for protected-prefix checks.
  for zsh_prefix in "$FAKE_HOME/Documents" "$FAKE_HOME/.local" /usr/local /opt/homebrew; do
    if zsh_out="$(HOME="$FAKE_HOME" zsh "$RENDERED_INSTALL" --prefix "$zsh_prefix" --dry-run 2>&1)"; then
      fail "install-release.sh under native zsh must refuse protected prefix $zsh_prefix"
    fi
    grep -q "refusing to install into" <<<"$zsh_out" ||
      fail "expected protected-prefix refusal under native zsh for $zsh_prefix, got: $zsh_out"
  done
  zsh_ok="$(HOME="$FAKE_HOME" zsh "$RENDERED_INSTALL" --prefix "$FAKE_HOME/.local/macnv" --dry-run)"
  grep -qF "Prefix:     $(cd "$FAKE_HOME" && pwd -P)/.local/macnv" <<<"$zsh_ok" ||
    fail "install-release.sh under native zsh should still accept ~/.local/macnv, got: $zsh_ok"
fi
if [[ "$(id -u)" -ne 0 ]]; then
  # A directory the installer cannot list is never mistaken for an empty one.
  LOCKED_PREFIX="$TMP_ROOT/locked-prefix"
  LOCKED_TMP="$TMP_ROOT/locked_tmp"
  mkdir -p "$LOCKED_PREFIX" "$LOCKED_TMP"
  printf 'precious\n' > "$LOCKED_PREFIX/data"
  chmod 000 "$LOCKED_PREFIX"
  if locked_out="$(TMPDIR="$LOCKED_TMP" MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
    sh "$RENDERED_INSTALL" --prefix "$LOCKED_PREFIX" --no-symlink --no-register 2>&1)"; then
    chmod 755 "$LOCKED_PREFIX"
    fail "install-release.sh replaced an unreadable directory: $locked_out"
  fi
  chmod 755 "$LOCKED_PREFIX"
  grep -q "cannot read existing directory" <<<"$locked_out" ||
    fail "expected an unreadable-directory refusal, got: $locked_out"
  [[ "$(ls -A "$LOCKED_PREFIX")" == "data" && "$(cat "$LOCKED_PREFIX/data")" == "precious" ]] ||
    fail "install-release.sh modified an unreadable directory"
  [[ -z "$(ls -A "$LOCKED_TMP")" ]] || fail "install-release.sh downloaded before refusing an unreadable directory"
  if ls -d "$LOCKED_PREFIX".bak.* "$LOCKED_PREFIX".tmp.* >/dev/null 2>&1; then
    fail "install-release.sh left staging next to an unreadable directory"
  fi
fi
EMPTY_PREFIX="$TMP_ROOT/empty-prefix"
mkdir -p "$EMPTY_PREFIX"
empty_out="$(MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$EMPTY_PREFIX" --no-symlink --no-register)" ||
  fail "install-release.sh must install into an existing empty directory"
[[ -f "$EMPTY_PREFIX/share/macnv/VERSION" ]] || fail "install into an empty directory missing VERSION"
if grep -q 'Upgraded an existing macnv installation' <<<"$empty_out"; then
  fail "fresh install into an empty directory must not print upgrade banner"
fi

DANGLING_PREFIX="$TMP_ROOT/dangling_prefix"
ln -s "$TMP_ROOT/does_not_exist" "$DANGLING_PREFIX"
dangling_out="$(MACNV_RELEASE_BASE_URL="file://$REL_DIST" \
  sh "$RENDERED_INSTALL" --prefix "$DANGLING_PREFIX" --no-symlink)"
[[ -d "$DANGLING_PREFIX" && ! -L "$DANGLING_PREFIX" && -x "$DANGLING_PREFIX/bin/macnv" ]] ||
  fail "install-release.sh did not replace dangling symlink prefix"
if grep -q 'Upgraded an existing macnv installation' <<<"$dangling_out"; then
  fail "fresh install over dangling symlink must not print upgrade banner"
fi

TAMPER_DIST="$TMP_ROOT/tamper_dist"
mkdir -p "$TAMPER_DIST"
cp "$REL_DIST/SHA256SUMS" "$TAMPER_DIST/SHA256SUMS"
printf 'tampered release archive\n' > "$TAMPER_DIST/$REL_NAME.tar.gz"
REL_TMP_SANDBOX="$TMP_ROOT/rel_tmp_sandbox"
mkdir -p "$REL_TMP_SANDBOX"
if rel_bad_out="$(TMPDIR="$REL_TMP_SANDBOX" MACNV_RELEASE_BASE_URL="file://$TAMPER_DIST" \
    sh "$RENDERED_INSTALL" --prefix "$TMP_ROOT/tamper_prefix" --no-symlink 2>&1)"; then
  fail "install-release.sh should reject a tampered archive"
fi
grep -q "SHA-256 mismatch" <<<"$rel_bad_out" || fail "expected SHA-256 mismatch, got: $rel_bad_out"
[[ ! -e "$TMP_ROOT/tamper_prefix" ]] || fail "install-release.sh must not create the prefix on SHA-256 mismatch"
[[ -z "$(ls -A "$REL_TMP_SANDBOX")" ]] || fail "install-release.sh leaked temp dir on SHA-256 mismatch"
if sh "$ROOT/scripts/install-release.sh" --version "../bad" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh should reject an invalid version"
fi
if MACNV_REPO="../evil" sh "$ROOT/scripts/install-release.sh" --version "0.1.0" --dry-run >/dev/null 2>&1; then
  fail "install-release.sh should reject an invalid MACNV_REPO"
fi
if sh "$ROOT/scripts/install-release.sh" --bogus >/dev/null 2>&1; then
  fail "install-release.sh should reject unknown options"
fi

# 7. Release signing helper (stubbed codesign/xcrun) and --verify-dir on real ad-hoc Mach-O files
echo "  [7/11] testing scripts/sign-release.sh (dylib-first order, entitlements, notarytool handling, --verify-dir)"
bash "$ROOT/scripts/sign-release.sh" --help >/dev/null || fail "sign-release.sh --help failed"
SIGN_SRC="$TMP_ROOT/sign_src"
SIGN_TOP="$SIGN_SRC/macnv-0.1.0-test-macos-arm64"
mkdir -p "$SIGN_TOP/bin" "$SIGN_TOP/lib" "$SIGN_TOP/libexec/macnv" "$SIGN_TOP/share/macnv/kernels"
printf 'int macnv_fake(void){return 0;}\n' > "$SIGN_SRC/fake.c"
printf 'int main(void){return 0;}\n' > "$SIGN_SRC/main.c"
clang -dynamiclib -o "$SIGN_TOP/lib/libfake.dylib" "$SIGN_SRC/fake.c"
clang -o "$SIGN_TOP/bin/macnv-fake" "$SIGN_SRC/main.c"
cp "$SIGN_TOP/bin/macnv-fake" "$SIGN_TOP/libexec/macnv/macnvd-fake"
: > "$SIGN_TOP/share/kernel.metallib"
printf 'not-a-macho-cubin\n' > "$SIGN_TOP/share/macnv/kernels/gemm.sm_86.cubin"
SIGN_DIST="$TMP_ROOT/sign_dist"
mkdir -p "$SIGN_DIST"
SIGN_ARCHIVE="$SIGN_DIST/macnv-0.1.0-test-macos-arm64.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$SIGN_ARCHIVE" -C "$SIGN_SRC" "macnv-0.1.0-test-macos-arm64"
if bash "$ROOT/scripts/sign-release.sh" --dir "$SIGN_TOP" --identity "-" >/dev/null 2>&1; then
  fail "sign-release.sh must reject ad-hoc '-' signing identity"
fi
if bash "$ROOT/scripts/sign-release.sh" --dir "$SIGN_TOP" --verify-dir "$SIGN_TOP" >/dev/null 2>&1; then
  fail "sign-release.sh must reject more than one mode"
fi
if bash "$ROOT/scripts/sign-release.sh" --dir "$SIGN_TOP" --identity "Developer ID Application: X" --notarize >/dev/null 2>&1; then
  fail "sign-release.sh must reject --notarize without notary credentials"
fi

# Ad-hoc (linker-signed) Mach-O files pass --verify-dir but fail --require-developer-id.
bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_TOP" >/dev/null ||
  fail "sign-release.sh --verify-dir failed on ad-hoc signed Mach-O files"
if bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_TOP" --require-developer-id >/dev/null 2>&1; then
  fail "sign-release.sh --require-developer-id must reject ad-hoc signed Mach-Os"
fi
EMPTY_VERIFY="$TMP_ROOT/empty_verify"
mkdir -p "$EMPTY_VERIFY"
if bash "$ROOT/scripts/sign-release.sh" --verify-dir "$EMPTY_VERIFY" >/dev/null 2>&1; then
  fail "sign-release.sh --verify-dir must fail when no Mach-O files are present"
fi

SIGN_STUB_DIR="$TMP_ROOT/sign_stubs"
mkdir -p "$SIGN_STUB_DIR"
CODESIGN_LOG="$SIGN_STUB_DIR/codesign.log"
XCRUN_LOG="$SIGN_STUB_DIR/xcrun.log"
cat > "$SIGN_STUB_DIR/fake-codesign" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_CODESIGN_LOG"
for a in "$@"; do
  if [[ "$a" == "-dvv" ]]; then
    cat >&2 <<'DVEOF'
Executable=/var/empty/fake
CodeDirectory v=20500 size=100 flags=0x10000(runtime) hashes=1+2 location=embedded
Authority=Developer ID Application: Test Signer (TEAM123456)
TeamIdentifier=TEAM123456
Timestamp=Dec 6, 2026 at 12:00:00 PM
DVEOF
    exit 0
  fi
done
exit 0
STUBEOF
cat > "$SIGN_STUB_DIR/fake-xcrun" <<'STUBEOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_XCRUN_LOG"
if [[ "$1" == "notarytool" && "$2" == "submit" ]]; then
  if [[ -n "${FAKE_NOTARY_RAW_OUTPUT:-}" ]]; then
    printf '%s\n' "$FAKE_NOTARY_RAW_OUTPUT"
    exit 1
  fi
  status="${FAKE_NOTARY_STATUS:-Accepted}"
  printf '{"id":"sub-test-123","status":"%s","message":"mock result"}\n' "$status"
  [[ "$status" == "Accepted" ]] && exit 0
  exit 1
fi
if [[ "$1" == "notarytool" && "$2" == "log" ]]; then
  printf '{"issues":[]}\n'
  exit 0
fi
exit 1
STUBEOF
chmod +x "$SIGN_STUB_DIR/fake-codesign" "$SIGN_STUB_DIR/fake-xcrun"
FAKE_KEY="$SIGN_STUB_DIR/AuthKey.p8"
printf 'fake-key\n' > "$FAKE_KEY"
SIGN_TMP_SANDBOX="$TMP_ROOT/sign_tmp_sandbox"
mkdir -p "$SIGN_TMP_SANDBOX"

TMPDIR="$SIGN_TMP_SANDBOX" \
  MACNV_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
  MACNV_XCRUN_BIN="$SIGN_STUB_DIR/fake-xcrun" \
  FAKE_CODESIGN_LOG="$CODESIGN_LOG" FAKE_XCRUN_LOG="$XCRUN_LOG" \
  bash "$ROOT/scripts/sign-release.sh" \
    --archive "$SIGN_ARCHIVE" \
    --identity "Developer ID Application: Test Signer (TEAM123456)" \
    --team-id TEAM123456 \
    --notarize --notary-key "$FAKE_KEY" --notary-key-id "TESTKEY123" >/dev/null
[[ -z "$(ls -A "$SIGN_TMP_SANDBOX")" ]] || fail "sign-release.sh leaked temp dir after success"
(cd "$SIGN_DIST" && shasum -a 256 -c SHA256SUMS >/dev/null) || fail "sign-release.sh did not refresh SHA256SUMS"
(cd "$SIGN_DIST" && shasum -a 256 -c "macnv-0.1.0-test-macos-arm64.tar.gz.sha256" >/dev/null) ||
  fail "sign-release.sh did not refresh the archive .sha256"

python3 - "$CODESIGN_LOG" "$XCRUN_LOG" <<'PYEOF'
import sys
cs = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
sign = [l for l in cs if "--force --options runtime --timestamp --sign" in l]
dylibs = [i for i, l in enumerate(sign) if ".dylib" in l]
execs = [i for i, l in enumerate(sign) if ".dylib" not in l]
assert len(dylibs) == 1 and len(execs) == 2, f"expected 1 dylib and 2 executable sign calls: {sign}"
assert max(dylibs) < min(execs), f"dylibs must be signed before executables: {sign}"
for l in sign:
    assert "--entitlements" not in l, f"release Mach-Os must keep library validation (no entitlements): {l}"
for l in sign:
    assert ".metallib" not in l and ".cubin" not in l, f"non-Mach-O must not be signed: {l}"
xc = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
assert len(xc) == 1 and "notarytool submit" in xc[0] and "--wait" in xc[0], f"unexpected xcrun calls: {xc}"
assert "--key " in xc[0] and "--key-id TESTKEY123" in xc[0], xc[0]
PYEOF

: > "$XCRUN_LOG"
if TMPDIR="$SIGN_TMP_SANDBOX" \
    MACNV_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
    MACNV_XCRUN_BIN="$SIGN_STUB_DIR/fake-xcrun" \
    FAKE_CODESIGN_LOG="$CODESIGN_LOG" FAKE_XCRUN_LOG="$XCRUN_LOG" FAKE_NOTARY_STATUS="Invalid" \
    bash "$ROOT/scripts/sign-release.sh" \
      --archive "$SIGN_ARCHIVE" \
      --identity "Developer ID Application: Test Signer (TEAM123456)" \
      --notarize --notary-key "$FAKE_KEY" --notary-key-id "TESTKEY123" \
      --notary-issuer "00000000-0000-0000-0000-000000000000" >/dev/null 2>&1; then
  fail "sign-release.sh must fail when notarytool reports status=Invalid"
fi
grep -q "notarytool log sub-test-123" "$XCRUN_LOG" || fail "sign-release.sh did not fetch the notarytool log on failure"
grep -q -- "--issuer 00000000-0000-0000-0000-000000000000" "$XCRUN_LOG" || fail "sign-release.sh did not forward --notary-issuer"
[[ -z "$(ls -A "$SIGN_TMP_SANDBOX")" ]] || fail "sign-release.sh leaked temp dir after failed notarization"

# The signing team is pinned: a Developer ID signature from another team is rejected.
if MACNV_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
    bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_TOP" --require-developer-id \
      --team-id OTHERTEAM1 >/dev/null 2>&1; then
  fail "sign-release.sh --team-id must reject signatures from another team"
fi
MACNV_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" FAKE_CODESIGN_LOG="$CODESIGN_LOG" \
  bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_TOP" --require-developer-id \
    --team-id TEAM123456 >/dev/null || fail "sign-release.sh --team-id rejected the expected team"
if bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_TOP" --require-developer-id --team-id bad >/dev/null 2>&1; then
  fail "sign-release.sh must reject a malformed --team-id"
fi

# A Mach-O carrying a Hardened Runtime exception (e.g. disable-library-validation) fails verification.
ENT_DIR="$TMP_ROOT/ent_verify"
mkdir -p "$ENT_DIR"
cp "$SIGN_TOP/bin/macnv-fake" "$ENT_DIR/macnv-fake"
cat > "$TMP_ROOT/dlv.plist" <<'PLISTEOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>com.apple.security.cs.disable-library-validation</key><true/></dict></plist>
PLISTEOF
codesign -f -s - --entitlements "$TMP_ROOT/dlv.plist" "$ENT_DIR/macnv-fake" 2>/dev/null
if ent_out="$(bash "$ROOT/scripts/sign-release.sh" --verify-dir "$ENT_DIR" 2>&1)"; then
  fail "sign-release.sh --verify-dir must reject disable-library-validation"
fi
grep -q "Hardened Runtime exception" <<<"$ent_out" || fail "expected an entitlement rejection, got: $ent_out"

# Non-JSON notarytool transport/auth error must fail cleanly (no Python traceback) and leak zero temp dirs
: > "$XCRUN_LOG"
FAKE_KEYCHAIN="$SIGN_STUB_DIR/fake.keychain-db"
: > "$FAKE_KEYCHAIN"
raw_err_out="$TMP_ROOT/notary_raw_err.log"
if TMPDIR="$SIGN_TMP_SANDBOX" \
    MACNV_CODESIGN_BIN="$SIGN_STUB_DIR/fake-codesign" \
    MACNV_XCRUN_BIN="$SIGN_STUB_DIR/fake-xcrun" \
    FAKE_CODESIGN_LOG="$CODESIGN_LOG" FAKE_XCRUN_LOG="$XCRUN_LOG" \
    FAKE_NOTARY_RAW_OUTPUT="Error: HTTP 401 unauthorized" \
    bash "$ROOT/scripts/sign-release.sh" \
      --archive "$SIGN_ARCHIVE" \
      --identity "Developer ID Application: Test Signer (TEAM123456)" \
      --notarize --notary-profile "macnv-notary" --keychain "$FAKE_KEYCHAIN" >"$raw_err_out" 2>&1; then
  fail "sign-release.sh must fail when notarytool returns non-JSON error"
fi
grep -q "status=parse_error, id=unknown): Error: HTTP 401 unauthorized" "$raw_err_out" ||
  fail "sign-release.sh did not report parse_error cleanly on non-JSON notarytool output"
! grep -q "Traceback" "$raw_err_out" || fail "sign-release.sh leaked a Python traceback on non-JSON notarytool output"
! grep -q "notarytool log" "$XCRUN_LOG" || fail "sign-release.sh unexpectedly called notarytool log without submission id"
grep -q -- "--keychain-profile macnv-notary --keychain $FAKE_KEYCHAIN" "$XCRUN_LOG" ||
  fail "sign-release.sh did not forward --keychain with --notary-profile"
[[ -z "$(ls -A "$SIGN_TMP_SANDBOX")" ]] || fail "sign-release.sh leaked temp dir after non-JSON notarization failure"
if bash "$ROOT/scripts/sign-release.sh" --dir "$SIGN_TOP" --identity "Developer ID Application: X" \
    --notarize --notary-profile p --notary-key "$FAKE_KEY" >/dev/null 2>&1; then
  fail "sign-release.sh must reject --notary-profile combined with API key flags"
fi

# 8. Relocatable CMake package template
echo "  [8/11] testing packaging/cmake/macnvConfig.cmake.in (relocated + symlinked prefix)"
CFG_TEMPLATE="$ROOT/packaging/cmake/macnvConfig.cmake.in"
grep -q '@MACNV_VERSION@' "$CFG_TEMPLATE" || fail "macnvConfig.cmake.in missing @MACNV_VERSION@ placeholder"
if [[ "$(grep -oE '@[A-Z0-9_]+@' "$CFG_TEMPLATE" | sort -u)" != "@MACNV_VERSION@" ]]; then
  fail "macnvConfig.cmake.in must only use the @MACNV_VERSION@ placeholder"
fi
if command -v cmake >/dev/null 2>&1; then
  CFG_PREFIX="$TMP_ROOT/cmake_prefix/real"
  mkdir -p "$CFG_PREFIX/lib/cmake/macnv" "$CFG_PREFIX/include/macnv" "$CFG_PREFIX/bin" "$CFG_PREFIX/share/macnv/kernels"
  for lib in libmacnv_wire libcuda libcudart libcublas libmacnv_metal; do
    clang -dynamiclib -install_name "@rpath/${lib}.dylib" -o "$CFG_PREFIX/lib/${lib}.dylib" "$SIGN_SRC/fake.c"
  done
  printf '#!/bin/sh\n' > "$CFG_PREFIX/bin/macnv-nvcc"
  chmod +x "$CFG_PREFIX/bin/macnv-nvcc"
  sed "s|@MACNV_VERSION@|0.1.0-test|g" "$CFG_TEMPLATE" > "$CFG_PREFIX/lib/cmake/macnv/macnvConfig.cmake"
  # Homebrew-style registration: a symlinked config must still resolve the real prefix.
  CFG_LINK_PREFIX="$TMP_ROOT/cmake_prefix/link"
  mkdir -p "$CFG_LINK_PREFIX/lib/cmake/macnv"
  ln -s "$CFG_PREFIX/lib/cmake/macnv/macnvConfig.cmake" "$CFG_LINK_PREFIX/lib/cmake/macnv/macnvConfig.cmake"
  CFG_PROJ="$TMP_ROOT/cmake_proj"
  mkdir -p "$CFG_PROJ"
  printf 'int main(void){return 0;}\n' > "$CFG_PROJ/main.c"
  cat > "$CFG_PROJ/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.20)
project(macnv_cfg_check C)
find_package(macnv REQUIRED)
foreach(t macnv::wire macnv::cuda macnv::cudart macnv::cublas macnv::metal)
  if(NOT TARGET ${t})
    message(FATAL_ERROR "missing imported target ${t}")
  endif()
endforeach()
get_target_property(_cudart_deps macnv::cudart INTERFACE_LINK_LIBRARIES)
if(NOT _cudart_deps STREQUAL "macnv::cuda")
  message(FATAL_ERROR "macnv::cudart must depend on macnv::cuda, got ${_cudart_deps}")
endif()
file(WRITE "${CMAKE_BINARY_DIR}/macnv_vars.txt"
  "VERSION=${MACNV_VERSION}\nPREFIX=${MACNV_PREFIX}\nNVCC=${MACNV_NVCC}\nKERNELS=${MACNV_KERNEL_DIR}\n")
add_executable(consumer main.c)
target_link_libraries(consumer PRIVATE macnv::cudart macnv::cublas macnv::metal)
EOF
  CFG_REAL="$(cd "$CFG_PREFIX" && pwd -P)"
  for pfx in "$CFG_PREFIX" "$CFG_LINK_PREFIX"; do
    CFG_BUILD="$TMP_ROOT/cmake_build_$(basename "$pfx")"
    cmake -S "$CFG_PROJ" -B "$CFG_BUILD" -DCMAKE_PREFIX_PATH="$pfx" >/dev/null ||
      fail "find_package(macnv) failed for prefix $pfx"
    cmake --build "$CFG_BUILD" >/dev/null 2>&1 || fail "CMake consumer failed to link against prefix $pfx"
    grep -qx "VERSION=0.1.0-test" "$CFG_BUILD/macnv_vars.txt" || fail "MACNV_VERSION not rendered"
    grep -qx "PREFIX=$CFG_REAL" "$CFG_BUILD/macnv_vars.txt" || fail "MACNV_PREFIX did not resolve to the real prefix via $pfx"
    grep -qx "NVCC=$CFG_REAL/bin/macnv-nvcc" "$CFG_BUILD/macnv_vars.txt" || fail "MACNV_NVCC not set"
    grep -qx "KERNELS=$CFG_REAL/share/macnv/kernels" "$CFG_BUILD/macnv_vars.txt" || fail "MACNV_KERNEL_DIR not set"
  done
else
  echo "    SKIP: cmake not installed (template placeholder checks only)"
fi

# 9. install-prefix.sh --stage-existing / --dist-dir output hygiene
echo "  [9/11] verifying scripts/install-prefix.sh --stage-existing / --dist-dir release staging"
PFX_HELP=""
if [[ -f "$ROOT/scripts/install-prefix.sh" ]]; then
  PFX_HELP="$(bash "$ROOT/scripts/install-prefix.sh" --help 2>&1 || true)"
fi
if ! grep -q -- "--stage-existing" <<<"$PFX_HELP" || ! grep -q -- "--dist-dir" <<<"$PFX_HELP"; then
  echo "    SKIP: scripts/install-prefix.sh does not support --stage-existing/--dist-dir"
elif [[ ! -x "$ROOT/build/macnvd" || ! -x "$ROOT/build/macnv" ]]; then
  echo "    SKIP: build/macnvd or build/macnv not built (run: make all macnv)"
else
  STAGE_PREFIX="$TMP_ROOT/stage_prefix"
  stage_args=(--prefix "$STAGE_PREFIX" --stage-existing)
  for flag in --no-symlink --no-deps; do
    if grep -q -- "$flag" <<<"$PFX_HELP"; then stage_args+=("$flag"); fi
  done
  if grep -q -- "--bin-dir" <<<"$PFX_HELP"; then stage_args+=(--bin-dir "$TMP_ROOT/stage_bin"); fi
  if grep -q -- "--version" <<<"$PFX_HELP"; then stage_args+=(--version "0.1.0-test"); fi
  if [[ -f "$ROOT/build/nvk/install/lib/libvulkan_nouveau.dylib" ]]; then
    stage_args+=(--require-nvk)
  elif bash "$ROOT/scripts/install-prefix.sh" "${stage_args[@]}" --require-nvk >"$TMP_ROOT/nvk-error" 2>&1; then
    fail "required NVK missing"
  else
    grep -q 'make nvk' "$TMP_ROOT/nvk-error" || fail "no NVK build guidance"
  fi
  stale_patch="$STAGE_PREFIX/libexec/macnv/nvk/patches/mesa/9999-stale.patch"
  mkdir -p "$(dirname "$stale_patch")"
  touch "$stale_patch"
  bash "$ROOT/scripts/install-prefix.sh" "${stage_args[@]}" >/dev/null ||
    fail "install-prefix.sh --stage-existing failed"
  [[ ! -e "$stale_patch" ]] || fail "prefix upgrade retained an obsolete Mesa patch"

  [[ -x "$STAGE_PREFIX/bin/macnv" ]] || fail "missing staged bin/macnv"
  [[ -x "$STAGE_PREFIX/bin/macnv-stat" ]] || fail "missing staged bin/macnv-stat"
  [[ -x "$STAGE_PREFIX/bin/macnv-nvcc" ]] || fail "missing staged bin/macnv-nvcc"
  [[ -x "$STAGE_PREFIX/libexec/macnv/macnvd" ]] || fail "missing staged libexec/macnv/macnvd"
  # A missing external transport keeps both socket checks offline, even with firmware installed.
  daemon="$STAGE_PREFIX/libexec/macnv/macnvd"
  lock="$TMP_ROOT/daemon.lock"
  printf 'untouched\n' >"$lock.tinygpu"
  rc=0
  MACNV_SOCKET='' TINYNV_SOCKET="$TMP_ROOT/missing" "$daemon" --lock-path "$lock" >"$TMP_ROOT/daemon.log" 2>&1 || rc=$?
  [[ $rc == 1 && -s "$lock" ]] || fail "empty MACNV_SOCKET should allow startup with the default socket"
  [[ "$(cat "$lock.tinygpu")" == untouched ]] || fail "external transport touched the private server record"
  rc=0
  "$daemon" --socket '' --tinygpu-socket "$TMP_ROOT/missing" --lock-path "$lock" >/dev/null 2>&1 || rc=$?
  [[ $rc == 2 ]] || fail "explicitly empty --socket must be rejected"
  [[ -x "$STAGE_PREFIX/libexec/macnv/macnv-probe" ]] || fail "missing staged libexec/macnv/macnv-probe"
  [[ -f "$STAGE_PREFIX/share/macnv/VERSION" ]] || fail "missing staged share/macnv/VERSION"
  for lib in libmacnv_wire libcuda libcudart libcublas libmacnv_metal libmacnv_wsi_metal; do
    [[ -f "$STAGE_PREFIX/lib/${lib}.dylib" ]] || fail "missing staged lib/${lib}.dylib"
  done
  for helper in scripts/build-nvk.sh scripts/verify-nvk.sh scripts/nvk-clients.sh patches/mesa/manifest.json; do
    test -s "$STAGE_PREFIX/libexec/macnv/nvk/$helper" || fail "missing NVK build input: $helper"
  done
  if [[ -f "$ROOT/build/nvk/install/lib/libvulkan_nouveau.dylib" ]]; then
    "$ROOT/scripts/verify-nvk.sh" "$STAGE_PREFIX/lib/libvulkan_nouveau.dylib"
    cmp "$STAGE_PREFIX/share/vulkan/icd.d/nouveau_icd.json" "$ROOT/build/nvk/install/share/vulkan/icd.d/nouveau_icd.json"
    if [[ -d "$ROOT/build/nvk/install/share/drirc.d" ]]; then
      for conf in 00-mesa-defaults.conf 00-nvk-defaults.conf; do
        cmp "$STAGE_PREFIX/share/drirc.d/$conf" "$ROOT/build/nvk/install/share/drirc.d/$conf" ||
          fail "missing or mismatched staged share/drirc.d/$conf"
      done
    fi
  fi
  for lic in LICENSE THIRD_PARTY_LICENSES.md; do
    [[ -s "$STAGE_PREFIX/share/macnv/licenses/$lic" ]] || fail "missing staged license: $lic"
  done
  for hdr in wire.h cuda_driver.h cuda_runtime.h cublas_v2.h discover.h metal.h metal_ring.h metal_cuda.h wsi_metal.h; do
    [[ -s "$STAGE_PREFIX/include/macnv/$hdr" ]] || fail "missing staged include/macnv/$hdr"
  done
  for pc in macnv-wire.pc macnv-cuda.pc macnv-cudart.pc macnv-cublas.pc macnv-metal.pc; do
    [[ -s "$STAGE_PREFIX/lib/pkgconfig/$pc" ]] || fail "missing staged lib/pkgconfig/$pc"
  done
  [[ -s "$STAGE_PREFIX/lib/cmake/macnv/macnvConfig.cmake" ]] || fail "missing staged macnvConfig.cmake"
  if grep -qE '@[A-Z0-9_]+@' "$STAGE_PREFIX/lib/cmake/macnv/macnvConfig.cmake"; then
    fail "staged macnvConfig.cmake still contains placeholders"
  fi
  fw_leak="$(find "$STAGE_PREFIX" \( -path '*/nvidia/*/gsp/*' -o -path '*/share/macnv/firmware*' \) -print)"
  [[ -z "$fw_leak" ]] || fail "staged prefix bundles NVIDIA GSP firmware: $fw_leak"

  # Release archive generation (--dist-dir) produces both .sha256 and SHA256SUMS.
  DIST_OUT="$TMP_ROOT/dist_out"
  bash "$ROOT/scripts/install-prefix.sh" --dist-dir "$DIST_OUT" --version "0.1.0-test" --stage-existing --no-deps >/dev/null ||
    fail "install-prefix.sh --dist-dir failed"
  [[ -s "$DIST_OUT/macnv-0.1.0-test-macos-arm64.tar.gz" ]] || fail "missing dist tarball"
  [[ -s "$DIST_OUT/macnv-0.1.0-test-macos-arm64.tar.gz.sha256" ]] || fail "missing dist .sha256"
  [[ -s "$DIST_OUT/SHA256SUMS" ]] || fail "missing dist SHA256SUMS"
  (cd "$DIST_OUT" && shasum -a 256 -c SHA256SUMS >/dev/null && shasum -a 256 -c macnv-0.1.0-test-macos-arm64.tar.gz.sha256 >/dev/null) ||
    fail "dist checksum verification failed"

  # Ad-hoc staged archive passes --verify-dir, but fails --verify-dir --require-developer-id
  SIGN_VERIFY_DIR="$TMP_ROOT/sign_verify"
  mkdir -p "$SIGN_VERIFY_DIR"
  tar -xzf "$DIST_OUT/macnv-0.1.0-test-macos-arm64.tar.gz" -C "$SIGN_VERIFY_DIR"
  bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_VERIFY_DIR/macnv-0.1.0-test-macos-arm64" >/dev/null ||
    fail "sign-release.sh --verify-dir failed on ad-hoc staged archive"
  if bash "$ROOT/scripts/sign-release.sh" --verify-dir "$SIGN_VERIFY_DIR/macnv-0.1.0-test-macos-arm64" --require-developer-id >/dev/null 2>&1; then
    fail "sign-release.sh --require-developer-id must reject ad-hoc signed Mach-Os"
  fi

  # Product-only hygiene: no build-tree paths in public SDK metadata.
  path_leaks="$(grep -rIl -e "$ROOT" "$STAGE_PREFIX/include" "$STAGE_PREFIX/lib/pkgconfig" "$STAGE_PREFIX/lib/cmake" || true)"
  [[ -z "$path_leaks" ]] || fail "source-tree paths in staged public files: $path_leaks"
fi

# 9b. Universal (arm64 + x86_64) verification: verify-nvk.sh --require-universal, install-prefix.sh --require-universal
echo "  [9b/11] testing --require-universal (verify-nvk.sh fixtures, install-prefix.sh)"
UNI_DIR="$TMP_ROOT/universal"
mkdir -p "$UNI_DIR/src"
printf 'int macnv_wire_stub(void) { return 0; }\n' >"$UNI_DIR/src/wire.c"
printf 'int macnv_wire_stub(void);\nint nvk_stub(void) { return macnv_wire_stub(); }\n' >"$UNI_DIR/src/nvk.c"
build_nvk_fixture() { # build_nvk_fixture OUTDIR ARCH...
  local out="$1" arch_flags=() a
  shift
  for a in "$@"; do arch_flags+=(-arch "$a"); done
  mkdir -p "$out"
  clang "${arch_flags[@]}" -mmacosx-version-min=14.0 -dynamiclib -install_name @rpath/libmacnv_wire.dylib \
    "$UNI_DIR/src/wire.c" -o "$out/libmacnv_wire.dylib"
  clang "${arch_flags[@]}" -mmacosx-version-min=14.0 -dynamiclib -install_name @rpath/libvulkan_nouveau.dylib \
    -Wl,-rpath,@loader_path "$UNI_DIR/src/nvk.c" -L"$out" -lmacnv_wire -o "$out/libvulkan_nouveau.dylib"
  codesign --force --sign - "$out/libmacnv_wire.dylib" "$out/libvulkan_nouveau.dylib" 2>/dev/null
}
build_nvk_fixture "$UNI_DIR/thin" arm64
build_nvk_fixture "$UNI_DIR/fat" arm64 x86_64
"$ROOT/scripts/verify-nvk.sh" "$UNI_DIR/thin/libvulkan_nouveau.dylib" >/dev/null ||
  fail "verify-nvk.sh rejected a valid arm64-only dylib"
if "$ROOT/scripts/verify-nvk.sh" --require-universal "$UNI_DIR/thin/libvulkan_nouveau.dylib" >"$UNI_DIR/thin.out" 2>&1; then
  fail "verify-nvk.sh --require-universal accepted an arm64-only dylib"
fi
grep -q 'universal arm64 + x86_64' "$UNI_DIR/thin.out" || fail "verify-nvk.sh gave no universal guidance for an arm64-only dylib"
"$ROOT/scripts/verify-nvk.sh" --require-universal "$UNI_DIR/fat/libvulkan_nouveau.dylib" >/dev/null ||
  fail "verify-nvk.sh --require-universal rejected a universal dylib"
# Use a non-Mesa source directory so a missed SDK preflight cannot start a clone.
clients=(libmacnv_wire libmacnv_metal libmacnv_wsi_metal)
sdk="$UNI_DIR/sdk"
mkdir -p "$sdk/lib" "$UNI_DIR/copied"
for lib in "${clients[@]}"; do
  cp "$UNI_DIR/thin/libmacnv_wire.dylib" "$sdk/lib/$lib.dylib"
done
for lib in "${clients[@]}"; do
  if "$ROOT/scripts/build-nvk.sh" --sdk-prefix "$sdk" --universal --source "$UNI_DIR" \
    --build-dir "$UNI_DIR/mesa-build" >"$UNI_DIR/preflight.out" 2>&1; then
    fail "build-nvk accepted a thin $lib"
  fi
  if ! grep -q "$lib.dylib.*arm64 + x86_64" "$UNI_DIR/preflight.out" || [[ -e "$UNI_DIR/mesa-build" ]]; then
    fail "SDK preflight did not reject $lib before Mesa: $(cat "$UNI_DIR/preflight.out")"
  fi
  cp "$UNI_DIR/fat/libmacnv_wire.dylib" "$sdk/lib/$lib.dylib"
done
# shellcheck source=scripts/nvk-clients.sh
source "$ROOT/scripts/nvk-clients.sh"
for lib in "${clients[@]}"; do
  stage_universal_client "$sdk/lib/$lib.dylib" "$sdk/lib/$lib.dylib" "$UNI_DIR/copied/$lib.dylib"
  cmp "$sdk/lib/$lib.dylib" "$UNI_DIR/copied/$lib.dylib" || fail "SDK client changed during staging"
done

for flag in --with-nvk --no-nvk --universal; do
  grep -q -- "$flag" <(bash "$ROOT/scripts/install-prefix.sh" --help) ||
    fail "install-prefix.sh --help does not document $flag"
done
grep -q -- '--require-universal' <(bash "$ROOT/scripts/install-prefix.sh" --help) ||
  fail "install-prefix.sh --help does not document --require-universal"
if [[ -x "$ROOT/build/macnvd" && -x "$ROOT/build/macnv" ]]; then
  # --stage-existing must reject stale slices even if cached universal clients exist.
  fixture="$UNI_DIR/source"
  mkdir -p "$fixture/build/x86_64" "$fixture/build/nvk/install/share/vulkan/icd.d"
  for input in scripts patches recipes packaging include share LICENSE LICENSES; do
    ln -s "$ROOT/$input" "$fixture/$input"
  done
  for file in macnv macnvd macnv-probe macnv-stat libcuda.dylib libcudart.dylib libcublas.dylib; do
    ln -s "$ROOT/build/$file" "$fixture/build/$file"
  done
  cp -R "$sdk/lib" "$fixture/build/nvk/install/lib"
  cp "$UNI_DIR/fat/libvulkan_nouveau.dylib" "$fixture/build/nvk/install/lib/"
  echo '{}' >"$fixture/build/nvk/install/share/vulkan/icd.d/nouveau_icd.json"
  for lib in "${clients[@]}"; do
    cp "$UNI_DIR/thin/libmacnv_wire.dylib" "$fixture/build/$lib.dylib"
    lipo "$sdk/lib/$lib.dylib" -thin x86_64 -output "$fixture/build/x86_64/$lib.dylib"
  done
  touch -t 200001010000 "$fixture/build/x86_64/libmacnv_wire.dylib"
  if bash "$fixture/scripts/install-prefix.sh" --stage-existing --no-symlink --require-universal \
    --prefix "$UNI_DIR/stale" >"$UNI_DIR/stale.out" 2>&1; then
    fail "accepted a stale x86_64 slice with --require-universal"
  fi
  grep -q 'libmacnv_wire-x86_64' "$UNI_DIR/stale.out" || fail "no stale slice repair guidance: $(cat "$UNI_DIR/stale.out")"
  if bash "$fixture/scripts/install-prefix.sh" --stage-existing --no-symlink \
    --prefix "$UNI_DIR/stale-auto" >"$UNI_DIR/stale-auto.out" 2>&1; then
    fail "accepted a stale x86_64 slice alongside universal libvulkan_nouveau"
  fi
  grep -q 'libmacnv_wire-x86_64' "$UNI_DIR/stale-auto.out" || fail "no stale slice repair guidance (auto): $(cat "$UNI_DIR/stale-auto.out")"
  bash "$fixture/scripts/install-prefix.sh" --stage-existing --no-symlink --no-nvk \
    --prefix "$UNI_DIR/core" >/dev/null || fail "--no-nvk must ignore cached NVK and its slice requirements"
  [[ ! -e "$UNI_DIR/core/lib/libvulkan_nouveau.dylib" && ! -e "$UNI_DIR/core/share/vulkan/icd.d/nouveau_icd.json" ]] ||
    fail "--no-nvk staged a cached driver or ICD"

  # Exercise the normal build path with prebuilt core targets and a stale client slice.
  cat >"$fixture/Makefile" <<'MAKEEOF'
all: build/macnvd
macnv: build/macnv
%-x86_64: build/nvk/install/lib/%.dylib
	lipo "$<" -thin x86_64 -output "build/x86_64/$*.dylib"
MAKEEOF
  bash "$fixture/scripts/install-prefix.sh" --no-symlink --no-nvk --prefix "$UNI_DIR/core" >/dev/null ||
    fail "--no-nvk must allow a core build without staging cached NVK"
  [[ ! -e "$UNI_DIR/core/lib/libvulkan_nouveau.dylib" && ! -e "$UNI_DIR/core/share/vulkan/icd.d/nouveau_icd.json" ]] ||
    fail "--no-nvk staged a cached driver or ICD during a source install"

  upgrade="$UNI_DIR/upgrade"
  mkdir -p "$upgrade/lib" "$upgrade/share/vulkan/icd.d"
  cp "$UNI_DIR/fat/libvulkan_nouveau.dylib" "$upgrade/lib/"
  codesign --force --sign - --identifier old.driver "$upgrade/lib/libvulkan_nouveau.dylib" 2>/dev/null
  echo '{"old":true}' >"$upgrade/share/vulkan/icd.d/nouveau_icd.json"
  bash "$fixture/scripts/install-prefix.sh" --no-symlink --prefix "$upgrade" >/dev/null ||
    fail "default install failed with an existing universal NVK build"
  for file in lib/libvulkan_nouveau.dylib share/vulkan/icd.d/nouveau_icd.json; do
    cmp "$fixture/build/nvk/install/$file" "$upgrade/$file" || fail "default install did not refresh $file"
  done
  for lib in "${clients[@]}"; do
    is_universal "$upgrade/lib/$lib.dylib" || fail "default install lost the x86_64 slice of $lib"
  done

  expect_universal=1
  archs=" $(lipo -archs "$ROOT/build/nvk/install/lib/libvulkan_nouveau.dylib" 2>/dev/null || true) "
  [[ "$archs" == *" arm64 "* && "$archs" == *" x86_64 "* ]] || expect_universal=0
  for lib in "${clients[@]}"; do
    x86="$ROOT/build/x86_64/$lib.dylib"
    [[ -f "$x86" && ! "$x86" -ot "$ROOT/build/$lib.dylib" ]] || expect_universal=0
  done
  if bash "$ROOT/scripts/install-prefix.sh" --stage-existing --no-deps --no-symlink --require-universal \
    --prefix "$UNI_DIR/prefix" >"$UNI_DIR/prefix.out" 2>&1; then
    ((expect_universal)) || fail "install-prefix.sh --require-universal succeeded without fresh universal inputs"
    for lib in libmacnv_wire libmacnv_metal libmacnv_wsi_metal libvulkan_nouveau; do
      lipo -archs "$UNI_DIR/prefix/lib/$lib.dylib" | grep -qw x86_64 || fail "staged $lib.dylib lacks x86_64"
      lipo -archs "$UNI_DIR/prefix/lib/$lib.dylib" | grep -qw arm64 || fail "staged $lib.dylib lacks arm64"
    done
  else
    ((! expect_universal)) || fail "install-prefix.sh --require-universal failed on a universal build: $(tail -3 "$UNI_DIR/prefix.out")"
    grep -q 'universal\|nvk' "$UNI_DIR/prefix.out" || fail "install-prefix.sh --require-universal gave no guidance"
  fi
else
  echo "    SKIP: build/macnvd or build/macnv not built (install-prefix.sh --require-universal)"
fi

# 10. scripts/build-pkg.sh (real unsigned .pkg payload + mocked signing/notarization/stapling)
echo "  [10/11] testing scripts/build-pkg.sh (payload layout, arm64/15.0 distribution, signing & stapling)"
PKG_STUB_DIR="$TMP_ROOT/pkg_stubs"
PKG_SANDBOX="$TMP_ROOT/pkg_tmp_sandbox"
PKG_SRC="$TMP_ROOT/pkg_src/macnv-0.1.0-macos-arm64"
PKG_ARCHIVE="$TMP_ROOT/pkg_src/macnv-0.1.0-macos-arm64.tar.gz"
mkdir -p "$PKG_STUB_DIR" "$PKG_SANDBOX" "$PKG_SRC/bin" "$PKG_SRC/libexec/macnv" \
  "$PKG_SRC/lib/pkgconfig" "$PKG_SRC/lib/cmake/macnv" "$PKG_SRC/share/macnv/kernels"
printf '#!/bin/sh\necho "macnv 0.1.0"\n' > "$PKG_SRC/bin/macnv"
printf '#!/bin/sh\nexit 0\n' > "$PKG_SRC/bin/macnv-stat"
printf '#!/bin/sh\nexit 0\n' > "$PKG_SRC/bin/macnv-nvcc"
printf '#!/bin/sh\nexit 0\n' > "$PKG_SRC/libexec/macnv/macnvd"
for lib in libmacnv_wire libcuda libcudart libcublas libmacnv_metal libmacnv_wsi_metal libvulkan_nouveau; do
  printf 'fake-%s\n' "$lib" > "$PKG_SRC/lib/${lib}.dylib"
done
mkdir -p "$PKG_SRC/share/vulkan/icd.d"
printf '%s\n' '{"ICD":{"library_path":"../../../lib/libvulkan_nouveau.dylib","api_version":"1.4.354"}}' \
  > "$PKG_SRC/share/vulkan/icd.d/nouveau_icd.json"
printf 'fake-cubin\n' > "$PKG_SRC/share/macnv/kernels/gemm.sm_86.cubin"
# shellcheck disable=SC2016
printf 'prefix=${pcfiledir}/../..\nName: macnv-cuda\nVersion: 0.1.0\n' > "$PKG_SRC/lib/pkgconfig/macnv-cuda.pc"
printf '# fake cmake config\n' > "$PKG_SRC/lib/cmake/macnv/macnvConfig.cmake"
chmod 0755 "$PKG_SRC/bin/macnv" "$PKG_SRC/bin/macnv-stat" "$PKG_SRC/bin/macnv-nvcc" "$PKG_SRC/libexec/macnv/macnvd"
tar -czf "$PKG_ARCHIVE" -C "$TMP_ROOT/pkg_src" "macnv-0.1.0-macos-arm64"

# 10a. Real unsigned .pkg build + pkgutil --expand-full verification on macOS
UNSIGNED_PKG="$TMP_ROOT/macnv-0.1.0-macos-arm64.pkg"
TMPDIR="$PKG_SANDBOX" bash "$ROOT/scripts/build-pkg.sh" \
  --archive "$PKG_ARCHIVE" \
  --version "v0.1.0" \
  --output "$UNSIGNED_PKG" >/dev/null
(cd "$TMP_ROOT" && shasum -a 256 -c "$(basename "${UNSIGNED_PKG}.sha256")" >/dev/null) ||
  fail "build-pkg.sh .sha256 did not validate"
[[ -z "$(ls -A "$PKG_SANDBOX")" ]] || fail "build-pkg.sh leaked temp dir after unsigned build"

PKG_EXPAND="$TMP_ROOT/pkg_expanded"
/usr/sbin/pkgutil --expand-full "$UNSIGNED_PKG" "$PKG_EXPAND"
grep -q 'hostArchitectures="arm64"' "$PKG_EXPAND/Distribution" || fail "Distribution missing arm64 constraint"
grep -q 'min="15.0"' "$PKG_EXPAND/Distribution" || fail "Distribution missing macOS 15.0 constraint"
grep -q 'com.macnv.pkg.core' "$PKG_EXPAND/Distribution" || fail "Distribution missing package id"
grep -q '<title>macnv 0.1.0</title>' "$PKG_EXPAND/Distribution" || fail "Distribution title missing stripped version"
PKG_PAYLOAD="$PKG_EXPAND/macnv-core-0.1.0.pkg/Payload"
[[ -x "$PKG_PAYLOAD/opt/macnv/bin/macnv" ]] || fail "expanded .pkg missing /opt/macnv/bin/macnv"
[[ -x "$PKG_PAYLOAD/opt/macnv/libexec/macnv/macnvd" ]] || fail "expanded .pkg missing /opt/macnv/libexec/macnv/macnvd"
[[ -f "$PKG_PAYLOAD/opt/macnv/share/macnv/kernels/gemm.sm_86.cubin" ]] || fail "expanded .pkg missing staged kernels"
[[ "$(cat "$PKG_PAYLOAD/etc/paths.d/macnv")" == "/opt/macnv/bin" ]] ||
  fail "expanded .pkg /etc/paths.d/macnv content mismatch"
[[ -f "$PKG_PAYLOAD/usr/local/lib/pkgconfig/macnv-cuda.pc" ]] ||
  fail "expanded .pkg missing /usr/local/lib/pkgconfig/macnv-cuda.pc"
grep -q '^prefix=/opt/macnv$' "$PKG_PAYLOAD/usr/local/lib/pkgconfig/macnv-cuda.pc" ||
  fail "expanded .pkg macnv-cuda.pc missing concrete prefix=/opt/macnv"
[[ -L "$PKG_PAYLOAD/usr/local/lib/cmake/macnv/macnvConfig.cmake" ]] ||
  fail "expanded .pkg missing /usr/local/lib/cmake/macnv/macnvConfig.cmake symlink"
[[ "$(readlink "$PKG_PAYLOAD/usr/local/lib/cmake/macnv/macnvConfig.cmake")" == "/opt/macnv/lib/cmake/macnv/macnvConfig.cmake" ]] ||
  fail "expanded .pkg cmake symlink target mismatch"
[[ -f "$PKG_PAYLOAD/Library/Application Support/macnv/sdk.json" ]] ||
  fail "expanded .pkg missing /Library/Application Support/macnv/sdk.json"
if find "$PKG_PAYLOAD" -path "$PKG_PAYLOAD/opt/macnv" -prune -o \
  \( -name '*vulkan*' -o -name '*icd*' \) -print | grep -q .; then
  fail "expanded .pkg must not register a Vulkan ICD outside the SDK prefix"
fi
python3 - "$PKG_PAYLOAD" <<'PYEOF'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
sdk = json.loads((p / "Library/Application Support/macnv/sdk.json").read_text())
assert sdk["schema_version"] == 1, sdk
assert sdk["version"] == "0.1.0", sdk
assert sdk["prefix"] == "/opt/macnv", sdk
assert sdk["socket"] == "/tmp/macnvd.sock", sdk
assert sdk["nvcc"] == "/opt/macnv/bin/macnv-nvcc", sdk
assert sdk["pkgconfig_dir"] == "/opt/macnv/lib/pkgconfig", sdk
assert sdk["cmake_dir"] == "/opt/macnv/lib/cmake/macnv", sdk
assert sdk["libs"] == {
    "wire": "/opt/macnv/lib/libmacnv_wire.dylib",
    "cuda": "/opt/macnv/lib/libcuda.dylib",
    "cudart": "/opt/macnv/lib/libcudart.dylib",
    "cublas": "/opt/macnv/lib/libcublas.dylib",
    "metal": "/opt/macnv/lib/libmacnv_metal.dylib",
    "vulkan": "/opt/macnv/lib/libvulkan_nouveau.dylib",
}, sdk
assert sdk["libraries"]["vulkan"] == sdk["libs"]["vulkan"]
assert sdk["vulkan_icd"] == "/opt/macnv/share/vulkan/icd.d/nouveau_icd.json"
assert (p / sdk["vulkan_icd"].lstrip("/")).is_file()
assert (p / sdk["libraries"]["vulkan"].lstrip("/")).is_file()
PYEOF
grep -q 'macnv setup' "$PKG_EXPAND/Resources/conclusion.html" ||
  fail "conclusion.html missing macnv setup guidance"
grep -q '/opt/macnv' "$PKG_EXPAND/Resources/welcome.html" || fail "welcome.html missing /opt/macnv"
grep -q 'MIT License' "$PKG_EXPAND/Resources/license.txt" || fail "license.txt missing MIT License text"
if grep -qE '@[A-Z0-9_]+@' "$PKG_EXPAND/Distribution" "$PKG_EXPAND/Resources/welcome.html" "$PKG_EXPAND/Resources/conclusion.html"; then
  fail "expanded .pkg resources still contain placeholders"
fi

# 10b. Mocked signed + notarized + stapled ordering check
PKG_LOG="$TMP_ROOT/pkg_calls.log"
: > "$PKG_LOG"
cat > "$PKG_STUB_DIR/fake-pkgbuild" <<'STUBEOF'
#!/usr/bin/env bash
printf 'pkgbuild %s\n' "$*" >> "$FAKE_PKG_LOG"
out="${@: -1}"
printf 'fake-component-pkg\n' > "$out"
STUBEOF
cat > "$PKG_STUB_DIR/fake-productbuild" <<'STUBEOF'
#!/usr/bin/env bash
printf 'productbuild %s\n' "$*" >> "$FAKE_PKG_LOG"
out="${@: -1}"
printf 'fake-product-pkg\n' > "$out"
STUBEOF
cat > "$PKG_STUB_DIR/fake-pkgutil" <<'STUBEOF'
#!/usr/bin/env bash
printf 'pkgutil %s\n' "$*" >> "$FAKE_PKG_LOG"
STUBEOF
cat > "$PKG_STUB_DIR/fake-xcrun" <<'STUBEOF'
#!/usr/bin/env bash
printf 'xcrun %s\n' "$*" >> "$FAKE_PKG_LOG"
if [[ "$1" == "notarytool" && "$2" == "submit" ]]; then
  if [[ -n "${FAKE_NOTARY_STATUS:-}" ]]; then
    printf '{"id":"pkg-sub-789","status":"%s","message":"mock rejected"}\n' "$FAKE_NOTARY_STATUS"
    exit 1
  fi
  printf '{"id":"pkg-sub-456","status":"Accepted","message":"mock ok"}\n'
  exit 0
fi
if [[ "$1" == "notarytool" && "$2" == "log" ]]; then
  exit 0
fi
if [[ "$1" == "stapler" && ( "$2" == "staple" || "$2" == "validate" ) ]]; then
  exit 0
fi
exit 1
STUBEOF
chmod +x "$PKG_STUB_DIR/fake-pkgbuild" "$PKG_STUB_DIR/fake-productbuild" \
         "$PKG_STUB_DIR/fake-pkgutil" "$PKG_STUB_DIR/fake-xcrun"

SIGNED_PKG="$TMP_ROOT/macnv-0.1.0-signed.pkg"
TMPDIR="$PKG_SANDBOX" \
  MACNV_PKGBUILD_BIN="$PKG_STUB_DIR/fake-pkgbuild" \
  MACNV_PRODUCTBUILD_BIN="$PKG_STUB_DIR/fake-productbuild" \
  MACNV_PKGUTIL_BIN="$PKG_STUB_DIR/fake-pkgutil" \
  MACNV_XCRUN_BIN="$PKG_STUB_DIR/fake-xcrun" \
  FAKE_PKG_LOG="$PKG_LOG" \
  bash "$ROOT/scripts/build-pkg.sh" \
    --archive "$PKG_ARCHIVE" \
    --version "0.1.0" \
    --output "$SIGNED_PKG" \
    --sign-identity "Developer ID Installer: Test Signer (TEAM123456)" \
    --keychain "$FAKE_KEYCHAIN" \
    --notarize --notary-key "$FAKE_KEY" --notary-key-id "TESTKEY123" \
    --notary-issuer "00000000-0000-0000-0000-000000000000" >/dev/null
[[ -z "$(ls -A "$PKG_SANDBOX")" ]] || fail "build-pkg.sh leaked temp dir after signed build"
(cd "$TMP_ROOT" && shasum -a 256 -c "$(basename "${SIGNED_PKG}.sha256")" >/dev/null) ||
  fail "build-pkg.sh signed .sha256 did not validate"

python3 - "$PKG_LOG" <<'PYEOF'
import sys
lines = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
assert len(lines) == 6, f"expected 6 calls, got {len(lines)}: {lines}"
assert lines[0].startswith("pkgbuild ") and "--identifier com.macnv.pkg.core" in lines[0], lines[0]
assert "--install-location /" in lines[0], lines[0]
assert lines[1].startswith("productbuild ") and "--sign Developer ID Installer:" in lines[1] and "--timestamp" in lines[1] and "--keychain " in lines[1], lines[1]
assert lines[2].startswith("pkgutil --check-signature "), lines[2]
assert lines[3].startswith("xcrun notarytool submit ") and "--wait" in lines[3] and "--issuer 00000000-0000-0000-0000-000000000000" in lines[3], lines[3]
assert lines[4].startswith("xcrun stapler staple "), lines[4]
assert lines[5].startswith("xcrun stapler validate "), lines[5]
PYEOF

# 10c. Rejected notarization must not staple or leave an output .pkg behind.
: > "$PKG_LOG"
REJECTED_PKG="$TMP_ROOT/macnv-0.1.0-rejected.pkg"
if TMPDIR="$PKG_SANDBOX" \
    MACNV_PKGBUILD_BIN="$PKG_STUB_DIR/fake-pkgbuild" \
    MACNV_PRODUCTBUILD_BIN="$PKG_STUB_DIR/fake-productbuild" \
    MACNV_PKGUTIL_BIN="$PKG_STUB_DIR/fake-pkgutil" \
    MACNV_XCRUN_BIN="$PKG_STUB_DIR/fake-xcrun" \
    FAKE_PKG_LOG="$PKG_LOG" FAKE_NOTARY_STATUS="Invalid" \
    bash "$ROOT/scripts/build-pkg.sh" \
      --archive "$PKG_ARCHIVE" --version "0.1.0" --output "$REJECTED_PKG" \
      --sign-identity "Developer ID Installer: Test Signer (TEAM123456)" \
      --notarize --notary-profile "macnv-notary" >/dev/null 2>&1; then
  fail "build-pkg.sh must fail when notarytool rejects the .pkg"
fi
grep -q "notarytool log pkg-sub-789" "$PKG_LOG" || fail "build-pkg.sh did not fetch notarytool log on rejection"
! grep -q "stapler" "$PKG_LOG" || fail "build-pkg.sh must not staple a rejected .pkg"
[[ ! -e "$REJECTED_PKG" && ! -e "${REJECTED_PKG}.sha256" ]] || fail "build-pkg.sh left output behind after rejected notarization"
[[ -z "$(ls -A "$PKG_SANDBOX")" ]] || fail "build-pkg.sh leaked temp dir after rejected notarization"

# 10d. Reject invalid inputs and firmware-bundling staged trees
if bash "$ROOT/scripts/build-pkg.sh" --archive "$PKG_ARCHIVE" --version "0.1.0" --output "$TMP_ROOT/bad.pkg" --notarize --notary-profile p >/dev/null 2>&1; then
  fail "build-pkg.sh must reject --notarize without --sign-identity"
fi
if bash "$ROOT/scripts/build-pkg.sh" --archive "$PKG_ARCHIVE" --version "../evil" --output "$TMP_ROOT/bad.pkg" >/dev/null 2>&1; then
  fail "build-pkg.sh must reject invalid version"
fi
if bash "$ROOT/scripts/build-pkg.sh" --archive "$PKG_ARCHIVE" --version "0.1.0" --output "$TMP_ROOT/bad.pkg" --sign-identity "-" >/dev/null 2>&1; then
  fail "build-pkg.sh must reject ad-hoc --sign-identity '-'"
fi
if bash "$ROOT/scripts/build-pkg.sh" --archive "$PKG_ARCHIVE" --version "0.1.0" --output "$TMP_ROOT/bad.pkg" --sign-identity "Developer ID Installer: Test" --keychain "$TMP_ROOT/nonexistent.keychain-db" >/dev/null 2>&1; then
  fail "build-pkg.sh must reject nonexistent --keychain"
fi
if bash "$ROOT/scripts/build-pkg.sh" --archive "$PKG_ARCHIVE" --dir "$PKG_SRC" --version "0.1.0" --output "$TMP_ROOT/bad.pkg" >/dev/null 2>&1; then
  fail "build-pkg.sh must reject --archive combined with --dir"
fi
FW_SRC="$TMP_ROOT/pkg_fw_src/macnv-0.1.0-macos-arm64"
mkdir -p "$(dirname "$FW_SRC")"
cp -R "$PKG_SRC" "$FW_SRC"
mkdir -p "$FW_SRC/share/macnv/firmware/nvidia/ga102/gsp"
printf 'fake-gsp\n' > "$FW_SRC/share/macnv/firmware/nvidia/ga102/gsp/gsp-570.144.bin"
if fw_out="$(TMPDIR="$PKG_SANDBOX" bash "$ROOT/scripts/build-pkg.sh" --dir "$FW_SRC" --version "0.1.0" --output "$TMP_ROOT/fw.pkg" 2>&1)"; then
  fail "build-pkg.sh must refuse a staged tree that bundles NVIDIA GSP firmware"
fi
grep -q "firmware must stay external" <<<"$fw_out" || fail "expected firmware rejection, got: $fw_out"
[[ ! -e "$TMP_ROOT/fw.pkg" ]] || fail "build-pkg.sh produced a .pkg bundling GSP firmware"
[[ -z "$(ls -A "$PKG_SANDBOX")" ]] || fail "build-pkg.sh leaked temp dir after firmware rejection"

# 11. Repository hygiene for the installer, packaging, CI, and documentation files
echo "  [11/11] checking installer, packaging, CI, and docs for stray branding, local paths, and YAML validity"
owned_files=(
  "$ROOT/install.sh"
  "$ROOT/scripts/install-release.sh" "$ROOT/scripts/sign-release.sh" "$ROOT/scripts/build-pkg.sh"
  "$ROOT/scripts/render-homebrew-formula.sh" "$ROOT/scripts/macnv-service.sh"
  "$ROOT/packaging/macos/com.macnv.macnvd.plist.in"
  "$ROOT/packaging/macos/pkg/distribution.xml.in" "$ROOT/packaging/macos/pkg/welcome.html.in" "$ROOT/packaging/macos/pkg/conclusion.html.in"
  "$ROOT/packaging/homebrew/macnv.rb.in" "$ROOT/packaging/cmake/macnvConfig.cmake.in"
  "$ROOT/.github/workflows/ci.yml" "$ROOT/.github/workflows/release.yml" "$ROOT/.github/dependabot.yml"
  "$ROOT/.github/PULL_REQUEST_TEMPLATE.md"
  "$ROOT/.github/ISSUE_TEMPLATE/bug_report.yml"
  "$ROOT/.github/ISSUE_TEMPLATE/feature_request.yml"
  "$ROOT/.github/ISSUE_TEMPLATE/gpu_compatibility.yml"
  "$ROOT/.github/ISSUE_TEMPLATE/config.yml"
  "$ROOT/tests/test_macnv_install.sh"
)
OTHER_PROJECT="mac""rdna"
FOREIGN_ICD="rad""eon"
FOREIGN_FW="amd""gpu"
LOCAL_HOME="/Us""ers/"
PLANNING_DIR=".super""powers"
for f in "${owned_files[@]}"; do
  [[ -f "$f" ]] || fail "missing expected file: $f"
  if grep -qi -e "$OTHER_PROJECT" -e "$FOREIGN_ICD" -e "$FOREIGN_FW" "$f"; then fail "foreign GPU stack branding found in $f"; fi
  if grep -qF -e "$LOCAL_HOME" -e "$PLANNING_DIR" "$f"; then fail "local path or planning reference found in $f"; fi
done
doc_files=()
for doc in README.md CONTRIBUTING.md CODE_OF_CONDUCT.md SECURITY.md CHANGELOG.md LICENSES/THIRD_PARTY_LICENSES.md AGENTS.md CONTEXT.md \
           docs/ARCHITECTURE.md docs/CLI.md docs/SDK.md docs/HARDWARE.md docs/RECIPES.md \
           docs/adr/0001-uniform-slab-bundle-wire-v3.md \
           docs/adr/0002-nvidia-safe-multi-device-selection.md \
           docs/adr/0003-opt-in-recipe-isolation.md; do
  doc_files+=("$ROOT/$doc")
done
for f in "${doc_files[@]}"; do
  [[ -f "$f" ]] || fail "missing expected file: $f"
  if grep -qF -e "$LOCAL_HOME" "$f"; then fail "local user path found in $f"; fi
done
if command -v ruby >/dev/null 2>&1; then
  for yml in "$ROOT/.github/workflows/"*.yml "$ROOT/.github/ISSUE_TEMPLATE/"*.yml "$ROOT/.github/dependabot.yml"; do
    [[ -f "$yml" ]] || continue
    ruby -ryaml -e 's = File.read(ARGV[0]); begin; YAML.safe_load(s, aliases: true); rescue ArgumentError; YAML.safe_load(s); end' "$yml" >/dev/null || fail "invalid YAML: $yml"
  done
fi
unpinned="$(grep -hE '^[[:space:]]*uses:' "$ROOT/.github/workflows/"*.yml | grep -vE 'uses: [^@]+@[0-9a-f]{40}( |$)' || true)"
[[ -z "$unpinned" ]] || fail "workflow actions must be pinned to full commit SHAs: $unpinned"

echo "=== ALL test_macnv_install.sh PASSED ==="
