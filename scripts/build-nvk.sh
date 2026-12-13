#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=$root/build/nvk
patches=$root/patches/mesa
sdk=
tag=mesa-26.2.4
pin=96cb43121031992b85767f9c1be8f3f48e22b1d2
mode=release
source_dir=
setup=()
fail() { echo "build-nvk: $*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --debug) mode=debug ;;
        --reconfigure) setup=(--reconfigure) ;;
        --source) (($# >= 2)) || fail 'missing Mesa checkout'; source_dir=$(cd "$2" && pwd); shift ;;
        --sdk-prefix) (($# >= 2)) || fail 'missing SDK prefix'; sdk=$(cd "$2" && pwd); shift ;;
        --build-dir) (($# >= 2)) || fail 'missing build directory'; build=$2; shift ;;
        --help|-h)
            echo 'Usage: scripts/build-nvk.sh [--source MESA_CHECKOUT] [--debug] [--reconfigure]'
            echo 'Build the Vulkan ICD (macOS Metal WSI) under build/nvk/install. Source checkouts are never modified.'
            exit 0 ;;
        *) fail "unknown argument: $1" ;;
    esac
    shift
done
[[ $(uname -sm) == 'Darwin arm64' ]] || fail 'requires Apple Silicon macOS'
for tool in git make python3 rustc cargo bindgen cbindgen meson ninja pkg-config glslangValidator otool codesign install_name_tool; do
    command -v "$tool" >/dev/null || fail "missing $tool"
done
python3 -c 'import sys; sys.exit(sys.version_info < (3,10))' || fail 'requires Python 3.10+'
[[ $build == /* ]] || fail 'build directory must be absolute'
prefix=$build/install
mkdir -p "$build/pkgconfig" "$prefix/lib" "$prefix/share/vulkan/icd.d"
cd "$root"
python3 - "$patches" "$pin" "$tag" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
manifest = json.loads((root / 'manifest.json').read_text())
files = sorted(root.glob('*.patch'))
if (len(files) < 1 or manifest['commit'] != sys.argv[2] or manifest['tag'] != sys.argv[3]
        or manifest['patches'] != [{'file': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]):
    sys.exit('Mesa patch manifest mismatch')
print('Verified Mesa pin and patch SHA-256 checksums')
PY
if [[ -z $source_dir ]]; then
    source_dir=$build/mesa
    if [[ ! -d $source_dir/.git ]]; then
        git clone --depth=1 --branch "$tag" https://gitlab.freedesktop.org/mesa/mesa.git "$source_dir"
    fi
fi
[[ $(git -C "$source_dir" rev-parse HEAD) == "$pin" ]] || fail "expected $tag at $pin"
# Isolate generated subprojects and patches from the caller's checkout.
key=$(shasum -a 256 "$patches/manifest.json" | cut -c1-16)
work=$build/$key
src=$work/src
if [[ ! -f $work/applied ]]; then
    mkdir -p "$work"
    scratch=$(mktemp -d "$work/checkout.XXXXXX")
    trap 'rm -rf "$scratch"' EXIT
    git clone -q --no-checkout "$source_dir" "$scratch"
    git -C "$scratch" checkout -q --detach "$pin"
    for p in "$patches"/*.patch; do
        git -C "$scratch" apply --index --whitespace=error "$p"
    done
    mv "$scratch" "$src"
    trap - EXIT
    git -C "$src" write-tree >"$work/applied"
else
    # A cached checkout is reusable only while its patched tree is intact.
    if [[ $(git -C "$src" write-tree) != "$(<"$work/applied")" ]] || ! git -C "$src" diff --quiet --; then
        fail "modified Mesa build cache: $work"
    fi
fi
if [[ ! -x $build/venv/bin/python3 ]]; then
    python3 -m venv "$build/venv"
fi
export PATH="$build/venv/bin:$PATH"
python3 -m pip install --disable-pip-version-check Mako==1.3.10 MarkupSafe==3.0.2 PyYAML==6.0.3 packaging==25.0
if [[ -z $sdk ]]; then
    make build/libmacnv_wire.dylib
    sdk=$root
    wire=$root/build/libmacnv_wire.dylib
else
    wire=$sdk/lib/libmacnv_wire.dylib
fi
{
    printf 'prefix=%s\nlibdir=%s\n' "$sdk" "${wire%/*}"
    cat <<'PC'
includedir=${prefix}/include
Name: macnv-wire
Description: macnv Wire v3
Version: 3
Libs: -L"${libdir}" -lmacnv_wire
Cflags: -I"${includedir}"
PC
} >"$build/pkgconfig/macnv-wire.pc"
common=(-Dgallium-drivers= -Dglx=disabled -Degl=disabled -Dgles1=disabled
        -Dgles2=disabled -Dopengl=false -Dlibunwind=disabled -Dzstd=disabled)
# NVK generates internal kernels with Mesa CLC. Keep LLVM, Clang and the
# SPIR-V translator in the native compiler build, never in the ICD.
host=$work/host
host_path=$PATH
if ! command -v llvm-config >/dev/null; then
    host_path="$(brew --prefix llvm)/bin:$host_path"
fi
PATH="$host_path" CC=/usr/bin/clang CXX=/usr/bin/clang++ meson setup ${setup[@]+"${setup[@]}"} "$host" "$src" "${common[@]}" -Dplatforms= -Dbuildtype=release \
        -Dvulkan-drivers= -Dmesa-clc=enabled -Dinstall-mesa-clc=true -Dllvm=enabled -Dshared-llvm=enabled
PATH="$host_path" ninja -C "$host" src/compiler/clc/mesa_clc src/compiler/spirv/vtn_bindgen2
export PATH="$host/src/compiler/clc:$host/src/compiler/spirv:$PATH"
export PKG_CONFIG_PATH="$build/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export MACOSX_DEPLOYMENT_TARGET=15.0
out=$work/$mode
meson setup ${setup[@]+"${setup[@]}"} "$out" "$src" "${common[@]}" -Dplatforms=macos --prefix="$prefix" --libdir=lib \
    -Dbuildtype="$mode" -Dmesa-clc=system -Dvulkan-drivers=nouveau -Dllvm=disabled \
    -Dshared-llvm=disabled -Dspirv-tools=disabled -Dc_args=-mmacosx-version-min=15.0 \
    -Dcpp_args=-mmacosx-version-min=15.0
ninja -C "$out" src/nouveau/vulkan/libvulkan_nouveau.dylib src/nouveau/vulkan/nouveau_icd.aarch64.json
meson install -C "$out" --no-rebuild --tags runtime
lib=$prefix/lib/libvulkan_nouveau.dylib
cp "$wire" "$prefix/lib/"
# The Metal presenter is loaded lazily from beside the ICD; stage it when built.
presenter_dirs=("$root/build")
[[ -z $sdk || $sdk == "$root" ]] || presenter_dirs+=("$sdk/lib")
for presenter_dir in "${presenter_dirs[@]}"; do
    if [[ -f $presenter_dir/libmacnv_wsi_metal.dylib && -f $presenter_dir/libmacnv_metal.dylib ]]; then
        cp "$presenter_dir/libmacnv_wsi_metal.dylib" "$presenter_dir/libmacnv_metal.dylib" "$prefix/lib/"
        break
    fi
done
install_name_tool -id @rpath/libvulkan_nouveau.dylib "$lib"
codesign -f -s - "$lib"
"$root/scripts/verify-nvk.sh" "$lib"
python3 - "$prefix/share/vulkan/icd.d" <<'PY'
import json, pathlib, sys
directory = pathlib.Path(sys.argv[1])
output = directory / 'nouveau_icd.json'
source = directory / 'nouveau_icd.aarch64.json'
icd = json.loads(source.read_text())
icd['ICD']['library_path'] = '../../../lib/libvulkan_nouveau.dylib'
output.write_text(json.dumps(icd, indent=2) + '\n')
source.unlink()
print('VK_DRIVER_FILES=' + str(output))
PY
