#!/usr/bin/env bash
# scripts/install-prefix.sh — Stage a relocatable macnv SDK prefix.
set -euo pipefail

PREFIX="${1:-${PREFIX:-$HOME/.local/macnv}}"
VERSION="${VERSION:-0.1.0-dev}"
BUILD_DIR="${BUILD_DIR:-build}"
REGISTER_SDK="${MACNV_REGISTER_SDK:-0}"

UNAME_S="$(uname -s)"
if [[ "$UNAME_S" == "Darwin" ]]; then
  DYLIB_EXT="dylib"
else
  DYLIB_EXT="so"
fi

mkdir -p \
  "$PREFIX/bin" \
  "$PREFIX/libexec/macnv" \
  "$PREFIX/lib/pkgconfig" \
  "$PREFIX/lib/cmake/macnv" \
  "$PREFIX/include/macnv" \
  "$PREFIX/share/macnv/python" \
  "$PREFIX/share/macnv/kernels" \
  "$PREFIX/share/macnv/licenses"

# Binaries & scripts
[[ -f "$BUILD_DIR/macnvd" ]] && install -m 0755 "$BUILD_DIR/macnvd" "$PREFIX/libexec/macnv/macnvd"
[[ -f "$BUILD_DIR/macnv-probe" ]] && install -m 0755 "$BUILD_DIR/macnv-probe" "$PREFIX/libexec/macnv/macnv-probe"
[[ -f "$BUILD_DIR/macnv-stat" ]] && install -m 0755 "$BUILD_DIR/macnv-stat" "$PREFIX/bin/macnv-stat"
[[ -f "scripts/macnv-nvcc.sh" ]] && install -m 0755 "scripts/macnv-nvcc.sh" "$PREFIX/bin/macnv-nvcc"
[[ -f "scripts/fetch-cuda-headers.sh" ]] && install -m 0755 "scripts/fetch-cuda-headers.sh" "$PREFIX/bin/macnv-fetch-cuda-headers"
# Libraries
for lib in libmacnv_wire libcuda libcudart libcublas libmacnv_metal; do
  if [[ -f "$BUILD_DIR/${lib}.${DYLIB_EXT}" ]]; then
    install -m 0755 "$BUILD_DIR/${lib}.${DYLIB_EXT}" "$PREFIX/lib/${lib}.${DYLIB_EXT}"
  fi
done

# Public headers
for hdr in include/macnv/*.h; do
  [[ -f "$hdr" ]] && install -m 0644 "$hdr" "$PREFIX/include/macnv/$(basename "$hdr")"
done

# Prebuilt device kernels
for cubin in share/macnv/kernels/*.cubin; do
  [[ -f "$cubin" ]] && install -m 0644 "$cubin" "$PREFIX/share/macnv/kernels/$(basename "$cubin")"
done

# Python discovery, licenses, VERSION
install -m 0755 "share/macnv/python/macnv_discover.py" "$PREFIX/share/macnv/python/macnv_discover.py"
install -m 0644 "LICENSE" "$PREFIX/share/macnv/licenses/LICENSE"
install -m 0644 "LICENSES/THIRD_PARTY_LICENSES.md" "$PREFIX/share/macnv/licenses/THIRD_PARTY_LICENSES.md"
printf '%s\n' "$VERSION" > "$PREFIX/share/macnv/VERSION"
# Relocatable pkg-config modules
cat > "$PREFIX/lib/pkgconfig/macnv-wire.pc" <<EOF
prefix=\${pcfiledir}/../..
exec_prefix=\${prefix}
libdir=\${exec_prefix}/lib
includedir=\${prefix}/include

Name: macnv-wire
Description: macnv Wire v2 daemon client transport
Version: $VERSION
Cflags: -I\${includedir}
Libs: -L\${libdir} -Wl,-rpath,\${libdir} -lmacnv_wire
EOF

cat > "$PREFIX/lib/pkgconfig/macnv-cuda.pc" <<EOF
prefix=\${pcfiledir}/../..
exec_prefix=\${prefix}
libdir=\${exec_prefix}/lib
includedir=\${prefix}/include

Name: macnv-cuda
Description: macnv CUDA Driver API over macnvd
Version: $VERSION
Requires.private: macnv-wire
Cflags: -I\${includedir}
Libs: -L\${libdir} -Wl,-rpath,\${libdir} -lcuda
EOF

cat > "$PREFIX/lib/pkgconfig/macnv-cudart.pc" <<EOF
prefix=\${pcfiledir}/../..
exec_prefix=\${prefix}
libdir=\${exec_prefix}/lib
includedir=\${prefix}/include

Name: macnv-cudart
Description: macnv CUDA Runtime API over libcuda
Version: $VERSION
Requires.private: macnv-cuda
Cflags: -I\${includedir}
Libs: -L\${libdir} -Wl,-rpath,\${libdir} -lcudart
EOF

cat > "$PREFIX/lib/pkgconfig/macnv-cublas.pc" <<EOF
prefix=\${pcfiledir}/../..
exec_prefix=\${prefix}
libdir=\${exec_prefix}/lib
includedir=\${prefix}/include

Name: macnv-cublas
Description: macnv cuBLAS v2 API over libcuda
Version: $VERSION
Requires.private: macnv-cuda
Cflags: -I\${includedir}
Libs: -L\${libdir} -Wl,-rpath,\${libdir} -lcublas
EOF

if [[ -f "$PREFIX/lib/libmacnv_metal.${DYLIB_EXT}" ]]; then
  cat > "$PREFIX/lib/pkgconfig/macnv-metal.pc" <<EOF
prefix=\${pcfiledir}/../..
exec_prefix=\${prefix}
libdir=\${exec_prefix}/lib
includedir=\${prefix}/include

Name: macnv-metal
Description: macnv zero-copy Apple Silicon Metal and cross-GPU ring fabric
Version: $VERSION
Cflags: -I\${includedir}
Libs: -L\${libdir} -Wl,-rpath,\${libdir} -lmacnv_metal
EOF
fi

# Relocatable CMake config (symlink-safe REALPATH resolution)
cat > "$PREFIX/lib/cmake/macnv/macnvConfig.cmake" <<'EOF'
get_filename_component(_macnv_cfg_file "${CMAKE_CURRENT_LIST_FILE}" REALPATH)
get_filename_component(_macnv_cmake_dir "${_macnv_cfg_file}" DIRECTORY)
get_filename_component(MACNV_PREFIX "${_macnv_cmake_dir}/../../.." ABSOLUTE)

set(MACNV_VERSION "@VERSION@")
set(MACNV_INCLUDE_DIR "${MACNV_PREFIX}/include")
set(MACNV_LIB_DIR "${MACNV_PREFIX}/lib")
set(MACNV_NVCC "${MACNV_PREFIX}/bin/macnv-nvcc")

if(APPLE)
  set(_macnv_ext "dylib")
else()
  set(_macnv_ext "so")
endif()

if(NOT TARGET macnv::wire AND EXISTS "${MACNV_LIB_DIR}/libmacnv_wire.${_macnv_ext}")
  add_library(macnv::wire SHARED IMPORTED)
  set_target_properties(macnv::wire PROPERTIES
    IMPORTED_LOCATION "${MACNV_LIB_DIR}/libmacnv_wire.${_macnv_ext}"
    INTERFACE_INCLUDE_DIRECTORIES "${MACNV_INCLUDE_DIR}"
  )
endif()

if(NOT TARGET macnv::cuda AND EXISTS "${MACNV_LIB_DIR}/libcuda.${_macnv_ext}")
  add_library(macnv::cuda SHARED IMPORTED)
  set_target_properties(macnv::cuda PROPERTIES
    IMPORTED_LOCATION "${MACNV_LIB_DIR}/libcuda.${_macnv_ext}"
    INTERFACE_INCLUDE_DIRECTORIES "${MACNV_INCLUDE_DIR}"
  )
  if(TARGET macnv::wire)
    set_property(TARGET macnv::cuda APPEND PROPERTY INTERFACE_LINK_LIBRARIES macnv::wire)
  endif()
endif()

if(NOT TARGET macnv::cudart AND EXISTS "${MACNV_LIB_DIR}/libcudart.${_macnv_ext}")
  add_library(macnv::cudart SHARED IMPORTED)
  set_target_properties(macnv::cudart PROPERTIES
    IMPORTED_LOCATION "${MACNV_LIB_DIR}/libcudart.${_macnv_ext}"
    INTERFACE_INCLUDE_DIRECTORIES "${MACNV_INCLUDE_DIR}"
  )
  if(TARGET macnv::cuda)
    set_property(TARGET macnv::cudart APPEND PROPERTY INTERFACE_LINK_LIBRARIES macnv::cuda)
  endif()
endif()

if(NOT TARGET macnv::cublas AND EXISTS "${MACNV_LIB_DIR}/libcublas.${_macnv_ext}")
  add_library(macnv::cublas SHARED IMPORTED)
  set_target_properties(macnv::cublas PROPERTIES
    IMPORTED_LOCATION "${MACNV_LIB_DIR}/libcublas.${_macnv_ext}"
    INTERFACE_INCLUDE_DIRECTORIES "${MACNV_INCLUDE_DIR}"
  )
  if(TARGET macnv::cuda)
    set_property(TARGET macnv::cublas APPEND PROPERTY INTERFACE_LINK_LIBRARIES macnv::cuda)
  endif()
endif()

if(NOT TARGET macnv::metal AND EXISTS "${MACNV_LIB_DIR}/libmacnv_metal.${_macnv_ext}")
  add_library(macnv::metal SHARED IMPORTED)
  set_target_properties(macnv::metal PROPERTIES
    IMPORTED_LOCATION "${MACNV_LIB_DIR}/libmacnv_metal.${_macnv_ext}"
    INTERFACE_INCLUDE_DIRECTORIES "${MACNV_INCLUDE_DIR}"
  )
endif()
EOF
sed -i.bak "s/@VERSION@/$VERSION/g" "$PREFIX/lib/cmake/macnv/macnvConfig.cmake"
rm -f "$PREFIX/lib/cmake/macnv/macnvConfig.cmake.bak"

if [[ "$REGISTER_SDK" == "1" ]]; then
  CFG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/macnv"
  mkdir -p "$CFG_DIR"
  ABS_PREFIX="$(cd "$PREFIX" && pwd -P)"
  METAL_LIB_JSON=""
  if [[ -f "$PREFIX/lib/libmacnv_metal.${DYLIB_EXT}" ]]; then
    METAL_LIB_JSON=",
    \"metal\": \"$ABS_PREFIX/lib/libmacnv_metal.${DYLIB_EXT}\""
  fi
  cat > "$CFG_DIR/sdk.json.tmp.$$" <<EOF
{
  "schema_version": 1,
  "version": "$VERSION",
  "prefix": "$ABS_PREFIX",
  "socket": "/tmp/macnvd.sock",
  "nvcc": "$ABS_PREFIX/bin/macnv-nvcc",
  "pkgconfig_dir": "$ABS_PREFIX/lib/pkgconfig",
  "cmake_dir": "$ABS_PREFIX/lib/cmake/macnv",
  "libs": {
    "wire": "$ABS_PREFIX/lib/libmacnv_wire.${DYLIB_EXT}",
    "cuda": "$ABS_PREFIX/lib/libcuda.${DYLIB_EXT}",
    "cudart": "$ABS_PREFIX/lib/libcudart.${DYLIB_EXT}",
    "cublas": "$ABS_PREFIX/lib/libcublas.${DYLIB_EXT}"${METAL_LIB_JSON}
  }
}
EOF
  mv "$CFG_DIR/sdk.json.tmp.$$" "$CFG_DIR/sdk.json"
fi

echo "macnv SDK staged at $PREFIX"
