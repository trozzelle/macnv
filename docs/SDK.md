# SDK Guide

The macnv SDK is the installed prefix (`~/.local/macnv` for `install.sh`, `/opt/macnv` for `.pkg`, or Homebrew's `libexec`; override with `MACNV_HOME`). It is relocatable: every Mach-O in it resolves its libraries through `@rpath`, `@loader_path`, or `@executable_path`, links with `-Wl,-headerpad_max_install_names`, and the generated `pkg-config` and CMake files locate themselves instead of embedding paths. Move or copy the directory and it keeps working.

## Prefix layout

```text
<prefix>/
├── bin/                        macnv · macnv-stat · macnv-nvcc · macnv-fetch-cuda-headers
├── libexec/macnv/              macnvd · macnv-probe · macnv-fetch-firmware · recipes/<app>/
├── lib/
│   ├── libmacnv_wire.dylib     Wire v3 client transport
│   ├── libcuda.dylib           CUDA Driver API over macnvd
│   ├── libcudart.dylib         CUDA Runtime API over libcuda
│   ├── libcublas.dylib         cuBLAS v2 over libcuda
│   ├── libmacnv_metal.dylib    zero-copy Metal <-> NVIDIA fabric and cross-GPU ring
│   ├── libmacnv_wsi_metal.dylib zero-copy CAMetalLayer presenter for Vulkan WSI
│   ├── libvulkan_nouveau.dylib optional NVK Vulkan driver
│   ├── pkgconfig/              macnv-wire.pc · macnv-cuda.pc · macnv-cudart.pc · macnv-cublas.pc · macnv-metal.pc
│   └── cmake/macnv/macnvConfig.cmake
├── include/macnv/              wire.h · discover.h · cuda_driver.h · cuda_runtime.h · cublas_v2.h · metal.h · metal_ring.h · metal_cuda.h · wsi_metal.h
├── apps/<app>/bin/             opt-in recipe binaries (llama, sd)
├── share/vulkan/icd.d/         nouveau_icd.json (when NVK is installed)
└── share/macnv/                VERSION · licenses/ · python/ · kernels/ · cuda-sysroot/ (after `macnv runtime install cuda-headers`)
```

GSP firmware is not part of the prefix by default; `macnv setup` and `macnv runtime install firmware-all` place it in `~/.local/share/macnv/firmware` (see [HARDWARE.md](HARDWARE.md#firmware)).

Every runtime library and `macnv-stat` need a running `macnvd`; build-time tools (`macnv-nvcc`, `pkg-config`, CMake, `macnv sdk`) do not. Start the daemon with `macnv setup`, `macnv daemon`, or `macnv service install`.

## Environment

```sh
eval "$(macnv sdk env)"
```

exports `MACNV_HOME` (for an installed prefix; never for a source checkout), `MACNV_SOCKET`, `PKG_CONFIG_PATH`, `CMAKE_PREFIX_PATH`, and the library paths (`MACNV_CUDA_LIB`, `MACNV_CUDART_LIB`, `MACNV_CUBLAS_LIB`, `MACNV_WIRE_LIB`, and `MACNV_METAL_LIB` when installed) for the current prefix. `macnv sdk prefix` prints just the prefix, and `macnv sdk info [--json]` reports resolved paths, discovery registrations, and live daemon status.

For Vulkan, `macnv sdk env` exports `MACNV_VULKAN_LIB` (NVK driver) and `MACNV_VULKAN_ICD` (staged ICD manifest) when available. It leaves `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` alone so other drivers remain visible. To select just NVK for one command, use `macnv exec vulkan -- <command>`.

## pkg-config

| Module | Provides |
| --- | --- |
| `macnv-wire` | `libmacnv_wire`, `include/` |
| `macnv-cuda` | `libcuda` (requires `macnv-wire` privately) |
| `macnv-cudart` | `libcudart` (requires `macnv-cuda` privately) |
| `macnv-cublas` | `libcublas` (requires `macnv-cuda` privately) |
| `macnv-metal` | `libmacnv_metal` (generated only when the Metal fabric is installed) |

```sh
export PKG_CONFIG_PATH="$(macnv sdk prefix)/lib/pkgconfig:$PKG_CONFIG_PATH"
cc demo.c $(pkg-config --cflags --libs macnv-cudart macnv-cublas) -o demo
```

Each module computes its prefix from `${pcfiledir}` and embeds `-Wl,-rpath` for the prefix's `lib/`, so the built program runs without `DYLD_LIBRARY_PATH`.

## CMake

```cmake
cmake_minimum_required(VERSION 3.20)
project(demo C)
find_package(macnv REQUIRED)
add_executable(demo demo.c)
target_link_libraries(demo PRIVATE macnv::cudart macnv::cublas)
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH="$(macnv sdk prefix)"
```

Imported targets: `macnv::wire`, `macnv::cuda` (links `macnv::wire`), `macnv::cudart` and `macnv::cublas` (both link `macnv::cuda`), and `macnv::metal`, each defined only when its library is present. The package also sets `MACNV_PREFIX`, `MACNV_VERSION`, `MACNV_INCLUDE_DIR`, `MACNV_LIB_DIR`, and `MACNV_NVCC`. `macnvConfig.cmake` resolves its own location with `REALPATH`, so a symlinked config still finds the real prefix.

## Wire client (`macnv/wire.h`)

`wire.h` defines Wire v3: framing, operation codes, the telemetry and power structs, and a small client API (`macnv_wire_connect`, `macnv_wire_call`, `macnv_wire_send_noreply`, `macnv_wire_query_telemetry`, `macnv_wire_slab_alloc`, `macnv_wire_power_get`, `macnv_wire_power_set`). It is pure C11 with no dependency on the driver sources, so any tool can talk to `macnvd` directly. `macnv-stat` is a complete reference client. The default socket is `/tmp/macnvd.sock` (`MACNV_SOCKET`). See [ARCHITECTURE.md](ARCHITECTURE.md#wire-v3) and [ADR 0001](adr/0001-uniform-slab-bundle-wire-v3.md).

## CUDA Driver API (`libcuda`)

`libcuda.dylib` implements the CUDA Driver API (`<macnv/cuda_driver.h>`) over one daemon connection per process:

- **Device and context:** `cuInit`, `cuDeviceGet*`, `cuDeviceTotalMem_v2`, `cuDeviceGetPCIBusId`, primary and explicit contexts, `cuDriverGetVersion`.
- **Memory:** `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemGetInfo_v2`, synchronous and async copies and memsets, pinned `cuMemHostAlloc` / `cuMemFreeHost` / `cuMemHostGetDevicePointer_v2`.
- **Modules and launch:** `cuModuleLoad`, `cuModuleLoadData(Ex)` (`.cubin` ELF), `cuModuleGetFunction`, `cuModuleGetGlobal_v2`, `cuLaunchKernel`, `cuLaunchKernelEx`, `cuLaunchCooperativeKernel`, function attributes including dynamic shared memory, and occupancy queries. Launches are pipelined without waiting for a reply.
- **Streams, events, and graphs:** streams with `cuStreamWaitEvent`, events with hardware GPU timestamps (`cuEventElapsedTime`), and stream capture into CUDA Graphs (`cuStreamBeginCapture_v2`, `cuGraphInstantiate*`, `cuGraphLaunch`, `cuGraphExecUpdate`).

Pinned host memory comes from persistent DART slabs, so the returned device pointer reaches the same physical pages the CPU writes. When pinned memory is unavailable, plain `cuMemHostAlloc` falls back to pageable memory and `CU_MEMHOSTALLOC_DEVICEMAP` requests fail with `CUDA_ERROR_OUT_OF_MEMORY`. Slabs are mapped so a `fork()`ed child never inherits them, and if the daemon connection drops every slab mapping becomes inaccessible (`PROT_NONE`) instead of aliasing memory a later client might receive. See [ARCHITECTURE.md](ARCHITECTURE.md#memory-model).

## CUDA Runtime API (`libcudart`) and cuBLAS (`libcublas`)

`libcudart.dylib` (`<macnv/cuda_runtime.h>`) layers the CUDA Runtime API on `libcuda`: implicit device and context, fat-binary and ELF64 extraction with C++ symbol demangling for `<<<...>>>` registration, `cudaMalloc`/`cudaMemcpy*`/`cudaMemset*`, symbols, pinned `cudaHostAlloc` / `cudaMallocHost` / `cudaHostGetDevicePointer`, streams, events, graphs, occupancy, and sticky error semantics (`cudaGetLastError`, `cudaPeekAtLastError`). Strided `cudaMemcpy2D` and `cudaMemcpy2DAsync` run on the GPU through `copy2d.sm_<XY>.cubin`.

`libcublas.dylib` (`<macnv/cublas_v2.h>`) provides cuBLAS v2 handles, streams, workspaces, and math modes, plus `cublasSgemm_v2`, `cublasSgemmBatched`, `cublasSgemmStridedBatched`, `cublasGemmEx`, `cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx` (FP32, FP16, and BF16 inputs; tensor-core paths with split-K that stay valid inside stream capture), and `cublasStrsmBatched`. Kernels come from `gemm.sm_<XY>.cubin`.

Both libraries look for their device kernels in `MACNV_KERNEL_DIR`, then `<lib>/../share/macnv/kernels`, then `$MACNV_HOME/share/macnv/kernels`, then `~/.local/macnv/share/macnv/kernels`. The SDK ships `sm_86` and `sm_120` kernels; see [HARDWARE.md](HARDWARE.md#device-kernels) for other targets.

The SDK serves a single GPU per daemon. `cudaMallocManaged` returns `cudaErrorNotSupported`, peer copies degrade to device-to-device copies on the one GPU, and CUDA virtual memory management and NCCL are not provided.

## Compiling CUDA code (`macnv-nvcc`)

```sh
macnv-nvcc -cubin -arch=sm_86 -o kernel.cubin kernel.cu    # device-only cubin for cuModuleLoad
macnv-nvcc -c -o kernel.o kernel.cu                         # split host+device Mach-O object
cc main.o kernel.o $(pkg-config --libs macnv-cudart) -o app
```

macOS has no native `nvcc`, so `macnv-nvcc` sends the device pass to a real NVIDIA `nvcc` over SSH (`MACNV_NVCC_SSH`) or in a local Linux container (Apple `container` or `docker`), then streams the `.cubin` or fat binary back atomically. In split mode the host pass runs locally with Clang `--cuda-host-only` against the CUDA header sysroot (`share/macnv/cuda-sysroot`, staged by `macnv runtime install cuda-headers`) and embeds the fat binary, which `libcudart` registers at load time. The SM architecture defaults to the live GPU (`macnv-stat --sm-arch`). See [CLI.md](CLI.md#compile-and-run).

## Metal fabric (`macnv-metal`)

`libmacnv_metal` turns memory shared with the NVIDIA GPU into Metal buffers without copying. Its public headers are pure C11 with no compile-time dependency on CUDA, `macnvd`, or Objective-C; the library links only `Metal.framework` and `Foundation.framework`.

- **Context:** `macnv_metal_ctx_create` / `macnv_metal_ctx_destroy`, `macnv_metal_get_device_info`.
- **Wrap:** `macnv_metal_buf_wrap` takes a 16 KiB-aligned host mapping, its NVIDIA GPU virtual address, and a size that is a non-zero multiple of 16 KiB, and returns an `MTLBuffer` backed by `newBufferWithBytesNoCopy:`. By default it fails with `-EXDEV` if Metal cannot make a zero-copy buffer; `MACNV_METAL_FLAG_ALLOW_STAGED` permits a staged fallback and `MACNV_METAL_FLAG_FORCE_STAGED` forces it for A/B comparisons.
- **Coherence:** `macnv_metal_buf_sync_to_nv` and `macnv_metal_buf_sync_to_metal` issue an ARM64 outer-shareable barrier (and the copies for staged buffers). `nv_gpuva` in `struct macnv_metal_buf_info` is the NVIDIA GPU virtual address of the same memory.
- **Ring:** `macnv_metal_ring_*` (`metal_ring.h`) is a single-producer/single-consumer FIFO of up to 64 fixed-stride slots for handing data between the GPUs, with `dmb oshst` publish and `dmb oshld` acquire barriers. `macnv_metal_ring_create_for_buf` builds one over a wrapped buffer.
- **CUDA adapter:** `macnv/metal_cuda.h` is a header-only adapter that allocates device-mapped pinned memory through caller-supplied `cuMemHostAlloc` / `cuMemHostGetDevicePointer` / `cuMemFreeHost` pointers (so no CUDA headers are needed) and wraps it as a zero-copy buffer, rolling everything back on error.
- **Compute helpers:** `macnv_metal_pipeline_compile_msl` and `macnv_metal_dispatch_1d` compile and dispatch simple Metal Shading Language kernels.

Teardown order matters: destroy rings first, then buffers (`macnv_metal_buf_destroy` returns `-EBUSY` while a ring holds one and waits for committed dispatches), then the context.

```c
#include <macnv/cuda_driver.h>
#include <macnv/metal.h>
#include <macnv/metal_cuda.h>

static int host_alloc(void **p, size_t n, unsigned f) { return (int)cuMemHostAlloc(p, n, f); }
static int host_devptr(uint64_t *d, void *p, unsigned f) { return (int)cuMemHostGetDevicePointer_v2(d, p, f); }
static int host_free(void *p) { return (int)cuMemFreeHost(p); }

int main(void) {
	const struct macnv_metal_cuda_fns fns = { host_alloc, host_devptr, host_free };
	macnv_metal_ctx_t *ctx;
	macnv_metal_buf_t *buf;
	struct macnv_metal_buf_info info;

	cuInit(0); /* plus a current context */
	macnv_metal_ctx_create(&ctx);
	macnv_metal_cuda_alloc(ctx, &fns, 1u << 20, 0, MACNV_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	macnv_metal_buf_get_info(buf, &info); /* info.cpu_ptr, info.nv_gpuva, info.mtl_buffer */
	/* ... write on one GPU, macnv_metal_buf_sync_to_metal(buf, 0, n), read on the other ... */
	macnv_metal_buf_destroy(buf);
	macnv_metal_ctx_destroy(ctx);
	return 0;
}
```

## Integrating third-party engines

Third-party C/C++, Rust, and Python engines can locate an active macnv installation without shelling out or hardcoding install paths.

### Standard build-system discovery (CMake and `pkg-config`)

- **Homebrew and `.pkg` installs** expose `macnv-*.pc` in `<brew>/lib/pkgconfig` or `/usr/local/lib/pkgconfig`, and symlink `macnvConfig.cmake` into `<brew>/lib/cmake/macnv/` or `/usr/local/lib/cmake/macnv/`, so `find_package(macnv)` and `pkg-config macnv-cuda` work without setting `CMAKE_PREFIX_PATH` or `PKG_CONFIG_PATH`.
- **Prefix installs (`install.sh`):** run `eval "$(macnv sdk env)"` or pass `-DCMAKE_PREFIX_PATH="$(macnv sdk prefix)"`.

### Canonical discovery pointer (`sdk.json`)

`macnv sdk register` (run automatically by `install.sh`, the release installer, and `macnv setup`) writes `~/.config/macnv/sdk.json`; `.pkg` installs also stage `/Library/Application Support/macnv/sdk.json`. Both follow `schema_version: 1`:

```json
{
  "schema_version": 1,
  "version": "0.1.0",
  "prefix": "/opt/macnv",
  "socket": "/tmp/macnvd.sock",
  "nvcc": "/opt/macnv/bin/macnv-nvcc",
  "pkgconfig_dir": "/opt/macnv/lib/pkgconfig",
  "cmake_dir": "/opt/macnv/lib/cmake/macnv",
  "libs": {
    "wire": "/opt/macnv/lib/libmacnv_wire.dylib",
    "cuda": "/opt/macnv/lib/libcuda.dylib",
    "cudart": "/opt/macnv/lib/libcudart.dylib",
    "cublas": "/opt/macnv/lib/libcublas.dylib",
    "metal": "/opt/macnv/lib/libmacnv_metal.dylib",
    "vulkan": "/opt/macnv/lib/libvulkan_nouveau.dylib"
  },
  "libraries": {
    "vulkan": "/opt/macnv/lib/libvulkan_nouveau.dylib"
  },
  "vulkan_icd": "/opt/macnv/share/vulkan/icd.d/nouveau_icd.json"
}
```

`libs.metal` is omitted when the Metal fabric is not installed. `libraries.vulkan` and `libs.vulkan` name the same NVK driver. `vulkan_icd` names the manifest in the prefix, not the loader's per-user copy. The Vulkan paths are optional. With older `sdk.json` files, discovery looks for the driver and manifest in the prefix layout above.

`macnv sdk register [--no-vulkan] [--force]` also makes NVK available to the Vulkan loader through `$XDG_DATA_HOME/vulkan/icd.d/macnv_nouveau_icd.json` (default `~/.local/share/vulkan/icd.d/macnv_nouveau_icd.json`). If you register before installing NVK, `macnv runtime install nvk` fills in the SDK paths and registers the driver when it becomes available.

- `--no-vulkan` sets `"vulkan_icd_disabled": true` in the user `sdk.json`. SDK discovery still works, but registration and subsequent NVK installs skip writing the loader file. Run `macnv sdk register` without the flag to clear the opt-out.
- Homebrew already provides a shared loader manifest. Registration skips the user copy and warns if the shared manifest points elsewhere. `--force` allows a user copy even with a shared manifest and also permits registration from a source checkout.
- `macnv sdk unregister` removes the matching user SDK pointer and loader file. `--system` operates on the system SDK pointer only.

### C / C++ / Rust FFI dynamic discovery (`<macnv/discover.h>`)

`<macnv/discover.h>` is a zero-dependency MIT-licensed C11/C++ header that resolves, in order:

1. Environment overrides (`MACNV_HOME`, `MACNV_SOCKET`, `MACNV_CUDA_LIB`, `MACNV_CUDART_LIB`, `MACNV_CUBLAS_LIB`, `MACNV_WIRE_LIB`, `MACNV_METAL_LIB`, `MACNV_VULKAN_LIB`, `MACNV_VULKAN_ICD`)
2. `~/.config/macnv/sdk.json`
3. `/Library/Application Support/macnv/sdk.json`
4. Well-known prefixes (`/opt/macnv`, `/opt/homebrew/opt/macnv/libexec`, `/usr/local/opt/macnv/libexec`, `~/.local/macnv`)

`struct macnv_discovery` exposes the NVK driver as `vulkan_lib` and the staged manifest as `vulkan_icd`. Each is an empty string if unavailable. Set `MACNV_VULKAN_LIB` and `MACNV_VULKAN_ICD` to absolute file paths to override them independently.

```c
#include <dlfcn.h>
#include <macnv/discover.h>
#include <stdio.h>

int main(void) {
	struct macnv_discovery d;
	if (macnv_discover(&d) != 0)
		return 1;
	if (d.cuda_lib[0] != '\0' && macnv_discover_daemon_online(d.socket_path)) {
		void *cuda = dlopen(d.cuda_lib, RTLD_NOW | RTLD_GLOBAL);
		printf("Loaded libcuda from %s (%p)\n", d.cuda_lib, cuda);
	}
	return 0;
}
```

`macnv_discover_with_opts` accepts explicit config paths and search prefixes, or ignores the environment, for tests and sandboxed hosts. Rust crates can read `sdk.json` directly with `serde_json` or bind `<macnv/discover.h>` via `bindgen` / `cc`.

### Python discovery (`macnv_discover.py`)

`<prefix>/share/macnv/python/macnv_discover.py` is a pure-stdlib Python module implementing the same 4-tier order:

```python
import macnv_discover

inst = macnv_discover.discover()
if inst and macnv_discover.is_daemon_online(inst.socket_path):
    cuda = macnv_discover.load_cuda(inst)
```

`MacnvInstall.vulkan_lib` and `MacnvInstall.vulkan_icd` expose the same paths and honor the same overrides as the C header. Each is `None` if unavailable.

It can also be invoked as a CLI (`python3 <prefix>/share/macnv/python/macnv_discover.py --json`).

## Compatibility

The SDK targets macOS 15.0 or newer on Apple Silicon. `libcuda`, `libcudart`, and `libcublas` export NVIDIA's standard C symbol names so existing CUDA programs link unchanged; macnv's own symbols use the `macnv_` / `MACNV_` prefix. The Wire v3 framing and the 344-byte telemetry layout are stable within this major version.
