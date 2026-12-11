# macnv

**A userspace NVIDIA GPU driver daemon and relocatable CUDA SDK for Apple Silicon Macs over Thunderbolt, with System Integrity Protection enabled.**

`macnv` runs a persistent multi-client userspace daemon (`macnvd`) over stock Apple-signed `TinyGPU.app`, exposing a relocatable CUDA SDK:

- **Core transport & Driver API:** `libmacnv_wire.dylib`, `libcuda.dylib` (pinned zero-copy DART slabs via `cuMemHostAlloc` / `cuMemHostGetDevicePointer_v2`, hardware GPU event timestamps via `cuEventElapsedTime`), `macnv-stat`, `macnv-probe`
- **CUDA Runtime API:** `libcudart.dylib` (fatbin/ELF64 extraction & demangling, pinned `cudaHostAlloc` / `cudaHostGetDevicePointer`, streams, hardware-timed events, CUDA Graphs, `cudaMemcpy2DAsync` via staged `copy2d.sm_<XY>.cubin`)
- **cuBLAS v2:** `libcublas.dylib` (FP32/FP16/BF16 GEMM, strided/batched GEMM, TRSM, capture-safe split-K, dynamic `gemm.sm_<XY>.cubin` loading)
- **Zero-copy Metal fabric & power management:** `libmacnv_metal.dylib` (`<macnv/metal.h>`, `<macnv/metal_ring.h>`, `<macnv/metal_cuda.h>`), persistent DART slab pool (`macnv_slab_pool`), atomic `power.json` persistence & daemon power manager (graceful read-only telemetry fallback when GSP-RM does not expose a writable power-limit RPC)
- **Compiler & packaging:** `macnv-nvcc` (`-cubin` device-only and `-c` split host+device modes), `macnv-fetch-cuda-headers`, relocatable `pkg-config` (`macnv-wire`, `macnv-cuda`, `macnv-cudart`, `macnv-cublas`, `macnv-metal`), CMake (`macnv::wire`, `macnv::cuda`, `macnv::cudart`, `macnv::cublas`, `macnv::metal`), and 4-tier `sdk.json` discovery

## Hardware Support

| GPU | PCI ID / target | Status |
| --- | --- | --- |
| NVIDIA GeForce RTX 3090 (`GA102`) over Thunderbolt | `10de:2204` / `sm_86` | **Hardware-verified** (`macnvd`, persistent DART slabs, `libcuda`, `libcudart`, `libcublas`, zero-copy Apple Silicon Metal ↔ RTX 3090 ring & cuBLAS SGEMM, CUDA Graphs, GPU event timing, power telemetry) |
| Other Ampere (`GA10x`), Ada (`AD10x`), Blackwell (`GB20x`) | `10de:XXXX` | Experimental / community-tested |

`macnv` only ever opens NVIDIA (`0x10de`) devices and safely coexists side-by-side with `macrdna` on the same Mac.

## Build & Test

```sh
make all
make test-asan
make lint
bash scripts/fetch-firmware.sh
make install-prefix PREFIX="$HOME/.local/macnv"
bash tests/test_sdk_consumer.sh
```
## License

MIT License ([LICENSE](LICENSE)). See [LICENSES/THIRD_PARTY_LICENSES.md](LICENSES/THIRD_PARTY_LICENSES.md) for `Davinchy/macuda`, `tinygrad`, and external NVIDIA firmware notices.
