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

## Pinned Host Memory Slabs

`cuMemHostAlloc` / `cudaHostAlloc` memory comes from shared-memory slabs that `macnvd` maps into the GPU's DMA address space and hands to each client as a file descriptor:

| `macnvd` option | Default | Meaning |
| --- | --- | --- |
| `--slabs N` | `2` | Slabs mapped at startup (max 16) |
| `--max-slabs N` | `8` | Slab growth ceiling (max 16) |
| `--max-slabs-per-client N` | `max(1, max-slabs / 2)` (`4` with the defaults) | Slabs one client process may hold at once, over all of its connections and the slabs still reserved for it, clamped to `1..max-slabs` |
| `--slab-mib N` | `64` | Slab size in MiB (max 512) |

- A slab serves exactly one client at a time, so at most `max-slabs` clients hold pinned memory concurrently, and no single client process can take more than `max-slabs-per-client` of them, however many connections it opens and even while slabs of its closed connections are still reserved for it. One request is at most `MACNV_SLAB_MAX_ALLOC_BYTES` (256 MiB, `<macnv/wire.h>`). When pinned memory is unavailable, plain `cuMemHostAlloc` falls back to pageable memory, while `CU_MEMHOSTALLOC_DEVICEMAP` requests fail with `CUDA_ERROR_OUT_OF_MEMORY`.
- A slab whose descriptor a client received stays reserved for that client's **process** until the process exits, even after its connection closes, because the process may still have the slab mapped. `macnvd` watches the process (kqueue `NOTE_EXIT`) and then zeroes the slab before any other client can get it. A slab whose descriptor went out on a reply that then failed to send is treated as received, since part of that reply may have arrived; slabs whose descriptor was never sent are zeroed and released immediately. If the process cannot be watched through kqueue, `macnvd` polls it instead and never releases its slabs while it is alive.
- When `libcuda` loses its daemon connection, it immediately replaces every slab mapping with an inaccessible (`PROT_NONE`) reservation and forgets the slab-backed allocations: stale pointers fault instead of reading or writing memory that may later belong to someone else. On macOS slab mappings are not inherited across `fork()`: a child process of a client never sees the parent's pinned memory, so the slab is free to be reclaimed once the client process itself exits.
- Accepted residual limit: a same-user process that forwards a received slab descriptor to a third process out of band lets that third process keep the slab mapped after the original client exits. `macnvd` only tracks the process it delivered the descriptor to.

## Power Limits

When the GPU only reports its enforced power limit (read-only), `POWER_GET` returns that limit in `power_limit_current_mw` and leaves `power_limit_default_mw`, `power_limit_min_mw` and `power_limit_max_mw` at `0`, meaning unknown; `POWER_SET` of the limit then answers `EOPNOTSUPP`.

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
