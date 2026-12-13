# Hardware and Transport Reference

Platform constraints, supported GPUs, firmware, Thunderbolt notes, and the `TinyGPU.app` transport that macnv uses.

## 1. Host platform

| Property | Requirement or constraint |
| --- | --- |
| Architecture | Apple Silicon (`arm64`, 16 KiB VM and DART pages) |
| macOS | 15.0 or newer |
| Interconnect | Thunderbolt PCIe tunneling to an external GPU enclosure or dock |
| SIP | **Enabled**; no kernel extension or custom-signed DriverKit extension is used |
| DMA mappings | Stock `TinyGPU.app` keeps at most 128 DMA mappings per session and frees none before the session ends; `macnvd` maps persistent slab pools once instead (see [ARCHITECTURE.md](ARCHITECTURE.md#memory-model)) |
| Apple GPU | Any Metal-capable Apple Silicon GPU for the zero-copy Metal fabric |

When running as a LaunchAgent, keep model files on internal storage. A headless agent cannot answer the macOS permission prompt for `/Volumes/*`.

## 2. Supported GPUs

| GPU | PCI ID / target | Status |
| --- | --- | --- |
| NVIDIA GeForce RTX 3090 (`GA102`, Ampere) | `10de:2204` / `sm_86` | **Hardware-verified** over Thunderbolt |
| Apple Silicon GPU, Metal fabric peer (`M5 Max`) | Metal | **Hardware-verified** as the Apple-side peer of the RTX 3090 |
| Other Ampere (`GA10x`) | `10de:XXXX` / `sm_86` | Experimental / unrun |
| Ada Lovelace (`AD10x`) | `10de:XXXX` / `sm_89` | Experimental / unrun |
| Blackwell (`GB20x`) | `10de:XXXX` / `sm_120` | Experimental / unrun |

**Hardware-verified** means the maintainers have run the stack end to end on that hardware. **Experimental / unrun** means `libtinynv` carries code paths for the family (VBIOS falcon boot and channel classes for Ampere and Ada, FSP chain-of-trust boot and new channel, compute, and copy classes for Blackwell) and macnv does not special-case it, but the maintainers have not run macnv on it. Reports, including failures, are welcome; see [CONTRIBUTING.md](../CONTRIBUTING.md).

### Verified surfaces on the RTX 3090

The following ran on an NVIDIA GeForce RTX 3090 attached over Thunderbolt to an Apple Silicon `M5 Max` host:

- `macnvd` bring-up through stock `TinyGPU.app`, GSP-RM `570.144` boot, and clean `SIGTERM` unload;
- `libcuda`: device memory, host↔device and device↔device copies, memset, `.cubin` module load, `NOREPLY`-pipelined launches, CUDA Graph capture and replay, `cuEventElapsedTime` hardware timestamps, and VRAM reclamation after an abrupt client exit;
- `libcudart`: device properties, memory info, copies, `cudaMemcpy2DAsync` through `copy2d.sm_86.cubin`, graphs, and event timing;
- `libcublas`: `cublasSgemm_v2` (all transpose combinations), `cublasGemmEx` FP16→FP16, FP16→FP32, and BF16→FP32, `cublasGemmStridedBatchedEx`, and GEMM captured into a CUDA Graph, all checked against a CPU reference;
- persistent pinned DART slabs (`cuMemHostAlloc`, `cuMemHostGetDevicePointer_v2`, `cudaHostGetDevicePointer`) and slab reclamation after an abrupt client exit;
- zero-copy Apple Silicon Metal ↔ RTX 3090: a 4-slot cross-GPU ring round trip and a Metal → cuBLAS SGEMM → Metal round trip inside one shared slab, both bit-exact against a CPU reference;
- power telemetry over `POWER_GET` and the read-only `POWER_SET` path (see [Power telemetry](#power-telemetry)).
- opt-in `llama` (`llama.cpp` `b11379`, CUDA `sm_86` + Metal) and `sd` (`stable-diffusion.cpp` `master-1203-da1c031`, CUDA `sm_86`) recipes: end-to-end CMake builds via `macnv-nvcc`, plus `test-backend-ops` on `CUDA0` (`ADD`, `RMS_NORM`, `SOFT_MAX`, `GET_ROWS`, `ROPE`, `MUL_MAT` — 1,300/1,300 checks) and `MTL0` (`ADD` — 82/82 checks) in the same binary.

### Firmware

`macnvd` loads NVIDIA GSP-RM `570.144` firmware from external files at runtime; it never embeds them, and the repository never contains them. Each file is pinned by SHA-256 and checked again when it is loaded; a mismatch stops bring-up. The pinned set comes from upstream `linux-firmware`:

| Directory | Files | Used by |
| --- | --- | --- |
| `nvidia/ga102/gsp/` | `gsp-570.144.bin`, `bootloader-570.144.bin`, `booter_load-570.144.bin`, `booter_unload-570.144.bin` | Ampere; `gsp-570.144.bin` is the GSP-RM image every family loads |
| `nvidia/ad102/gsp/` | `bootloader-570.144.bin`, `booter_load-570.144.bin`, `booter_unload-570.144.bin`, `scrubber-570.144.bin` | Ada |
| `nvidia/gb202/gsp/` | `fmc-570.144.bin`, `bootloader-570.144.bin` | Blackwell |

Fetch and verify the whole set with:

```sh
macnv runtime install firmware-all
```

which installs into `$XDG_DATA_HOME/macnv/firmware` (default `~/.local/share/macnv/firmware`). From a source checkout, `scripts/fetch-firmware.sh` does the same. Resolution order: `macnvd --firmware-dir`, then `MACNV_FW_DIR`, then the user data directory, then `<prefix>/share/macnv/firmware`. An explicit directory that is invalid is an error.

### Device kernels

`libcudart` and `libcublas` load prebuilt device kernels named after the live GPU's compute capability (`copy2d.sm_<XY>.cubin`, `gemm.sm_<XY>.cubin`) from `MACNV_KERNEL_DIR`, then `<lib>/../share/macnv/kernels`, then `$MACNV_HOME/share/macnv/kernels`, then `~/.local/macnv/share/macnv/kernels`. The SDK ships `sm_86` and `sm_120` builds. On a GPU with no matching kernel (for example Ada, `sm_89`), `cudaMemcpy2D*` falls back to row-by-row copies and cuBLAS GEMM returns `CUBLAS_STATUS_NOT_INITIALIZED`; build the kernels from `src/kernels/` with `macnv-nvcc -cubin -arch=sm_89` and point `MACNV_KERNEL_DIR` at the output directory.

### Selecting a GPU

`macnvd --device <auto|index:N|pci:10de:XXXX>` (or `MACNV_DEVICE`) chooses the card. `auto` takes the first NVIDIA display or compute device. Only vendor `0x10de` devices with PCI base class `0x03` are ever reset or mapped.

### Mixed-vendor setups

If an AMD (`0x1002`) or other non-NVIDIA card is also attached through `TinyGPU.app`, the device ordering that IOKit reports can place it first. macnv scans every device with read-only config-space reads before any reset, selects the NVIDIA device, and exits without resetting anything if none is present. This lets macnv run side by side with an AMD userspace driver that owns a different GPU on the same Mac. `macnv doctor` reports both NVIDIA and non-NVIDIA devices on the bus.

### Power telemetry

On the RTX 3090 with GSP-RM `570.144`, NVIDIA's MIT-licensed `open-gpu-kernel-modules` `570.144` interface exposes only read-only RUSD power limits (`enforcedmW`, live board power) and publishes no MIT command ID or struct for writable power limits or fan RPM/PWM. `macnv power show` and `macnv-stat` therefore report live power and the enforced limit, with the default, minimum, and maximum bounds shown as unknown (`0` on the wire), and `macnv power set` answers `EOPNOTSUPP`. Fan RPM and PWM are not reported. If a future MIT-documented firmware interface exposes writable limits, `macnvd` validates requests against the reported bounds and refuses a cap above the default unless `--allow-over-default` is given.

## 3. Thunderbolt enclosures

Any Thunderbolt enclosure that exposes the GPU's PCIe function through `TinyGPU.app` can work.

- Check the enclosure PSU rating against the GPU's board power; an RTX 3090 draws up to its 350 W default limit plus transients.
- Ampere and Ada cards boot from their VBIOS and are unloaded cleanly at `macnvd` exit, so the next start opens a cold card.
- Blackwell cards boot through the FSP chain of trust and, by default, stay resident at exit and are reset on the next open. Upstream `libtinynv` reports that at least one Blackwell board and enclosure combination does not recover from that reset; on such setups, starting `macnvd` with `TINYNV_UNLOAD=1` unloads the firmware at exit instead. This path is unrun by the macnv maintainers.

## 4. The stock `TinyGPU.app` transport

macnv uses the unmodified, Apple-signed, notarized `TinyGPU.app` PCIDriverKit extension (`org.tinygrad.tinygpu.driver2`, `TeamIdentifier=9YG3G8543N`). It matches PCI display-class devices and registers the IOService `tinygpu`.

Install it with `macnv setup` (guided) or `macnv runtime install tinygpu` (pinned download, SHA-256 check, `codesign --verify --deep --strict`, `TeamIdentifier` check, install to `/Applications/TinyGPU.app` or `$MACNV_TINYGPU_APP`). Approve it under System Settings > General > Login Items & Extensions > Driver Extensions > TinyGPU if macOS asks, then run `macnv doctor`.

Other processes cannot open the IOService directly, because the entitlement belongs to `TinyGPU.app`'s own bundle. By default `macnvd` and `macnv-probe` spawn a private `TinyGPU server` child (from `$MACNV_TINYGPU_APP`, else `/Applications/TinyGPU.app`) in a `0700` temporary directory, connect to its Unix socket, and terminate that child cleanly on shutdown; setting `--tinygpu-socket` or `TINYNV_SOCKET` attaches to an externally managed server instead. Over that socket `macnvd` speaks the TinyGPU protocol: probe, BAR mapping, system-memory mapping by file descriptor, config read and write, reset, and MMIO. Every request after selection is addressed to the selected device, so multi-device servers are driven correctly.

## 5. Operational safety

- **Never kill the `TinyGPU.app` DriverKit process.** Terminating a DriverKit extension that owns a live PCIe device can panic the kernel through `IOPCIFamily`. Stopping or restarting `macnvd` is safe: it unloads GSP-RM on `SIGINT` or `SIGTERM`, and `TinyGPU.app` releases its DMA records when the socket closes.
- **Power.** Raising a cap above the default (`macnv power set <W> --allow-over-default`) on hardware that supports it increases thermal and PSU load. Check enclosure headroom and watch temperatures with `macnv status` after any change. Settings persist in `~/.config/macnv/power.json` (`$MACNV_POWER_CONFIG`).
- **Shared Macs.** By default the socket is `/tmp/macnvd.sock` with mode `0600`, owned by the daemon's user, and every client's UID is checked. On a multi-user Mac, set `MACNV_SOCKET` to a path inside a private `0700` directory (for example `~/.cache/macnv/macnvd.sock`) so no other account can pre-create the default path.
