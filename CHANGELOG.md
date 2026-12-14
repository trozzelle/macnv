# Changelog

All notable changes to macnv are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.3] - 2026-12-13

### Added
- **Daemon version reporting & mismatch detection:** `macnvd` now reports its version in the Wire v3 telemetry, CUDA info, and Vulkan info responses (`daemon_version[16]`, reusing the 16-byte reserved tail with zero ABI change on `arm64` or `x86_64`). `macnv doctor` and `macnv service status` display the running daemon version and warn with `macnv service restart` remediation when it does not match the installed `macnv` version (including legacy `<= 0.3.2` daemons). `macnv-stat` displays the sanitized daemon version in both human and `--json` output, and connecting CUDA (`cuInit`) and Vulkan (`macnv_wire_vk_info`) clients log a one-time warning to `stderr` on mismatch.
- **Post-upgrade daemon restart guidance:** Homebrew formula caveats and in-place upgrades via `scripts/install-release.sh` now remind users to run `macnv service restart` so the running LaunchAgent matches the upgraded CLI and Vulkan/CUDA libraries.

### Hardware status
- **Hardware-verified:** NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`) over Thunderbolt with an Apple Silicon `M5 Max` host: live `macnv doctor` and `macnv service status` version mismatch detection against a running `v0.3.2` daemon, plus full offline ASan/UBSan, cross-architecture `arm64 + x86_64` Wire v3 ABI, and installer verification.
- **Unrun:** other Ampere (`GA10x`), Ada (`AD10x`, `sm_89`), and Blackwell (`GB20x`, `sm_120`) GPUs.

## [0.3.2] - 2026-12-13

### Fixed
- **Vulkan graphics channel restricted priv access map (`bufferId` 10):** Vulkan VMs now map and promote the restricted priv access map (`PRIV_ACCESS_MAP`, `bufferId` 10) alongside the unrestricted map (`bufferId` 11). Removed the macOS `#ifndef __APPLE__` workaround skipping `NV9097_SET_FALCON04` (`NVK_MME_SET_PRIV_REG`) in `patches/mesa/0001-nvk-macos-build.patch` so Mesa NVK natively configures conservative rasterization, FP helper-invocation memory loads, and warp exception masks without GSP-RM channel faults or SM/MMU faults on non-fullscreen triangles (fixing D3D11/DXVK rendering).
- **Faulted Vulkan wait wakeup (`VK_SYNC_WAIT`):** Added throttled, idle-channel-skipping per-VM fault detection (`tinynv_vk_vm_faulted` / `macnvd_vk_ops.vm_faulted`) so unsatisfied `VK_SYNC_WAIT` requests on a faulted VM wake immediately with `-EIO` (`VK_ERROR_DEVICE_LOST`) following `WAIT_ANY`/`WAIT_ALL` and satisfied-wins semantics instead of hanging until deadline.

### Hardware status
- **Hardware-verified:** NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`) over Thunderbolt with an Apple Silicon `M5 Max` host: `test-nvk-live`, `test_macnvd_vk_live`, native `arm64` and Rosetta 2 `x86_64` helper-invocation shader readback, and D3D11/DXVK gaming via universal `libvulkan_nouveau.dylib` with zero channel faults.
- **Unrun:** other Ampere (`GA10x`), Ada (`AD10x`, `sm_89`), and Blackwell (`GB20x`, `sm_120`) GPUs.

## [0.3.1] - 2026-12-13

### Fixed
- **Automatic `TinyGPU server` lifecycle:** `macnvd` and `macnv-probe` now automatically spawn and manage a private `TinyGPU server` child (from `$MACNV_TINYGPU_APP`, else `/Applications/TinyGPU.app`) on a `0700` temporary socket directory and tear it down cleanly on shutdown or fatal signals. `--tinygpu-socket` and `TINYNV_SOCKET` remain supported as attach-only overrides. `macnv service install` and `scripts/macnv-service.sh` forward `MACNV_TINYGPU_APP` into the LaunchAgent plist.
- **Daemon lock, signal, and socket hardening:** `macnvd` logs its version and build ID before GPU boot, validates the listen socket path up front, and treats an empty `MACNV_SOCKET` as unset. It handles `SIGINT`, `SIGTERM`, and `SIGHUP` before GPU initialization, validates default lock directories and `0600` lockfile mode, records the holder PID, checks stale socket ownership, and holds the GPU lock through CUDA/Vulkan/GSP teardown. After a forced shutdown, the next private startup checks for and stops an orphaned TinyGPU server under the same lock.
- **LaunchAgent validation and service helper parity:** `macnv service install` and `scripts/macnv-service.sh` reject overlong `--socket` paths and XML 1.0 forbidden non-characters (`U+FFFE`/`U+FFFF`), and `scripts/macnv-service.sh` now supports `--gaming`.
- **Release installer safety:** `scripts/install-release.sh` now resolves physical parent paths, enforces case-insensitive and file-identity protected-prefix checks immediately before staging, and emulates POSIX word splitting when invoked under `zsh`.
- **Gaming launcher:** The generated `macnv-wine` launcher forwards CrossOver Vulkan environment variables whenever CrossOver is selected (auto-detected, `--crossover`, or `--wine`) with caller `CX_ENV` applied last.

### Added
- **Source installer NVK flags:** `./install.sh` still installs the core, CUDA SDK, and Metal fabric without requiring Vulkan build tools. Use `--with-nvk` to build NVK or `--universal` for arm64 + x86_64 NVK and client libraries. Both normal installs and `--stage-existing` include NVK from `build/nvk/install` if present unless `--no-nvk` is set. `scripts/install-prefix.sh` accepts the same options.

### Hardware status
- **Hardware-verified:** NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`) over Thunderbolt with an Apple Silicon `M5 Max` host: zero-config `macnv-probe` and `macnvd --gaming` automatic private `TinyGPU server` lifecycle in an isolated process group, `0600` lockfile with holder PID and busy-lock diagnostics, `.tinygpu` server record creation and cleanup, live `macnv status` / `macnv-stat --json` / zero-env-var `vulkaninfo --summary` (GA102 + MoltenVK), and `0.25 s` clean GSP-RM unloads on `SIGTERM`, `SIGHUP`, and process-group `SIGINT`.
- **Unrun:** other Ampere (`GA10x`), Ada (`AD10x`, `sm_89`), and Blackwell (`GB20x`, `sm_120`) GPUs.

## [0.3.0] - 2026-12-13

### Added
- **Universal `arm64 + x86_64` Vulkan client stack & gaming recipe:** `make nvk-universal`, `macnv runtime install nvk --universal`, release archives, `.pkg`, and Homebrew now ship universal `arm64 + x86_64` slices for `libvulkan_nouveau.dylib`, `libmacnv_wire.dylib`, `libmacnv_metal.dylib`, and `libmacnv_wsi_metal.dylib` so Rosetta 2 applications can talk to native `arm64` `macnvd` (verified by `make test-wire-abi` and per-slice `scripts/verify-nvk.sh --require-universal`). Added the opt-in `gaming` recipe (`recipes/gaming/`, DXVK `2.6.1`, `vkd3d-proton` `2.14.1`, universal Khronos `Vulkan-Loader` `1.4.363.0`, CrossOver bottle routing), the `macnv gaming <install|bottle|run>` CLI shortcut, universal Vulkan loader preference in `macnv exec vulkan`, and architecture slice / presenter checks in `macnv doctor`.
- **Gaming DART budget:** `macnvd --gaming`, `MACNV_GAMING=1`, or `macnv service install --gaming` selects `4` initial and `12` maximum `128` MiB slabs. The `1,536` MiB client cap leaves room for active daemon-private slabs in Apple Silicon's shared DART IOVA window (about `2,047` MiB per TinyGPU session). `macnvd` warns above the recommended `1,792` MiB client budget, which caps reported GTT but does not limit mappings. The slab limit rises from `16` to `24`.
- **Zero-copy Mac-screen Vulkan WSI (`libmacnv_wsi_metal`):** Mesa 26.2.4 NVK presents NVIDIA-rendered frames on macOS via `MTLBuffer` → `MTLTexture` → `CAMetalLayer` (`VK_KHR_surface`, `VK_EXT_metal_surface`, `VK_MVK_macos_surface`, `VK_KHR_swapchain`, `VK_KHR_swapchain_mutable_format`, `VK_KHR_present_id`, `VK_KHR_present_wait`). The driver loads `libmacnv_wsi_metal.dylib` on the first surface support or capabilities query, or when creating a swapchain. Headless compute and surface creation do not load the presenter, and the driver no longer links AppKit directly.

### Changed
- **Vulkan host-visible memory:** Even without `--gaming`, `macnvd` now reports the per-client DART slab quota and live per-process free capacity through Wire v3 `VK_INFO`. NVK caps its system-memory heap at that quota instead of host RAM size (`256` MiB by default, `1,536` MiB with `--gaming`) and reports the live budget through `VK_EXT_memory_budget`.

### Hardware status
- **Hardware-verified:** NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`) over Thunderbolt with an Apple Silicon `M5 Max` host: zero-copy Mac-screen Metal WSI presentation (`FIFO`, `MAILBOX`, `vkWaitForPresentKHR`, `NSWindow` resize with `VK_SUBOPTIMAL_KHR`, `VK_MVK_macos_surface` Retina scaling, `vkcube`), `macnvd --gaming` `1,536` MiB DART GTT heap clamping and live `VK_EXT_memory_budget` drop and recovery across multi-slab allocations, `arch -x86_64` Rosetta 2 Vulkan enumeration and 20-frame zero-copy Metal WSI presentation against native `arm64` `macnvd --gaming` through the universal Khronos Vulkan loader, real `macnv gaming install` staging and isolated CrossOver bottle lifecycle (`cmd /c ver`, `enable`, `status`, `disable`), concurrent CUDA + Vulkan coexistence, and clean GSP-RM unloads.
- **Unrun:** end-to-end Direct3D game rendering inside CrossOver on hardware; other Ampere (`GA10x`), Ada (`AD10x`, `sm_89`), and Blackwell (`GB20x`, `sm_120`) GPUs.

## [0.2.0] - 2026-12-12

### Added
- **Headless Vulkan 1.4:** `make nvk` builds a relocatable Mesa 26.2.4 NVK driver for compute and offscreen graphics. Vulkan and CUDA applications can share one running `macnvd`.
- **Vulkan discovery:** Release archives, the macOS package and Homebrew include NVK. `macnv setup` and `macnv sdk register` enable discovery alongside other Vulkan drivers. Use `macnv exec vulkan` to select NVK for one command, `macnv doctor` to check registration, and `macnv runtime install nvk` or `remove nvk` to manage the driver.
- **Wire v3 Vulkan operations (`0x001`–`0x00F`):** `macnvd` serves isolated GPU address spaces with a shared semaphore page in the client's own slab, video-memory and client-mappable host buffer objects, map/unmap/sparse binds (queued behind semaphore waits when asked), multi-engine channels with raw pushbuffer submission, and sync objects. No Vulkan client ever stalls the daemon for another: waits, binds queued behind semaphores, execs waiting for ring room, and channels destroyed with work in flight are all finished asynchronously, with their replies sent when they complete (so replies on one connection can arrive out of order and are matched by `req_id`). `MACNV_WIRE_VERSION` stays `3`; CUDA clients are unaffected.

### Hardware status
- **Hardware-verified:** NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`) over Thunderbolt with an Apple Silicon `M5 Max` host: headless Vulkan 1.4 (`1.4.354`) automatic discovery alongside MoltenVK via `vulkaninfo --summary`, compute shader readback, 128×128 tiled 3D color/depth/stencil draw and readback, threaded timeline semaphores, sparse bind idle and alias reclaim, concurrent CUDA + Vulkan coexistence on one `macnvd`, `macnv exec vulkan`, `macnv doctor` Vulkan checks, and clean GSP-RM unloads.
- **Experimental / unrun:** other Ampere (`GA10x`), Ada (`AD10x`, `sm_89`), and Blackwell (`GB20x`, `sm_120`) GPUs. Driver code paths exist; the maintainers have not run macnv on them.

## [0.1.1] - 2026-12-12

### Fixed
- **Homebrew Mach-O relocation and Hardened Runtime signature preservation:** separated macOS dylib (`@loader_path`) and executable (`@executable_path/../lib`, `@executable_path/../../lib`, `@executable_path`) `LC_RPATH` entries so no two entries resolve to the same directory, added `preserve_rpath` to `packaging/homebrew/macnv.rb.in` so Homebrew leaves `@rpath` dylib install names and Developer ID signatures intact (preventing ad-hoc re-signing that broke Hardened Runtime library validation on `macnvd` and `macnv-stat`), and strengthened `brew test`, `scripts/install-prefix.sh`, and release CI verification to enforce unique resolved `LC_RPATH`s and execute `macnv-stat --help` and `macnvd --help`.

## [0.1.0] - 2026-12-12

First release of macnv.

### Added
- **`macnvd` userspace driver daemon:** owns an NVIDIA GPU through stock Apple-signed `TinyGPU.app` with SIP enabled, using the vendored MIT-licensed `libtinynv` (`src/tinynv/`, derived from `Davinchy/macuda` and `tinygrad`) to boot GSP-RM `570.144`. Multi-client Wire v3 server on a `0600` Unix socket with same-UID peer checks, a 128-client cap, single-GPU lockfile, per-client resource isolation with crash-safe disconnect teardown, and clean GSP unload on `SIGINT`/`SIGTERM`.
- **Wire v3 protocol (`<macnv/wire.h>`, `libmacnv_wire`):** header-attached `SCM_RIGHTS` framing with a uniform Slab Bundle prefix, canonical Linux errno status codes, `NOREPLY` launch pipelining with latched errors, a 344-byte telemetry layout carrying the live `sm_arch`, and power get/set operations.
- **NVIDIA-safe multi-device selection:** `--device auto|index:N|pci:10de:XXXX` (`MACNV_DEVICE`); the scan uses read-only config reads and never resets or maps non-NVIDIA devices.
- **External, SHA-256-pinned GSP firmware:** `scripts/fetch-firmware.sh` fetches the pinned `linux-firmware` `570.144` set for Ampere (`ga102`), Ada (`ad102`), and Blackwell (`gb202`); firmware is verified again at load and never committed or linked.
- **CUDA Driver API (`libcuda`):** contexts, device memory, copies and memsets, `.cubin` modules, launches, streams, events with hardware GPU timestamps (`cuEventElapsedTime`), CUDA Graph capture and replay, `cuDeviceGetByPCIBusId`, and pinned `cuMemHostAlloc` / `cuMemHostGetDevicePointer_v2`.
- **CUDA Runtime API (`libcudart`):** fat-binary/ELF64 extraction and demangling, pinned `cudaHostAlloc` / `cudaHostGetDevicePointer`, `cudaDeviceGetByPCIBusId`, streams, hardware-timed events, CUDA Graphs, and `cudaMemcpy2DAsync` through a staged `copy2d.sm_<XY>.cubin`.
- **cuBLAS v2 (`libcublas`):** FP32/FP16/BF16 GEMM, strided and batched GEMM, batched TRSM, and capture-safe split-K, loading `gemm.sm_<XY>.cubin` for the live GPU (prebuilt for `sm_86` and `sm_120`), plus fail-closed `cublasLt` link-compatibility entry points (`libcublasLt.dylib` symlink and `libcudadevrt.a` stub for CMake CUDA consumers).
- **`macnv-nvcc` compiler driver:** `-cubin` device-only, `-c` split host+device, `-dlink`, and host link modes with CMake `FindCUDAToolkit` and `enable_language(CUDA)` discovery, response-file expansion, device compilation over SSH or in a local container, and live SM-architecture detection; `macnv-fetch-cuda-headers` stages CUDA Toolkit headers locally and patches CCCL `__APPLE__` semaphore visibility for Clang host compilation.
- **Persistent DART slab pools:** a daemon-private pool for driver DMA and a client-exportable pool for pinned memory (`--slabs`, `--max-slabs`, `--max-slabs-per-client`, `--slab-mib`), staying within `TinyGPU.app`'s 128-mapping session limit.
- **Zero-copy Metal fabric (`libmacnv_metal`):** wraps pinned slabs as `MTLBuffer`s with `newBufferWithBytesNoCopy:`, an N-slot single-producer/single-consumer cross-GPU ring with ARM64 outer-shareable barriers, a header-only CUDA adapter (`<macnv/metal_cuda.h>`), and Metal compute helpers.
- **Power manager:** `POWER_GET`/`POWER_SET` with atomic `power.json` persistence and startup replay, degrading to read-only telemetry when GSP-RM exposes no writable power-limit RPC.
- **Unified `macnv` CLI:** `setup`, `uninstall`, `daemon`, `status`/`stat`, `doctor`, `power`, `gpu`, `service`, `logs`, `runtime`, `nvcc`, `exec`, `sdk`, `app`, and `version`, with the `com.macnv.macnvd` LaunchAgent and a FIFO Metal/CUDA GPU scheduler. `macnv power set` and `macnv power reset` accept `--no-save` as an alias for `--no-persist`.
- **Relocatable SDK prefix:** public headers under `include/macnv/`, `pkg-config` modules (`macnv-wire`, `macnv-cuda`, `macnv-cudart`, `macnv-cublas`, `macnv-metal`), `macnvConfig.cmake` (`macnv::wire`, `macnv::cuda`, `macnv::cudart`, `macnv::cublas`, `macnv::metal`), and 4-tier discovery through `sdk.json`, `<macnv/discover.h>`, and `macnv_discover.py`.
- **Opt-in recipes:** `llama` (llama.cpp CUDA backend, plus an NVIDIA + Apple GPU layer split) and `sd` (stable-diffusion.cpp CUDA backend), installed under `<prefix>/apps/`.
- **Installers, CI, and release pipeline:** `./install.sh`, a checksum-verified release installer that only replaces an existing macnv installation and keeps installed recipe apps and CUDA headers across upgrades, Developer ID signed and notarized `.pkg` (`/opt/macnv`) and archives (publishing fails closed without signing and notarization; binaries keep Hardened Runtime library validation), Homebrew formula rendering, SHA-pinned GitHub Actions CI and release workflows, ADRs, Code of Conduct, and issue/PR templates.
- **Contributor tooling:** `.gitattributes` (LF line endings, binary `.cubin` kernels, language-aware diffs) and an opt-in `.pre-commit-config.yaml` that runs `make lint` and `make format-check`.

### Security
- Pinned slabs serve one client process at a time and stay retained for that process until it exits (`kqueue` `NOTE_EXIT` with a fail-closed polling fallback), are zeroed before reuse, and are bounded by a per-process quota. `libcuda` maps slabs `VM_INHERIT_NONE` and revokes them to `PROT_NONE` when its daemon connection drops.

### Hardware status
- **Hardware-verified:** NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`) over Thunderbolt with an Apple Silicon `M5 Max` host: `macnvd` bring-up and clean unload, `libcuda`, `libcudart`, `libcublas` (numerical parity against a CPU reference), CUDA Graphs, GPU event timing, persistent pinned slabs, zero-copy Apple Silicon Metal ↔ RTX 3090 ring and cuBLAS SGEMM round trips, read-only power telemetry, and end-to-end CMake builds of the `llama` (`llama.cpp` `b11379`) and `sd` (`stable-diffusion.cpp` `master-1203-da1c031`) recipes including `test-backend-ops` on `CUDA0` (1,300/1,300 checks across `ADD`, `RMS_NORM`, `SOFT_MAX`, `GET_ROWS`, `ROPE`, `MUL_MAT`) and `MTL0` (`ADD`, 82/82 checks) in the same binary.
- **Experimental / unrun:** other Ampere (`GA10x`), Ada (`AD10x`, `sm_89`), and Blackwell (`GB20x`, `sm_120`) GPUs. Driver code paths exist; the maintainers have not run macnv on them.
- **Offline only so far:** the unified CLI and packaging tooling are covered by offline tests; full end-to-end model inference benchmarks on the RTX 3090 are unrun.

[Unreleased]: https://github.com/trozzelle/macnv/compare/v0.3.3...HEAD
[0.3.3]: https://github.com/trozzelle/macnv/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/trozzelle/macnv/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/trozzelle/macnv/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/trozzelle/macnv/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/trozzelle/macnv/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/trozzelle/macnv/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/trozzelle/macnv/releases/tag/v0.1.0
