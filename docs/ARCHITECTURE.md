# Architecture

macnv is a userspace NVIDIA GPU driver stack and relocatable CUDA SDK for Apple Silicon. It keeps System Integrity Protection enabled by never loading kernel code of its own: PCIe access goes through the stock, Apple-signed `TinyGPU.app` DriverKit extension, and everything above it runs as ordinary user processes. Every line of macnv, including the vendored driver core, is MIT-licensed; there is no GPL kernel code anywhere in the stack.

Terminology follows [CONTEXT.md](../CONTEXT.md).

## Components

| Component | Role |
| --- | --- |
| `TinyGPU.app` (`org.tinygrad.tinygpu.driver2`) | Stock Apple-signed PCIDriverKit host (`TeamIdentifier=9YG3G8543N`). Maps BARs, provides DMA-able system memory, config-space access, and reset over a local socket. Never modified or re-signed. |
| `macnvd` | Persistent daemon. Owns the selected NVIDIA GPU, boots NVIDIA GSP-RM firmware through the vendored driver core, and serves CUDA and Vulkan clients over Wire v3 on a Unix socket. |
| `src/tinynv/` (`libtinynv`) | Vendored MIT-licensed C userspace NVIDIA driver (GSP boot, RPC, MMU, QMD compute submission, copy engines) derived from `Davinchy/macuda` and `tinygrad`. Linked only into `macnvd` and `macnv-probe`. |
| `macnv-probe` | One-shot bring-up diagnostic: opens the GPU through the same host layer and reports probe and boot readiness. |
| `libmacnv_wire` | Wire v3 client transport: framing, `SCM_RIGHTS` slab bundles, `NOREPLY` pipelining, telemetry and power helpers. |
| `libcuda` | CUDA Driver API (`cu*`) over `libmacnv_wire`: contexts, device memory, modules (`.cubin`), launches, streams, events with hardware GPU timestamps, CUDA Graphs, and pinned DART slab host memory. |
| `libcudart` | CUDA Runtime API (`cuda*`) over `libcuda`: fat-binary/ELF64 extraction and kernel registration, streams, events, graphs, `cudaHostAlloc`, and `cudaMemcpy2D*` through a staged `copy2d.sm_<XY>.cubin`. |
| `libcublas` | cuBLAS v2 over `libcuda`: FP32/FP16/BF16 GEMM, strided and batched GEMM, batched TRSM, and capture-safe split-K, using a staged `gemm.sm_<XY>.cubin`. |
| `libmacnv_metal` | Zero-copy bridge between Apple Silicon Metal buffers and NVIDIA-visible pinned host memory, with an N-slot single-producer/single-consumer cross-GPU handoff ring. |
| `libmacnv_wsi_metal` | Zero-copy `CAMetalLayer` presenter over `libmacnv_metal`. The Vulkan driver loads it on the first surface support or capabilities query, or when creating a swapchain. |
| `libvulkan_nouveau` | Mesa 26.2.4 NVK for Vulkan 1.4 compute, offscreen graphics, and windowed presentation (`VK_EXT_metal_surface`, `VK_MVK_macos_surface`, `VK_KHR_swapchain`, `VK_KHR_present_wait`). The macOS backend shares `libmacnv_wire` and `macnvd` with CUDA. |
| `macnv`, `macnv-stat`, `macnv-nvcc` | Unified CLI, telemetry client, and CUDA compiler driver (`.cu` to `.cubin` or split host+device `.o`). |

## Vulkan driver discovery

The release archive and macOS package pair `lib/libvulkan_nouveau.dylib` with `lib/libmacnv_wsi_metal.dylib` and `share/vulkan/icd.d/nouveau_icd.json`. Its relative library path lets the prefix move as a unit. The driver resolves `libmacnv_wire` beside itself via `@loader_path`. It has no direct link to AppKit, Metal, CoreGraphics or the presenter. Headless enumeration, compute and surface creation leave the presenter unloaded. LLVM and the SPIR-V translator are build tools, not runtime dependencies.

`macnv sdk register` preserves the staged API version and publishes an absolute library path in a per-user `macnv_nouveau_icd.json`. Homebrew publishes the same filename under its shared Vulkan directory using the stable `opt` path. Neither registration replaces other drivers. Without a running daemon NVK reports zero devices, leaving other ICDs available. `macnv exec vulkan` instead selects the staged manifest for one process.

## Request path

```text
 client process ──(Wire v3, Unix socket 0600)──▶ macnvd ──(TinyGPU socket)──▶ TinyGPU.app ──▶ PCIe / Thunderbolt
        ▲                                          │
        └──────── MAP_SHARED DART slabs (SCM_RIGHTS) ◀──────────┘
```

`libcuda`, `libcudart`, `libcublas`, `libmacnv_metal`, `macnv-stat`, and `macnv` never link `src/tinynv/`. They reach the GPU only through `macnvd`, so many processes share one warm, already-booted GPU.

Inside the daemon:

- **`macnvd_server`:** the `poll()` loop, socket setup, peer checks, and signal-driven shutdown. While a Vulkan client has deferred work (a wait, a queued bind or exec, or a channel draining), the loop wakes every millisecond to check the GPU semaphores and fences it depends on.
- **`macnvd_cuda`:** Wire v3 dispatch, per-client resource tables, `NOREPLY` error latching, and disconnect teardown. It drives the GPU only through an injectable `struct macnvd_ops` table, so the whole protocol layer runs offline under ASan/UBSan against a mock.
- **`macnvd_vk`:** the Vulkan opcodes: per-client VMs, buffer objects, channels and sync objects. It never waits on the GPU, so one client never stalls the loop for another: binds wait in a queue for their semaphores, an exec the channel's ring has no room for waits in a per-channel queue, a wait is answered once satisfied or timed out, and a channel destroyed with work in flight is closed once that work retires or a 2 s drain time passes. A disconnecting client's busy channels drain side by side in the same way, and its VMs, buffer objects and CUDA client are released after them. It drives the GPU only through an injectable `struct macnvd_vk_ops` table, and shares each connection's client identity, slab descriptors and slab retention with `macnvd_cuda`.
- **`macnvd_tinynv`:** the production `macnvd_ops` and `macnvd_vk_ops` backends over `libtinynv`.
- **`macnvd_power`:** the power manager behind an injectable hardware-ops table, with `power.json` persistence.

## Wire v3

Framed little-endian binary RPC over `AF_UNIX` `SOCK_STREAM` with magic `0x4D434E56` (`"MCNV"`) and version `3`. Design rationale: [ADR 0001](adr/0001-uniform-slab-bundle-wire-v3.md).

- Every message starts with one fixed 24-byte header `sendmsg()`; file descriptors (`SCM_RIGHTS`) are attached only to that header.
- When a reply carries slabs (`MACNV_FLAG_HAS_SLAB_FDS`), its payload begins with a uniform Slab Bundle prefix: a bundle header, one descriptor per attached file descriptor, then the operation payload.
- Status codes are `0` or a negative canonical Linux `asm-generic` errno magnitude (`-MACNV_LX_*`), so clients decode errors identically on every host.
- Payloads are capped at 20 MiB, at most 24 slabs travel per message, each copy chunk and module image is at most 16 MiB, and one pinned allocation is at most 256 MiB.
- **Operation ranges:** `0x000` ping, `0x001`–`0x00F` Vulkan, `0x010`–`0x012` telemetry and power, `0x100`–`0x11A` CUDA compute, `0x200`–`0x202` shared-memory slabs.
- **`NOREPLY` pipelining:** requests flagged `MACNV_FLAG_NOREPLY` get no reply; `libcuda` sends kernel launches this way. A failed `NOREPLY` request latches its error on the client unless a pending Vulkan wait receives it. The next synchronizing request to arrive reports the latched error (first error wins). Slab operations refuse `NOREPLY`; of the Vulkan operations only `VK_EXEC` accepts it.
- **Vulkan:** `VK_INFO`, `VK_DEV_CREATE`/`VK_DEV_DESTROY` (an isolated GPU address space whose 16 KiB semaphore page lives in one of the client's shared slabs and arrives as its slab descriptor), `VK_BO_ALLOC`/`VK_BO_FREE` (video memory, or host memory in a client-mappable slab), `VK_VM_BIND` (map, unmap, sparse), `VK_CHAN_CREATE`/`VK_CHAN_DESTROY`, `VK_EXEC` (raw pushbuffers with semaphore waits and signals), `VK_SYNC_CREATE`/`VK_SYNC_DESTROY`/`VK_SYNC_WAIT`/`VK_SYNC_SIGNAL`/`VK_SYNC_QUERY`, and `VK_TIMESTAMP`. `VK_INFO` also reports the live DART-backed GTT budget (`gart_total_bytes`, `gart_free_bytes`); NVK clamps its system-memory heap to it and reports usage through `VK_EXT_memory_budget`. The semaphore page's slab is mappable read-write: `VK_SYNC_SIGNAL` never lowers a value, but a client writing the page directly can, and only for its own address space; the channels' fences and other clients' pages live elsewhere. A `VK_VM_BIND` checks every op before the first runs, so a request refused for its arguments changes nothing; a driver or resource failure part way stops it with the earlier ops applied. With waits it is answered at once and runs when they are reached, in order per address space; without waits but behind a queued bind it is answered once its ops ran. A `VK_EXEC` the ring has no room for is queued on its channel and answered once submitted; a `VK_SYNC_WAIT` is answered when its semaphores are reached, when it times out, or with the error of failed work that was to signal it; a `VK_CHAN_DESTROY` of a channel with work in flight is answered once the channel is closed. These deferred replies can arrive after replies to later requests on the same connection, so a client with several requests in flight matches replies by `req_id`. Objects still referenced refuse to be destroyed (`-EBUSY`), and a disconnecting client's objects are released in reverse order.
- **Vulkan failures:** a `VK_EXEC` that cannot be queued or submitted, or a queued `VK_VM_BIND` that fails, reports its error to unsatisfied waits naming its signals as well as to the requester if a reply is due. A channel fault reported by GSP-RM fails queued execs with `-EIO`, and fails a `VK_SYNC_WAIT` with `-EIO` when an unmet entry cannot complete because its VM has a faulted channel (a wait for any entry fails only when every unmet entry is on a faulted VM; a wait that is satisfied still succeeds). A stalled channel without a reported fault can wait indefinitely for room, as can a channel awaiting a host signal. Clients that need a deadline can use `NOREPLY` with a timed `VK_SYNC_WAIT`.
- **Telemetry:** `struct macnv_telemetry_resp` is a fixed 344-byte layout carrying PCI IDs, compute capability, SM count, the live `sm_arch` string (for example `sm_86`), chip and marketing names, sensor validity bits, temperatures, power, clocks, utilization, VRAM, slab-pool usage, client count, and uptime. `macnv-stat --sm-arch` and `macnv-nvcc` use it to choose the device ISA.

The authoritative definition is `include/macnv/wire.h` in the installed prefix.

## Memory model

- **16 KiB pages.** Apple Silicon VM and DART granularity; every shared mapping is 16 KiB aligned.
- **Two DMA pools.** Stock `TinyGPU.app` keeps at most 128 DMA mappings per session and never unmaps one before the session ends. `macnvd` therefore suballocates all host DMA memory from persistent `MAP_SHARED` slab pools mapped once:
  - a **daemon-private pool** (`2` to `8` × 64 MiB) for GSP queues, boot memory, sensors, and copy staging, whose descriptors never leave the daemon;
  - a **client-exportable pool** for pinned host memory (`--slabs`, default `2`; `--max-slabs`, default `8`; `--slab-mib`, default `64`; at most `24` slabs). `macnvd --gaming`, `MACNV_GAMING=1`, or `macnv service install --gaming` selects `4` initial and `14` maximum slabs of `130` MiB each (sized with 2 MiB alignment slack so eight 16 MiB chunks pack per slab on 2 MiB DART boundaries) and defaults `TINYNV_DESC_MB=4` so private CUDA descriptors fit inside the initial private slabs.
- **Shared DART window.** Both pools share Apple Silicon's roughly `2,047` MiB DART IOVA window per TinyGPU session. The recommended client budget of `1,856` MiB caps the GTT size reported by `VK_INFO`, not actual mappings. `macnvd` warns if the configured client pool can exceed it. The gaming preset's `1,820` MiB client cap (`1,792` MiB of 2 MiB-aligned 16 MiB chunks) leaves room for active private slabs, though both pools may not reach their maxima simultaneously.
- **Whole-slab ownership.** A client slab serves exactly one client process at a time; two clients never share an exported descriptor. Each allocation is mapped into the GPU's MMU, so `cuMemHostGetDevicePointer_v2` and `cudaHostGetDevicePointer` return a real GPU virtual address with no staging copy.
- **Per-process quota.** `--max-slabs-per-client` (default `max(1, max-slabs / 2)`, or `14` with `--gaming`) caps the slabs one client process holds across all its connections, including slabs still retained for it. `VK_INFO` reports free GTT as the whole slabs a new client can claim or grow, up to this quota and the reported GTT size. Active, retained and scrubbing slabs are unavailable even if only partly used.
- **Process-lifetime retention.** A slab whose descriptor reached a client stays retained for that client's process until the process exits, even after its connection closes, because the process may still have the slab mapped. `macnvd` watches the process with a `kqueue` `EVFILT_PROC` / `NOTE_EXIT` watch, then zeroes the slab before any other client can get it. If the watch cannot be armed for any reason other than `ESRCH`, `macnvd` polls the process instead and never releases its slabs while it is alive. A reply that carried a descriptor but failed part-way is treated as delivered.
- **Client-side fail-closed mappings.** `libcuda` maps each received slab `VM_INHERIT_NONE`, so a `fork()`ed child never inherits pinned memory. When it loses its daemon connection, it replaces every slab mapping in place with an inaccessible `PROT_NONE` reservation and forgets slab-backed allocations, so stale pointers fault instead of touching memory that may later belong to someone else.
- **Pageable fallback.** When pinned memory is unavailable, plain `cuMemHostAlloc` falls back to pageable memory; `CU_MEMHOSTALLOC_DEVICEMAP` requests fail with `CUDA_ERROR_OUT_OF_MEMORY`.
- **Zero-copy to Metal.** `libmacnv_metal` wraps a 16 KiB-aligned slab slice with `newBufferWithBytesNoCopy:`, so the Apple GPU and the NVIDIA GPU see the same physical pages without a staging copy. The ring publishes with an ARM64 outer-shareable store barrier (`dmb oshst`) and acquires with the matching load barrier (`dmb oshld`).

The accepted residual limit: a same-user process that forwards a received slab descriptor to a third process out of band lets that third process keep the slab mapped after the original client exits. `macnvd` only tracks the process it delivered the descriptor to.

## Device selection

Before any reset or BAR mapping, `macnvd` probes every device that `TinyGPU.app` exposes using read-only `CMD_PROBE` and `CMD_CFG_READ` requests and selects an NVIDIA (`0x10de`) display or compute device (PCI base class `0x03`). Non-NVIDIA devices, such as an AMD GPU managed by another driver on the same Mac, are never reset or mapped. Design rationale: [ADR 0002](adr/0002-nvidia-safe-multi-device-selection.md).

| Selector | Meaning |
| --- | --- |
| `auto` (default) | first NVIDIA display/compute device |
| `index:N` | `TinyGPU` device index `N` (`0`–`15`), still required to be an NVIDIA display/compute device |
| `pci:10de:XXXX` | first NVIDIA display/compute device with that PCI device ID, for example `pci:10de:2204` |

Set it with `macnvd --device` or `MACNV_DEVICE`. If no NVIDIA device matches, `macnvd` exits without touching any hardware.

## Process and security model

- **Single GPU owner.** `macnvd` takes an exclusive `flock` on `$MACNV_LOCK_PATH` (`--lock-path`), else `~/.cache/macnv/macnvd.lock`, else `/tmp/macnvd-<uid>.lock`, before it contacts `TinyGPU.app` or boots the GPU, and holds it through full GPU teardown. Default lock directories are verified to be non-symlink, caller-owned, and non-group/world-writable (`0700` when created). The lock is opened `O_CLOEXEC | O_NOFOLLOW`, normalized to `0600`, must be a regular single-link file owned by the caller, and records the holding daemon's PID for diagnostics.
- **Same-user clients only.** The listen socket (`/tmp/macnvd.sock`, override `MACNV_SOCKET` or `--socket`, validated against `sun_path` before GPU boot) is created `0600`; an existing path is replaced only if it is a caller-owned socket. Every accepted connection's peer UID is checked with `getpeereid()`, and the peer PID is recorded for slab retention. Concurrent clients are capped at 128. On shared Macs, put the socket in a private directory.
- **Per-client isolation.** Device pointers, modules, kernels, streams, events, graphs, slab allocations, and Vulkan address spaces, buffer objects, channels, and sync objects are tracked per client behind opaque IDs; raw daemon pointers never cross the wire. When a client disconnects, cleanly or by crash, `macnvd` drains its work and destroys everything it owned in reverse dependency order; Vulkan channels with work still in flight drain alongside other clients' requests rather than ahead of them.
- **Clean restarts and live diagnostics.** `SIGINT`, `SIGTERM`, and `SIGHUP` are armed on a self-pipe before GPU initialization and checked between bring-up stages. `SIGUSR1` is armed alongside them to dump DART slab-pool occupancy and per-client Vulkan GART/VRAM breakdowns to `stderr` (`macnvd.log`) without stopping the daemon or blocking while a CUDA worker operation holds the driver. `macnvd` drains clients, unloads GSP-RM, stops any private `TinyGPU server` child, and releases the GPU lock last. After a hard kill, the next private startup takes that lock and checks the recorded server's executable before stopping it. Attach-only startup leaves the record and external server alone. Never kill the `TinyGPU.app` DriverKit process.

## Bring-up and teardown

`macnvd` validates its socket path, logs its version and build ID, arms its stop self-pipe, acquires the GPU lock, resolves and SHA-256 verifies the GSP firmware, and opens the `TinyGPU.app` transport. By default `macnvd` spawns a private `TinyGPU server` child (from `$MACNV_TINYGPU_APP`, else `/Applications/TinyGPU.app`) on a `0700` temporary socket directory and tears it down on exit or crash; passing `--tinygpu-socket` or setting `TINYNV_SOCKET` attaches to an externally managed server without killing it on exit. `macnvd` then selects the NVIDIA device read-only, creates both slab pools, boots the GPU (VBIOS falcon boot on Ampere and Ada, FSP chain of trust on Blackwell, then GSP-RM), starts the power manager, and begins accepting clients. Teardown runs in reverse order, with the GPU lock released only after GPU destruction finishes.

Firmware is never linked into any binary or committed to the repository. `macnvd` resolves the firmware root (a directory containing `nvidia/<chip>/gsp/*.bin`) from `--firmware-dir`, then `MACNV_FW_DIR`, then the user data directory (`$XDG_DATA_HOME/macnv/firmware`, default `~/.local/share/macnv/firmware`), and finally relative to its own executable (`<prefix>/share/macnv/firmware` when installed). An explicit directory that is invalid is an error; it does not fall through. See [HARDWARE.md](HARDWARE.md#firmware).

## Power

`macnvd_power` owns the power limit and fan PWM behind an injectable hardware-ops table. Settings persist atomically to `power.json` (`$MACNV_POWER_CONFIG`, else `$XDG_CONFIG_HOME/macnv/power.json`, else `~/.config/macnv/power.json`) and are replayed at startup with the precedence `--power-limit`, then `power.json`, then the boot default. When GSP-RM exposes no writable power-limit RPC, as on the RTX 3090 with GSP-RM `570.144`, the manager degrades to read-only telemetry: `POWER_GET` reports the enforced limit and leaves the default, minimum, and maximum bounds at `0` (unknown), and `POWER_SET` answers `EOPNOTSUPP`. `--no-power-control` makes the manager telemetry-only on any GPU.

## Universal `arm64 + x86_64` Vulkan client stack

`macnvd`, `macnv`, `macnv-probe`, `macnv-stat`, and the CUDA/cuBLAS libraries remain native `arm64`. To let Rosetta 2 (`x86_64`) applications such as Wine and CrossOver connect to native `arm64` `macnvd` over the same Wire v3 Unix socket, the four Vulkan client libraries — `libmacnv_wire.dylib`, `libmacnv_metal.dylib`, `libmacnv_wsi_metal.dylib`, and `libvulkan_nouveau.dylib` — can be built as universal `arm64 + x86_64` Mach-O binaries (`make nvk-universal` / `scripts/build-nvk.sh --universal`; enabled by default in release archives, `.pkg`, and Homebrew). `tests/test_macnv_wire_abi.c` pins Wire v3 struct sizes, alignments, and field offsets identically on both `arm64` and `x86_64`, and `scripts/verify-nvk.sh --require-universal` verifies Mach-O install names, `@loader_path` `LC_RPATH`, deployment target (`<= 15.0`), system-only dependencies, and signatures on every architecture slice.

## Licensing boundary

All macnv source, including vendored `src/tinynv/` and the device kernels under `src/kernels/`, is MIT-licensed. NVIDIA GSP firmware is fetched externally under its own redistribution terms and verified by SHA-256; NVIDIA CUDA Toolkit headers are staged locally by `macnv-fetch-cuda-headers` and never committed. See [LICENSE](../LICENSE) and [LICENSES/THIRD_PARTY_LICENSES.md](../LICENSES/THIRD_PARTY_LICENSES.md).
