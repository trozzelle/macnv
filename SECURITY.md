# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| `0.1.x` (latest release) | Yes |
| Pre-release builds from `main` | Best effort |

Security fixes land on `main` and the latest tagged `0.x` release.

## Reporting a vulnerability

Please **do not** open a public issue. Report privately through **GitHub Security Advisories** (Security > Advisories > Report a vulnerability) and include:

- what the issue is and its impact;
- reproduction steps or the affected file and function;
- macOS version, Mac model, GPU model, and whether `macnvd`, a client library, or `TinyGPU.app` is involved.

We aim to acknowledge reports within 72 hours and to coordinate a fix and advisory before public disclosure.

## Security model

macnv runs entirely in userspace with SIP enabled. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#process-and-security-model) for the full model.

### `macnvd`

- **Single GPU owner.** An exclusive `flock` on `$MACNV_LOCK_PATH` (default `~/.cache/macnv/macnvd.lock`, with missing parent directories created `0700`, falling back to `/tmp/macnvd-<uid>.lock`) is taken before `TinyGPU.app` is contacted or the GPU is booted. The file is opened `O_CLOEXEC | O_NOFOLLOW` and must be a regular, single-link file owned by the caller.
- **Client authentication.** The socket (default `/tmp/macnvd.sock`) is created with mode `0600`, an existing path is replaced only if it is a socket, every accepted connection's peer UID is checked with `getpeereid()`, and concurrent clients are capped at 128.
- **Shared Macs.** Set `MACNV_SOCKET` to a path inside a private `0700` directory so another local account cannot pre-create `/tmp/macnvd.sock`.
- **Client isolation.** Every client's device memory, modules, streams, events, graphs, and slab allocations live behind per-client opaque handles; raw daemon pointers never cross the wire, and everything a client owns is torn down when it disconnects.
- **Pinned-memory isolation.** A pinned DART slab serves one client process at a time and stays reserved for that process until it exits (`kqueue` `NOTE_EXIT`, with a polling fallback that never releases a live process's slabs). Slabs are zeroed before reuse, and a per-process quota (`--max-slabs-per-client`) bounds how many one process can hold. `libcuda` maps slabs `VM_INHERIT_NONE` and revokes them to `PROT_NONE` when its connection drops.
- **Firmware integrity.** NVIDIA GSP firmware is loaded only from external files whose SHA-256 matches a pinned value; a mismatch stops bring-up.
- **Power config.** `power.json` is written atomically with mode `0600`, size-limited, strictly parsed, and symlinks at its path are refused.
- **Wire parsing.** Frames are length-bounded (20 MiB payload, 16 slabs per message, 256 MiB per pinned allocation) and validated before use; descriptor counts must match the Slab Bundle prefix exactly.

### `TinyGPU.app`

macnv never modifies, re-signs, or forks `TinyGPU.app`. `macnv setup`, `macnv runtime install tinygpu`, and `./install.sh` verify a pinned SHA-256 of the download and Apple's signature (`codesign --verify --deep --strict` and `TeamIdentifier=9YG3G8543N`) before installing, and refuse to proceed on any mismatch. Never kill the DriverKit process directly (`IOPCIFamily` kernel panic risk); restarting `macnvd` is safe.

### Supply chain

Upstream sources and artifacts are pinned to commits or hashes: vendored `Davinchy/macuda` (`src/tinynv/`, `src/kernels/`), `linux-firmware` GSP `570.144` files, `TinyGPU.app`, and recipe upstreams. CUDA Toolkit headers and `nvcc` are used only from sources you configure (`MACNV_CUDA_INCLUDE_SRC`, `MACNV_NVCC_SSH`, or a container image) and are never redistributed. Official GitHub Release `.pkg` installers and release archives are Developer ID signed (Team ID pinned at verification) and Apple notarized; the release workflow refuses to publish when signing or notarization is unavailable, and only unpublished dry-run builds may be unsigned. Release binaries carry no Hardened Runtime exception entitlements, so library validation stays on. The release installer verifies archives against `SHA256SUMS` before extracting and only replaces an existing prefix that is already a macnv installation (never a source checkout or a home or system directory). Recipes build third-party code from source on your machine; review what you install.

### Scope notes

- Anything that can connect to `macnvd` as your user can use the GPU and its DMA memory. Treat the socket like a device node.
- `macnv-nvcc` sends your CUDA sources to the SSH host or container runtime you configure. Use a host you trust.
- A same-user process that forwards a received slab descriptor to another process out of band can keep that slab mapped after the original client exits; this is an accepted limit of the same-user trust model.
- Power changes can damage hardware if misused; see [docs/HARDWARE.md](docs/HARDWARE.md#5-operational-safety).
