# CONTEXT.md: Terminology and Boundaries

Canonical vocabulary for `macnv`. Use these terms in code, docs, and reviews.

## Terms

| Term | Meaning |
| --- | --- |
| **`macnv`** | The whole project: daemon, CUDA Driver/Runtime SDK, compiler driver, Metal fabric, CLI, and recipes. |
| **`macnv` CLI** | `bin/macnv`, the C++20 front end (`src/cli/`): `setup`, `doctor`, `status`, `daemon`, `service`, `power`, `gpu`, `runtime`, `nvcc`, `exec`, `sdk`, `app`, `uninstall`, `version`. Resolves its prefix from its own location, or `$MACNV_HOME`. |
| **`macnvd`** | Persistent userspace daemon that owns the attached NVIDIA GPU via `TinyGPU.app` and serves clients over Wire v3. |
| **`TinyGPU.app`** | Stock Apple-signed PCIDriverKit host (`TeamIdentifier=9YG3G8543N`). Never modified. |
| **`src/tinynv/`** | Vendored MIT-licensed C userspace NVIDIA GSP/MMU/QMD driver derived from `Davinchy/macuda` and `tinygrad`. |
| **Wire v3** | Framed little-endian binary RPC between clients and `macnvd`: magic `"MCNV"`, version `3`, `SCM_RIGHTS` slab bundles. |
| **DART slab** | Shared-memory region `macnvd` maps for GPU DMA and exports whole to one client as a file descriptor; backs pinned host memory. A slab serves one client at a time (`--max-slabs-per-client` caps how many one client process holds across its connections, including slabs still reserved for it). |
| **Retained slab** | A slab whose client connection is gone while the client's process, which received its descriptor, still runs. No other client can claim it until that process exits; it is then zeroed and released. |
| **SDK prefix** | Relocatable install tree (`~/.local/macnv`, `/opt/macnv`, or Homebrew `libexec`) staged by `scripts/install-prefix.sh`; also the content of a release archive `macnv-<version>-macos-arm64.tar.gz`. |
| **In-tree layout** | Running `build/macnv` from a source checkout: libraries and daemons come from `build/`, while opt-in apps install into `$MACNV_HOME` (else `~/.local/macnv`). |
| **`sdk.json`** | Discovery pointer to a prefix: `~/.config/macnv/sdk.json` (user, `macnv sdk register`) or `/Library/Application Support/macnv/sdk.json` (`.pkg`, `--system`). |
| **Recipe** | Opt-in build of a third-party app (`recipes/llama`, `recipes/sd`) against an installed prefix only; staged as `libexec/macnv/recipes/<app>/` and installed into `<prefix>/apps/<app>/`. Never built by `make` or `install.sh`. |
| **GPU lease** | `macnv gpu` `flock(2)` reservation of the Apple GPU (`metal`), the NVIDIA GPU (`cuda`/`nv`), or both, kept in `~/.local/state/macnv/gpu`. |
| **Hardware-verified** | Run end to end on physical hardware. Currently NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`). |
| **Experimental** | Supported in driver code (`GA10x`, `AD10x`, `GB20x`), not yet hardware-verified by maintainers. |

## Boundaries

- `libmacnv_wire`, `libcuda`, `libcudart`, `libcublas`, `libmacnv_metal`, `macnv-stat`, and `macnv` never link the `src/tinynv/` driver; they talk to `macnvd` over the Wire v3 socket. `macnv` reuses only the standalone `src/tinynv/sha256.c` to check firmware pins.
- `macnvd` only ever opens NVIDIA (`0x10de`) display/compute PCIe devices and never resets or maps non-NVIDIA devices (such as an AMD R9700 managed by `macrdna`).
- Firmware is external SHA-256-verified data, never committed, statically linked, or staged into release archives; CUDA Toolkit headers are likewise fetched locally (`share/macnv/cuda-sysroot`) and never redistributed.
- Recipes consume only the installed prefix, never the source or build tree.
- `macnv` is 100% MIT-licensed (zero GPL kernel code).

## Environment Variables

`MACNV_HOME`, `MACNV_SOCKET` (`/tmp/macnvd.sock`), `MACNV_GAMING` (literal `1` enables the gaming preset), `MACNV_LOCK_PATH`, `MACNV_DEVICE`, `MACNV_FW_DIR`, `MACNV_FW_CACHE_DIR`, `MACNV_POWER_CONFIG`, `MACNV_GPU_STATE_DIR`, `MACNV_TINYGPU_APP`, `MACNV_CUDA_LIB`, `MACNV_CUDART_LIB`, `MACNV_CUBLAS_LIB`, `MACNV_WIRE_LIB`, `MACNV_METAL_LIB`, `MACNV_KERNEL_DIR`, `MACNV_CUDA_ARCH`, `MACNV_CUDA_SYSROOT`, `MACNV_NVCC_SSH`, `MACNV_CUDA_IMAGE`, `MACNV_CONTAINER_BIN`, `MACNV_APP_SRC_DIR`. Full reference: [docs/CLI.md](docs/CLI.md#environment-variables).
