# CONTEXT.md: Terminology and Boundaries

Canonical vocabulary for `macnv`. Use these terms in code, docs, and reviews.

## Terms

| Term | Meaning |
| --- | --- |
| **`macnv`** | The whole project: daemon, CUDA Driver/Runtime SDK, compiler driver, Metal fabric, CLI, and recipes. |
| **`macnvd`** | Persistent userspace daemon that owns the attached NVIDIA GPU via `TinyGPU.app` and serves clients over Wire v3. |
| **`TinyGPU.app`** | Stock Apple-signed PCIDriverKit host (`TeamIdentifier=9YG3G8543N`). Never modified. |
| **`src/tinynv/`** | Vendored MIT-licensed C userspace NVIDIA GSP/MMU/QMD driver derived from `Davinchy/macuda` and `tinygrad`. |
| **Wire v3** | Framed little-endian binary RPC between clients and `macnvd`: magic `"MCNV"`, version `3`, `SCM_RIGHTS` slab bundles. |
| **DART slab** | Shared-memory region `macnvd` maps for GPU DMA and exports whole to one client as a file descriptor; backs pinned host memory. A slab serves one client at a time (`--max-slabs-per-client` caps how many one client process holds across its connections, including slabs still reserved for it). |
| **Retained slab** | A slab whose client connection is gone while the client's process, which received its descriptor, still runs. No other client can claim it until that process exits; it is then zeroed and released. |
| **SDK prefix** | Relocatable install tree (`~/.local/macnv`, `/opt/macnv`, or Homebrew `libexec`). |
| **Hardware-verified** | Run end to end on physical hardware. Currently NVIDIA GeForce RTX 3090 (`10de:2204`, `GA102`, `sm_86`). |
| **Experimental** | Supported in driver code (`GA10x`, `AD10x`, `GB20x`), not yet hardware-verified by maintainers. |

## Boundaries

- `libmacnv_wire`, `libcuda`, `libcudart`, `libcublas`, `libmacnv_metal`, `macnv-stat`, and `macnv` never link `src/tinynv/`; they talk to `macnvd` over the Wire v3 socket.
- `macnvd` only ever opens NVIDIA (`0x10de`) display/compute PCIe devices and never resets or maps non-NVIDIA devices (such as an AMD R9700 managed by `macrdna`).
- Firmware is external SHA-256-verified data, never committed or statically linked.
- `macnv` is 100% MIT-licensed (zero GPL kernel code).

## Environment Variables

`MACNV_HOME`, `MACNV_SOCKET` (`/tmp/macnvd.sock`), `MACNV_LOCK_PATH`, `MACNV_DEVICE`, `MACNV_FW_DIR`, `MACNV_CUDA_LIB`, `MACNV_CUDA_ARCH`, `MACNV_NVCC_SSH`, `MACNV_CUDA_IMAGE`, `MACNV_CONTAINER_BIN`.
