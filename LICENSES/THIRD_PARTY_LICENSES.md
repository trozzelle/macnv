# Third-Party Licenses & Attributions

`macnv` itself is MIT-licensed ([LICENSE](../LICENSE)). The components below are vendored or fetched externally under their respective licenses.

## Vendored Components

### `Davinchy/macuda` (`src/tinynv/`, `src/kernels/`, `share/macnv/kernels/`)
- **Source:** `https://github.com/Davinchy/macuda` (pinned commit `e797e313654ad1c7dd86d60667751ab3872c3a12`)
- **License:** MIT License
- **Copyright:** Copyright (c) 2026 Antonio Torres
- **Notice:** `libtinynv` (`src/tinynv/`) is derived from `Davinchy/macuda` (`cuda-shim/libtinynv`), which is a C port of the userspace NVIDIA driver in `tinygrad` (`tinygrad/runtime/ops_nv.py`). The 2D copy and GEMM device kernels (`src/kernels/copy2d.cu`, `src/kernels/gemm.cu`, and prebuilt `.cubin` objects under `share/macnv/kernels/`) are vendored from `Davinchy/macuda` (`cuda-shim/libtinycudart` and `cuda-shim/libtinycublas`).
### `tinygrad`
- **Source:** `https://github.com/tinygrad/tinygrad`
- **License:** MIT License
- **Copyright:** Copyright (c) 2024, the tiny corp

## External Runtime & Build Dependencies (Not Committed)

### Mesa 26.2.4 (NVK, NIL, NAK)
- **Source:** `https://gitlab.freedesktop.org/mesa/mesa.git`, tag `mesa-26.2.4`, commit `96cb43121031992b85767f9c1be8f3f48e22b1d2`. The optional headless Vulkan driver is built from source with the MIT-licensed macnv patches.
- **License:** Mesa uses MIT and other permissive licenses. See the individual source notices and Mesa’s `docs/license.rst`. No Linux kernel driver, libdrm or Nouveau winsys is linked.
- **Rust dependencies:** Mesa’s source wraps fetch `paste` 1.0.14, `rustc-hash` 2.1.1, `syn` 2.0.87, `quote` 1.0.35, `proc-macro2` 1.0.86 and `unicode-ident` 1.0.12 (MIT or Apache-2.0; `unicode-ident` also includes Unicode-DFS-2016 data). LLVM, Clang and the SPIR-V translator are host build tools only.

### NVIDIA GSP Firmware (`570.144`)
- **Source:** Upstream `linux-firmware` (`0a6871b19abf5d6e024b5d208b101ae53e7fa0de`), fetched by `scripts/fetch-firmware.sh` and SHA-256 verified at install and load time.
- **License:** NVIDIA redistributable unmodified firmware license in `linux-firmware`. Never statically linked into binaries or committed to this repository.

### Stock `TinyGPU.app`
- **Source:** `https://github.com/tinygrad/tinygpu_releases` (`org.tinygrad.tinygpu.driver2`, Apple-signed `TeamIdentifier=9YG3G8543N`).
- **License:** MIT License (Copyright (c) tiny corp). Installed externally and never modified or re-signed.
