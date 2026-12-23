# macnv

[![CI](https://github.com/trozzelle/macnv/actions/workflows/ci.yml/badge.svg)](https://github.com/trozzelle/macnv/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform: macOS 15+ Apple Silicon](https://img.shields.io/badge/platform-macOS%2015%2B%20%7C%20Apple%20Silicon-black.svg)
![SIP: Enabled](https://img.shields.io/badge/SIP-enabled-brightgreen.svg)

> [!WARNING]
> **macnv is in early beta.** Expect some instability as we test, fix bugs, and tune performance.
>
> Our initial testing is on the NVIDIA GeForce RTX 3090 (`GA102-300`). If you try macnv on other hardware, please [open an issue](https://github.com/trozzelle/macnv/issues/new) and tell us what worked and what didn’t. [Contributions](CONTRIBUTING.md) are welcome!

**A userspace NVIDIA GPU driver daemon and relocatable CUDA SDK for Apple Silicon Macs over Thunderbolt, with System Integrity Protection enabled.**

macnv runs a persistent multi-client userspace daemon (`macnvd`) on top of the stock, Apple-signed `TinyGPU.app` DriverKit extension. No kernel extension, no patched DriverKit extension, and no SIP changes. On top of the daemon it ships a relocatable SDK: the CUDA Driver API (`libcuda`), CUDA Runtime API (`libcudart`), cuBLAS v2 (`libcublas`), a `macnv-nvcc` compiler driver, and a zero-copy Apple Silicon Metal ↔ NVIDIA memory fabric, all managed by the `macnv` CLI. See [Acknowledgments](#acknowledgments) for the upstream projects and libraries macnv builds on.

[Hardware support](#hardware-support) · [Install](#install) · [Quick start](#quick-start) · [SDK](#sdk-quickstart) · [Opt-in apps](#opt-in-app-recipes) · [Documentation](#documentation) · [Acknowledgments](#acknowledgments)

---

## Hardware support

| GPU | PCI ID / target | Status |
| --- | --- | --- |
| NVIDIA GeForce RTX 3090 (`GA102`, Ampere) over Thunderbolt | `10de:2204` / `sm_86` | **Hardware-verified** |
| Apple Silicon GPU as the Metal fabric peer | Metal | **Hardware-verified** with the RTX 3090 |
| Other Ampere (`GA10x`) | `10de:XXXX` / `sm_86` | Experimental / unrun |
| Ada Lovelace (`AD10x`) | `10de:XXXX` / `sm_89` | Experimental / unrun |
| Blackwell (`GB20x`) | `10de:XXXX` / `sm_120` | Experimental / unrun |

The RTX 3090 is the only NVIDIA GPU the maintainers have run end to end: `macnvd` bring-up with GSP-RM `570.144`, `libcuda`, `libcudart`, `libcublas` (FP32/FP16/BF16 GEMM), CUDA Graphs, hardware event timing, pinned DART slabs, the Metal ↔ RTX 3090 ring and Metal → cuBLAS → Metal round trip, and power telemetry. The driver carries code paths for the other families, but they are unrun here; select a card with `--device pci:10de:XXXX` and report what you see.

macnv only ever opens NVIDIA (`0x10de`) devices. If other PCI GPUs are attached through `TinyGPU.app`, `macnv doctor` lists them and `macnvd` never resets or maps them. See [docs/HARDWARE.md](docs/HARDWARE.md).

## Architecture

```text
   CUDA apps · llama.cpp · stable-diffusion.cpp          Metal apps (Apple GPU)
        │ libcuda · libcudart · libcublas                     │ libmacnv_metal
        ▼                                                     ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ SDK prefix (~/.local/macnv): libmacnv_wire · libcuda · libcudart ·          │
  │ libcublas · libmacnv_metal · macnv-nvcc · pkg-config · macnvConfig.cmake    │
  └─────────────────────────────────────┬──────────────────────────────────────┘
                                        │ Unix socket (/tmp/macnvd.sock) · Wire v3
                                        ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │ macnvd: userspace GSP/MMU/QMD driver (src/tinynv), DART slab pool,          │
  │ client isolation, power manager                                            │
  └─────────────────────────────────────┬──────────────────────────────────────┘
                                        │ private Unix socket
                                        ▼
                   TinyGPU.app (stock Apple-signed .dext, SIP enabled)
                                        │ PCIe over Thunderbolt
                                        ▼
                                    NVIDIA GPU
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the daemon, Wire v3, and the memory model.

## Install

Requires an Apple Silicon Mac on **macOS 15.0 or newer** with **SIP enabled**, and an NVIDIA GPU in a Thunderbolt enclosure.

**macOS Installer (`.pkg`):** download `macnv-<version>-macos-arm64.pkg` from the [latest GitHub Release](https://github.com/trozzelle/macnv/releases/latest) and open it. It installs into `/opt/macnv`, adds `/etc/paths.d/macnv`, and registers system `pkg-config`, CMake, and `/Library/Application Support/macnv/sdk.json` discovery metadata. Then run `macnv setup`.

**Homebrew:**

```sh
brew install trozzelle/tap/macnv
macnv setup
```

**Prebuilt release script** (no admin password, installs into `~/.local/macnv`):

```sh
curl -fsSL https://github.com/trozzelle/macnv/releases/latest/download/install.sh | sh
```

It verifies the release archive against `SHA256SUMS`, links `~/.local/bin/macnv`, and registers `~/.config/macnv/sdk.json`. Re-running it upgrades the prefix in place and keeps installed recipe apps (`apps/`) and CUDA headers (`share/macnv/cuda-sysroot/`). Pass `sh -s -- --prefix /path --version X.Y.Z` to customize, `--no-register` to skip discovery registration, or `--dry-run` to preview.

**From source:**

```sh
./install.sh              # core daemon, CLI, CUDA SDK and Metal fabric
./install.sh --with-nvk   # also build and stage the NVK Vulkan driver
./install.sh --universal  # include arm64 + x86_64 NVK and client libraries for Rosetta 2
./install.sh --dry-run    # preview prerequisites and steps
```

Only `--with-nvk` and `--universal` need the [Vulkan build dependencies](#headless-vulkan-14). For `--universal`, also run `rustup target add x86_64-apple-darwin`. Both `./install.sh` and `make install` stage an existing NVK build from `build/nvk/install` by default. Use `./install.sh --no-nvk` to skip NVK or `./install.sh --stage-existing` to skip all builds.

The installer checks the Xcode Command Line Tools, downloads the pinned `TinyGPU.app` and verifies its SHA-256 and Apple signature (`TeamIdentifier=9YG3G8543N`), fetches the SHA-256-pinned NVIDIA GSP firmware into `~/.local/share/macnv/firmware` (never embedded in `macnvd`), builds, checks Mach-O load paths with `otool -L`, and registers `~/.config/macnv/sdk.json`. The default prefix is `~/.local/macnv` with a symlink at `~/.local/bin/macnv`. Other options: `--prefix <dir>`, `--bin-dir <dir>`, `--no-symlink`, `--no-firmware`, `--no-deps`, `--no-register`.

### Uninstall

```sh
macnv uninstall          # .pkg and prefix installs: stops the LaunchAgents, removes the prefix and its registrations
macnv uninstall --purge  # also removes ~/.config, ~/.cache, ~/.local/share, ~/.local/state, and ~/Library/Logs macnv data
```

For Homebrew: `macnv service uninstall`, `macnv sdk unregister`, then `brew uninstall macnv`. `TinyGPU.app` is a system DriverKit extension and is never removed automatically: disable **TinyGPU** in **System Settings → General → Login Items & Extensions → Driver Extensions** first.

## Quick start

```sh
macnv setup             # guided: TinyGPU.app, DriverKit approval, GPU check, firmware, sdk.json, LaunchAgent
macnv doctor            # host, TinyGPU.app, GPU, firmware, CUDA headers, prefix, macnvd, sdk.json
macnv status            # live telemetry: GPU, SM target, temperatures, power, clocks, utilization
```

Or run the steps yourself: `macnv runtime install tinygpu`, `macnv runtime install firmware-all`, then `macnv daemon` (foreground) or `macnv service install` (LaunchAgent). Share the GPUs between jobs with `macnv gpu run --device cuda -- <cmd>`.

Never kill the `TinyGPU.app` DriverKit process directly. Restarting `macnvd` is always safe.

## SDK quickstart

```sh
eval "$(macnv sdk env)"   # MACNV_HOME, MACNV_SOCKET, PKG_CONFIG_PATH, CMAKE_PREFIX_PATH, library paths
cc demo.c $(pkg-config --cflags --libs macnv-cudart macnv-cublas) -o demo
```

```cmake
find_package(macnv REQUIRED)
target_link_libraries(demo PRIVATE macnv::cudart macnv::cublas)   # also macnv::cuda, macnv::wire, macnv::metal
```

Compile CUDA kernels from macOS. Device code goes through a real NVIDIA `nvcc` over SSH or in a container; host code is compiled locally against CUDA headers staged with `macnv runtime install cuda-headers`:

```sh
macnv nvcc -cubin -o kernel.cubin kernel.cu   # target resolved from the live macnvd
macnv nvcc -c -o kernel.o kernel.cu           # split host+device Mach-O object
macnv exec cuda -- ./your-cuda-app
```

Details: [docs/SDK.md](docs/SDK.md).

## Opt-in app recipes

Recipes build third-party applications against the installed SDK only. They are never built by `make` or `./install.sh`, keep their source checkouts under `~/.cache/macnv/src/<app>`, and install into `<prefix>/apps/<app>/`, so removing one leaves the SDK untouched.

| Recipe | Upstream | Runs on |
| --- | --- | --- |
| `llama` | `llama.cpp` (pinned) | CUDA on the NVIDIA GPU, or NVIDIA + Apple GPU layer split in one process |
| `sd` | `stable-diffusion.cpp` (pinned) | CUDA on the NVIDIA GPU |
| `gaming` | DXVK, `vkd3d-proton`, universal Khronos Vulkan-Loader (pinned) | Vulkan 1.4 + Metal WSI on the NVIDIA GPU (Wine / CrossOver / Rosetta 2) |

```sh
macnv app install llama
macnv app bench llama -m model.gguf
macnv app serve llama -m model.gguf
macnv gaming install
macnv app list
macnv app remove llama
```

Details: [docs/RECIPES.md](docs/RECIPES.md).

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Daemon, Wire v3, request path, memory model, device selection |
| [docs/CLI.md](docs/CLI.md) | `macnv`, `macnvd`, `macnv-stat`, `macnv-nvcc` reference |
| [docs/SDK.md](docs/SDK.md) | Prefix layout, `pkg-config`, CMake, CUDA APIs, Metal fabric, discovery |
| [docs/HARDWARE.md](docs/HARDWARE.md) | Supported GPUs, firmware, Thunderbolt notes, `TinyGPU.app`, power and safety |
| [docs/RECIPES.md](docs/RECIPES.md) | `llama`, `sd`, and `gaming` recipe contracts |
| [docs/adr/](docs/adr/) | Architectural Decision Records (Wire v3 slab bundles, device selection, recipe isolation) |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) | Project policies, governance, and history |

## Build and test

```sh
make -j"$(sysctl -n hw.ncpu)" all macnv   # daemon, probe, stat, CUDA libraries, Metal fabric, CLI
make test-asan                             # offline ASan/UBSan unit tests
bash tests/test_sdk_consumer.sh            # relocatable prefix, pkg-config, CMake consumers
make test-macnv-install                    # installer, packaging, and release tooling
make lint format-check fuzz
make install-prefix PREFIX="$HOME/.local/macnv"
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the toolchain and the live RTX 3090 tests.

### Headless Vulkan 1.4

Release archives, the macOS package and Homebrew include Mesa NVK. Run `macnv setup` or `macnv sdk register`, then start `macnvd`. The Vulkan loader can find the NVIDIA GPU alongside MoltenVK and macrdna without setting any Vulkan environment variables. Homebrew installs a shared registration; macnv skips a duplicate user registration unless you pass `--force`.

```sh
vulkaninfo --summary                     # all available drivers
macnv exec vulkan -- vulkaninfo --summary # only NVK for this command
macnv doctor                             # check the driver and loader registration
```

Use `macnv sdk register --no-vulkan` for SDK paths only. `macnv sdk unregister` removes this prefix's user registration. To build or remove the driver in a writable prefix, see [optional runtimes](docs/CLI.md).

On Apple Silicon, install Rust and Cargo, `bindgen-cli`, `cbindgen`, Meson, Ninja, Python 3.10+, pkg-config, glslang, LLVM, spirv-llvm-translator, spirv-tools, vulkan-headers, vulkan-loader and vulkan-tools. LLVM and the translator must have matching versions. The build downloads Mesa 26.2.4, its Rust dependencies and a private Python environment. To use an existing pinned checkout, run `scripts/build-nvk.sh --source PATH` instead of `make nvk`.

```sh
make nvk                 # arm64-only local build (fast)
make nvk-universal       # universal arm64 + x86_64 client libraries (requires: rustup target add x86_64-apple-darwin)
make test-nvk-offline
build/macnv exec vulkan -- vulkaninfo --summary  # with macnvd running
make test-nvk-live       # RTX 3090: compute, offscreen rendering, timelines and CUDA
```

Release archives, `.pkg`, and Homebrew ship universal (`arm64` + `x86_64`) Vulkan client libraries (`libvulkan_nouveau.dylib`, `libmacnv_wire.dylib`, `libmacnv_metal.dylib`, `libmacnv_wsi_metal.dylib`) so Rosetta 2 processes such as Wine and CrossOver can connect to native `arm64` `macnvd`. Windowed Vulkan applications present onto the Mac screen zero-copy through `libmacnv_wsi_metal.dylib` (`CAMetalLayer`). Set `MACNV_SOCKET` when using a non-default daemon socket. Move the entire `build/nvk/install` tree together so the ICD can find its libraries.

Without `macnvd`, the ICD reports success and zero devices. The Khronos Vulkan loader can return `VK_ERROR_INITIALIZATION_FAILED` when none of its drivers finds a GPU. `make test-nvk-offline` checks the ICD count directly and times both paths. The macOS backend has not been certified for Vulkan conformance.

## License

MIT License ([LICENSE](LICENSE)), including the vendored userspace driver in `src/tinynv/`. NVIDIA GSP firmware and CUDA Toolkit headers are fetched under their own terms and never bundled. See [LICENSES/THIRD_PARTY_LICENSES.md](LICENSES/THIRD_PARTY_LICENSES.md).

## Acknowledgments

macnv builds on these projects:

- **[TinyGPU](https://github.com/tinygrad/tinygpu_releases)** from [tinygrad](https://github.com/tinygrad/tinygrad): the unmodified, Apple-signed PCIDriverKit extension (`TinyGPU.app`) that gives `macnvd` PCIe access over Thunderbolt with SIP enabled.
- **[macuda](https://github.com/Davinchy/macuda)** by Antonio Torres (`Davinchy`): the origin of `libtinynv` (`src/tinynv/`), the C userspace NVIDIA GSP/MMU/QMD driver, along with the vendored 2D copy and GEMM device kernels (`libtinycudart` / `libtinycublas`).
- **[tinygrad](https://github.com/tinygrad/tinygrad)** by the tiny corp: the original userspace NVIDIA runtime (`ops_nv.py`) from which `libtinynv` was ported.
- **[Mesa NVK](https://mesa3d.org)** ([GitLab](https://gitlab.freedesktop.org/mesa/mesa)): the open-source Vulkan 1.4 driver (NVK, NIL, NAK) compiled into `libvulkan_nouveau` on macOS over `macnvd`.
- **[`linux-firmware`](https://gitlab.com/kernel-firmware/linux-firmware)** (NVIDIA GSP-RM): the redistributable NVIDIA GSP microcode fetched and SHA-256 verified at runtime.
- **[DXVK](https://github.com/doitsujin/dxvk)** and **[vkd3d-proton](https://github.com/HansKristian-Work/vkd3d-proton)**: the Direct3D-to-Vulkan translation layers used by the optional gaming recipe.
