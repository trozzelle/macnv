# App Recipes

Recipes build third-party applications against an installed macnv SDK prefix. They are opt-in: `make`, `./install.sh`, and release archives never build or bundle them, and core tests never need them. Design rationale: [ADR 0003](adr/0003-opt-in-recipe-isolation.md).

## Isolation contract

Every recipe under `recipes/<app>/`:

- consumes only the installed prefix (`bin/macnv`, `bin/macnv-nvcc`, `lib/libcuda.dylib`, `lib/libcudart.dylib`, `lib/libcublas.dylib`, `share/macnv/cuda-sysroot/include`). It never reads the macnv source or build tree;
- checks those prerequisites first and lists every missing piece before doing anything else;
- keeps its upstream checkout in `~/.cache/macnv/src/<app>` (override with `MACNV_APP_SRC_DIR`), and refuses to build one that is not at the pinned commit or has local changes to tracked files;
- installs binaries only into `<prefix>/apps/<app>/bin/`, with an `@executable_path`-relative rpath to the prefix's `lib/`, so `macnv app remove <app>` leaves the SDK intact and the app moves with the prefix (on Homebrew, `<prefix>/apps` symlinks to `$(brew --prefix)/var/macnv/apps` and the rpath resolves through `opt/macnv/libexec/lib` so installed apps survive `brew upgrade macnv`);
- pins upstream to an exact commit.

Each recipe provides `install.sh`, `run.sh`, and a `README.md`. `install.sh` accepts `--prefix <dir>` (default `$MACNV_HOME` or `~/.local/macnv`), `--arch <sm_XX>` (default `auto`: ask `macnv-nvcc --print-arch`, falling back to `sm_86`), `--reconfigure`, `--dry-run` (validates the SDK prefix and prints the plan), and `-h`/`--help`, and exits `2` on unknown options. Installed copies live in `<prefix>/libexec/macnv/recipes/<app>/`, so prebuilt, `.pkg`, and Homebrew users can install recipes without cloning macnv. `run.sh` launches every tool through `<prefix>/bin/macnv exec cuda`.

## CLI

```sh
macnv app list                      # llama, sd, gaming with installed / not installed
macnv app install <app> [options]
macnv app run|serve <app> [args...]
macnv app bench llama [args...]
macnv app bottle gaming [args...]
macnv app remove <app>

macnv gaming <install|bottle|run> [args...]   # shortcut for the gaming recipe
```

Running an app that is not installed fails with `macnv app install <app>`.

## Prerequisites

- A running daemon (`macnv setup`, `macnv daemon`, or `macnv service install`); check with `macnv doctor`.
- CUDA Toolkit headers in the prefix: `macnv runtime install cuda-headers`.
- A device-compile runner for `macnv-nvcc`: an SSH host with the CUDA Toolkit (`MACNV_NVCC_SSH`), Apple `container`, or `docker`. See [CLI.md](CLI.md#compile-and-run).
- `git`, `cmake`, and the Xcode Command Line Tools.

## `llama` (llama.cpp)

- **Pin:** `b11379` (`1537a0a8b2f8711d840878b0a0677ab2213c882c`).
- **Build:** `-DGGML_CUDA=ON -DGGML_METAL=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON` with `CMAKE_CUDA_COMPILER=<prefix>/bin/macnv-nvcc` and the SDK's `libcuda`, `libcudart`, and `libcublas`. CUDA virtual memory management, peer copies, CUDA graphs, and NCCL are disabled (`GGML_CUDA_NO_VMM`, `GGML_CUDA_NO_PEER_COPY`, `GGML_CUDA_GRAPHS=OFF`, `GGML_CUDA_NCCL=OFF`). `--cuda-only` builds with `-DGGML_METAL=OFF`.
- **Installs:** `llama-server`, `llama-cli`, `llama-completion`, `llama-bench`, `test-backend-ops`.

```sh
macnv app install llama
macnv app bench llama -m model.gguf                                  # NVIDIA GPU only: -dev CUDA0
macnv app serve llama -m model.gguf -- --port 8080 -c 8192
recipes/llama/run.sh bench --split --ts 3,1 -m model.gguf            # NVIDIA GPU + Apple GPU, layer split
recipes/llama/run.sh test-ops                                        # backend op tests on the NVIDIA GPU
```

`--split` (equivalent to `-dev CUDA0,MTL0`) runs both GPUs in one process with `-sm layer`; `--ts <nv>,<mac>` sets the split. Run modes: `run` (`llama-completion`), `cli`, `serve`, `bench`, and `test-ops`. Details: [recipes/llama/README.md](../recipes/llama/README.md).

## `sd` (stable-diffusion.cpp)

- **Pin:** `master-1203-da1c031` (`da1c031c0b1b0d3c4ee1a8fdfaa124be8eb8c723`).
- **Build:** `-DSD_CUDA=ON -DSD_METAL=OFF -DSD_OPENSSL=OFF -DSD_SERVER_BUILD_FRONTEND=OFF` with `macnv-nvcc` and the SDK's CUDA libraries; the CUTLASS-based kernels are left out so the `ggml` CUDA kernels do the work.
- **Installs:** `sd-cli`, `sd-server`.

```sh
macnv app install sd
macnv app run sd -- -m model.safetensors -p "a lighthouse at dusk" -o out.png
macnv app serve sd -- -m model.safetensors --listen-port 1234
```

Details: [recipes/sd/README.md](../recipes/sd/README.md).

## `gaming` (DXVK, vkd3d-proton & universal Vulkan loader)

- **Pins:** DXVK `2.6.1`, `vkd3d-proton` `2.14.1`, and Khronos `Vulkan-Headers` / `Vulkan-Loader` `v1.4.363.0` (built universal `arm64;x86_64`).
- **Prerequisites:** an installed prefix with Mesa NVK (`libvulkan_nouveau.dylib` + ICD manifest; universal `arm64 + x86_64` client libraries recommended for Rosetta 2 Wine/CrossOver), plus `cmake` and `zstd` (pass `--no-vulkan-loader` to skip building the universal loader). Does not require CUDA headers or `macnv-nvcc`.
- **Installs:** `<prefix>/apps/gaming/bin/macnv-wine`, `<prefix>/apps/gaming/lib/libvulkan.1.dylib` (universal), `<prefix>/apps/gaming/dxvk/{x64,x32}`, and `<prefix>/apps/gaming/vkd3d-proton/{x64,x86}`.

```sh
macnv service install --gaming               # recommended 1,536 MiB DART preset
macnv gaming install
macnv gaming bottle enable "My Bottle"       # configure a CrossOver bottle for NVIDIA NVK
macnv gaming run -- --version                # or launch a Windows .exe via Wine / CrossOver
```

Details: [recipes/gaming/README.md](../recipes/gaming/README.md).

## Tips

- Wrap long NVIDIA GPU jobs with `macnv gpu run --device cuda -- ...` so managed model-server agents yield first.
- Recipe builds download and compile large upstream trees, and every CUDA translation unit goes through the remote or containerized `nvcc`. Budget time and disk accordingly; use `--dry-run` first.
- Recipes are verified offline by `tests/test_recipes_offline.sh` (syntax, `--help`, unknown-option exit codes, pinned commits, prefix validation, isolation, and `run.sh` dispatch). Live builds and runs on hardware are separate and are reported in [CHANGELOG.md](../CHANGELOG.md) only when they have actually been run.
