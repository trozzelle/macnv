# sd recipe — stable-diffusion.cpp on the NVIDIA GPU

Builds [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
**master-1203-da1c031** (`da1c031c0b1b0d3c4ee1a8fdfaa124be8eb8c723`) with its
CUDA backend and installs `sd-cli` and `sd-server` into `<prefix>/apps/sd/bin/`.
Execution goes through `macnvd` on the NVIDIA GPU.

The recipe uses only an installed macnv SDK prefix (`~/.local/macnv` by default,
or `$MACNV_HOME`). It never reads a macnv source or build tree.

## SDK prerequisites

`install.sh` checks the prefix before it does anything else and lists every
missing piece:

| Path in the prefix | Role |
|---|---|
| `bin/macnv-nvcc` | `CMAKE_CUDA_COMPILER`; compiles the CUDA kernels |
| `lib/libcuda.dylib` | CUDA Driver API over `macnvd` |
| `lib/libcudart.dylib` | CUDA Runtime API |
| `lib/libcublas.dylib` | cuBLAS |
| `share/macnv/cuda-sysroot/include` | CUDA Toolkit headers (`macnv runtime install cuda-headers`) |

## Install

```sh
macnv app install sd                     # through the CLI
recipes/sd/install.sh --prefix ~/.local/macnv
recipes/sd/install.sh --dry-run          # validate the SDK, print the plan
recipes/sd/install.sh --arch sm_89       # build for another GPU generation
recipes/sd/install.sh --reconfigure      # run CMake configuration again
```

| Option | Meaning |
|---|---|
| `--prefix <dir>` | SDK prefix (default `$MACNV_HOME`, else `~/.local/macnv`) |
| `--arch <sm_XX>` | CUDA architecture; `auto` (default) asks `macnv-nvcc --print-arch` and falls back to `sm_86` |
| `--reconfigure` | re-run the CMake configuration |
| `--dry-run` | check the SDK prerequisites, print pins, flags and destinations, change nothing |
| `-h`, `--help` | usage |

The source checkout lives in `${MACNV_APP_SRC_DIR:-~/.cache/macnv/src/sd}`.
Only the `ggml`, `libwebp` and `libwebm` submodules are fetched. Build flags:
`-DSD_CUDA=ON -DSD_METAL=OFF -DSD_OPENSSL=OFF -DSD_SERVER_BUILD_FRONTEND=OFF
-DSD_CUDA_CUTLASS_PATH=` with `CMAKE_CUDA_COMPILER=<prefix>/bin/macnv-nvcc`,
`CMAKE_CUDA_ARCHITECTURES` from `--arch`, and the SDK's `libcuda`, `libcudart`
and `libcublas`. The CUTLASS INT8 GEMM and CuTe attention kernels are left out,
so the ggml CUDA kernels do the work; there are no TLS model downloads and no
pnpm-built web UI (fetch models yourself).

Each installed tool gets the rpath `@executable_path/../../../lib`, so it loads
the SDK libraries from its own prefix and moves with it.

Needs `git`, `cmake`, the Xcode command line tools, and a CUDA device-compile
runner for `macnv-nvcc` (`MACNV_NVCC_SSH`, Apple `container`, or `docker`).

## Run

`run.sh` starts the tools through `<prefix>/bin/macnv exec cuda`.

```sh
recipes/sd/run.sh run -- -m model.safetensors -p "a lighthouse at dusk" -o out.png
recipes/sd/run.sh serve -- -m model.safetensors --listen-port 1234
recipes/sd/run.sh --dry-run run -- -m model.safetensors -p test
```

| Mode | Tool |
|---|---|
| `run` (also `cli`) | `sd-cli` |
| `serve` | `sd-server` |

Everything after the mode goes to the tool unchanged. Without `--prefix`,
`run.sh` uses `$MACNV_HOME`, then the prefix it is installed in
(`<prefix>/libexec/macnv/recipes/sd/`), then `~/.local/macnv`.

## Remove

`macnv app remove sd` deletes `<prefix>/apps/sd/`. The source checkout in
`~/.cache/macnv/src/sd` is left for a quick rebuild.
