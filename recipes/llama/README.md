# llama recipe — llama.cpp on the NVIDIA GPU

Builds the pinned [llama.cpp](https://github.com/ggml-org/llama.cpp) **b11379**
(`1537a0a8b2f8711d840878b0a0677ab2213c882c`) with its CUDA backend (running on
the NVIDIA GPU through `macnvd`) and its Metal backend, and installs the tools
into `<prefix>/apps/llama/bin/`.

The recipe uses only an installed macnv SDK prefix (`~/.local/macnv` by default,
or `$MACNV_HOME`). It never reads a macnv source or build tree, and nothing
outside `<prefix>/apps/llama/` and the source checkout is written.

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
macnv app install llama                  # through the CLI
recipes/llama/install.sh --prefix ~/.local/macnv
recipes/llama/install.sh --dry-run       # validate the SDK, print the plan
recipes/llama/install.sh --cuda-only     # -DGGML_METAL=OFF
recipes/llama/install.sh --arch sm_89    # build for another GPU generation
recipes/llama/install.sh --reconfigure   # run CMake configuration again
```

| Option | Meaning |
|---|---|
| `--prefix <dir>` | SDK prefix (default `$MACNV_HOME`, else `~/.local/macnv`) |
| `--cuda-only` | build without Metal |
| `--arch <sm_XX>` | CUDA architecture; `auto` (default) asks `macnv-nvcc --print-arch` and falls back to `sm_86` |
| `--reconfigure` | re-run the CMake configuration |
| `--dry-run` | check the SDK prerequisites, print pins, flags and destinations, change nothing |
| `-h`, `--help` | usage |

The source checkout lives in `${MACNV_APP_SRC_DIR:-~/.cache/macnv/src/llama}`.
Build flags: `-DGGML_CUDA=ON -DGGML_METAL=ON -DLLAMA_BUILD_SERVER=ON
-DLLAMA_BUILD_TESTS=ON`, with `CMAKE_CUDA_COMPILER=<prefix>/bin/macnv-nvcc`,
`CMAKE_CUDA_ARCHITECTURES` from `--arch`, and the SDK's `libcuda`, `libcudart`
and `libcublas`. CUDA virtual memory management, peer copies, CUDA graphs and
NCCL are turned off (`GGML_CUDA_NO_VMM`, `GGML_CUDA_NO_PEER_COPY`,
`GGML_CUDA_GRAPHS=OFF`, `GGML_CUDA_NCCL=OFF`); the macnv SDK serves one GPU
without those APIs.

Each installed tool gets the rpath `@executable_path/../../../lib`, so it loads
the SDK libraries from its own prefix and moves with it.

Needs `git`, `cmake`, the Xcode command line tools, and a CUDA device-compile
runner for `macnv-nvcc` (`MACNV_NVCC_SSH`, Apple `container`, or `docker`).

Installed tools: `llama-server`, `llama-cli`, `llama-completion`, `llama-bench`,
`test-backend-ops`.

## Run

`run.sh` starts the tools through `<prefix>/bin/macnv exec cuda`.

```sh
# NVIDIA GPU only (-dev CUDA0)
recipes/llama/run.sh bench -m model.gguf
recipes/llama/run.sh serve -m model.gguf -- --port 8080 -c 8192
recipes/llama/run.sh run   -m model.gguf -- -p "Hello" -n 64
recipes/llama/run.sh cli   -m model.gguf

# Apple Silicon + NVIDIA in one process (-dev CUDA0,MTL0 -sm layer -ts <nv>,<mac>)
recipes/llama/run.sh bench --split --ts 3,1 -m model.gguf
recipes/llama/run.sh serve -dev CUDA0,MTL0 --ts 3,1 -m model.gguf

# Backend checks
recipes/llama/run.sh test-ops            # test-backend-ops: ADD, then MUL_MAT
recipes/llama/run.sh test-ops -o MUL_MAT # only test-backend-ops test -o MUL_MAT
```

| Mode | Tool |
|---|---|
| `run` | `llama-completion` |
| `cli` | `llama-cli` |
| `serve` | `llama-server` |
| `bench` | `llama-bench` |
| `test-ops` | `test-backend-ops` |

`--dev`/`-dev` (default `CUDA0`), `--split` (`CUDA0,MTL0`), `--ts`/`-ts`,
`--sm`/`-sm`, `--ngl`/`-ngl` (default 99) and `-m/--model` are handled by
`run.sh`; everything else, and everything after `--`, goes to the tool.
`--dry-run` prints the command. With more than one device `-sm layer` is added
unless `--sm` is given. For `bench` the device and tensor-split lists use `/`,
so `llama-bench` runs both devices in one configuration.

Without `--prefix`, `run.sh` uses `$MACNV_HOME`, then the prefix it is installed
in (`<prefix>/libexec/macnv/recipes/llama/`), then `~/.local/macnv`.

## Remove

`macnv app remove llama` deletes `<prefix>/apps/llama/`. The source checkout in
`~/.cache/macnv/src/llama` is left for a quick rebuild.
