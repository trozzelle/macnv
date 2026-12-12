# Contributing to macnv

Thanks for your interest in contributing.

## Before you start

- [CONTEXT.md](CONTEXT.md): terminology, component boundaries, and invariants.
- [AGENTS.md](AGENTS.md): engineering standards, verification discipline, and PR review workflow.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the daemon, Wire v3, the CUDA libraries, and the Metal fabric fit together.
- [docs/adr/0001-uniform-slab-bundle-wire-v3.md](docs/adr/0001-uniform-slab-bundle-wire-v3.md), [0002-nvidia-safe-multi-device-selection.md](docs/adr/0002-nvidia-safe-multi-device-selection.md), [0003-opt-in-recipe-isolation.md](docs/adr/0003-opt-in-recipe-isolation.md): architectural decision records.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md): community standards.

## Development setup

macnv targets Apple Silicon (`arm64`) on macOS 15.0 or newer with **SIP enabled**.

- **Offline work** (most changes) needs only Xcode Command Line Tools, `git`, `python3`, and, for the SDK consumer test, Homebrew `cmake` and `pkg-config`. No GPU, `TinyGPU.app`, firmware, or CUDA Toolkit is required to build or run the offline test suites.
- **Hardware work** also needs a supported NVIDIA GPU over Thunderbolt, the stock `TinyGPU.app`, the pinned GSP firmware (`bash scripts/fetch-firmware.sh`), and, to compile CUDA device code, a runner for `macnv-nvcc` (`MACNV_NVCC_SSH`, Apple `container`, or `docker`) plus staged CUDA headers (`scripts/fetch-cuda-headers.sh`).

## Build and test

```sh
make -j"$(sysctl -n hw.ncpu)" all macnv  # daemon, probe, stat, wire, CUDA libraries, Metal fabric, CLI
make test-asan                          # ASan/UBSan offline suite (no GPU needed)
make coverage                           # llvm-cov offline coverage report (build/cov/)
bash tests/test_sdk_consumer.sh         # relocatable prefix, pkg-config, CMake consumers
make test-macnv-install                 # installer, packaging, and release tooling
bash tests/test_recipes_offline.sh      # recipe contracts
make lint                               # shellcheck, ruff, actionlint, and lychee
make format-check                       # clang-format (changed C/C++ lines) and ruff format
make fuzz FUZZ_SECONDS=10               # libFuzzer + ASan/UBSan smoke run (requires Homebrew llvm)
```

CI runs the build and test steps on `macos-15`, and `make lint`, `make format-check`, PR title validation, and a libFuzzer smoke run on `ubuntu-24.04`.

To run the local lint, format, and fuzz targets, install `shellcheck`, `actionlint`, `ruff`, `lychee`, and `clang-format` / `clang` with libFuzzer (included with Homebrew `llvm@22`). Keep C and C++ formatting stable across `clang-format` 22 and 23. An opt-in `.pre-commit-config.yaml` runs the same lint and format checks before each commit (`pre-commit install`).

Live hardware gates are separate binaries that need a running `macnvd`, for example `test_macnv_cuda_live`, `test_macnv_phase2_live`, and `test_macnv_phase3_live`.

`packaging/homebrew/macnv.rb.in` is the Homebrew formula template; release tooling renders `macnv.rb` with `scripts/render-homebrew-formula.sh`.

## Pull requests

1. Branch from `main` (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`, and so on); do not commit to `main`.
2. Use Conventional Commits for commits and PR titles: `<type>(<scope>): <summary>`.
3. Code must compile cleanly with `-Wall -Wextra -Werror` and pass the offline tests above.
4. **State verification honestly.** In every code PR, list each affected surface as **`verified`** (with the exact commands or hardware used) or **`unrun`**, for example `CPU/ASan+UBSan: verified | RTX 3090 (sm_86): verified | Apple Silicon Metal: unrun | Ada/Blackwell: unrun`. Never claim hardware results without output from the hardware. Say which GPU model you used.
5. Keep the vendored `src/tinynv/` and `src/kernels/` MIT-licensed and attributed. Never commit NVIDIA GSP firmware, NVIDIA open-gpu headers, or CUDA Toolkit headers.
6. Keep commits and docs product-only: no local filesystem paths, hostnames, or scratch notes.

## Licensing

By contributing you agree your contributions are licensed under the repository's [MIT License](LICENSE). See [LICENSES/THIRD_PARTY_LICENSES.md](LICENSES/THIRD_PARTY_LICENSES.md) for vendored components and external firmware.
