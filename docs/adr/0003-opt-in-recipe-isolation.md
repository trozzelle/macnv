# ADR 0003: Opt-In Recipe Isolation Contract

Status: accepted

## Context

Users want turnkey ways to run popular GPU workloads (`llama.cpp`, `stable-diffusion.cpp`) on macnv without bundling large third-party application repositories, patches, or build toolchains into the core driver and SDK distribution. Coupling third-party apps to the macnv build tree would slow CI, bloat release archives, complicate third-party licensing, and make the SDK contract harder to verify independently. CUDA apps add one more constraint: their device code must be compiled by a real NVIDIA `nvcc`, reached through `macnv-nvcc`, which is an SDK tool rather than a build-tree artifact.

## Decision

Every application recipe under `recipes/<app>/` (`llama`, `sd`) obeys four isolation boundaries:

1. **Opt-in only:** Core `make` targets, `./install.sh`, and prebuilt release archives never build or bundle third-party recipe binaries. Users opt in explicitly with `macnv app install <app>` (or `recipes/<app>/install.sh`).
2. **Prefix-only consumption:** Recipes consume the installed SDK prefix (`bin/macnv`, `bin/macnv-nvcc`, `lib/libcuda.dylib`, `lib/libcudart.dylib`, `lib/libcublas.dylib`, `share/macnv/cuda-sysroot/include/`) and never link or read macnv C sources or `build/` artifacts. They validate every prerequisite before acting. Installed recipe scripts live under `<prefix>/libexec/macnv/recipes/<app>/`, so prebuilt, `.pkg`, and Homebrew users can install recipes without cloning macnv. Every tool runs through `macnv exec cuda`.
3. **Isolated source and install paths:** Recipes pin upstream repositories to exact commits, keep checkouts in `~/.cache/macnv/src/<app>` (overridable via `MACNV_APP_SRC_DIR`), and install binaries only under `<prefix>/apps/<app>/bin/` with an `@executable_path`-relative rpath to the prefix's `lib/`.
4. **Clean removal and offline contract testing:** Removing `<prefix>/apps/<app>/` (`macnv app remove <app>`) leaves the SDK prefix intact. Every recipe implements `--prefix`, `--arch`, `--reconfigure`, `--dry-run`, and `--help`, exits `2` on unknown options, and is verified offline without network or GPU access in `tests/test_recipes_offline.sh`.

## Consequences

- macnv releases stay compact, MIT-licensed, and focused on the driver and SDK.
- Recipes double as live external-consumer tests of the relocatable CUDA SDK contract, including `macnv-nvcc` as a `CMAKE_CUDA_COMPILER`.
- Upstream app updates are decoupled from driver releases and can be pinned, patched, or removed per recipe without affecting other apps or the SDK.
