# CLI Reference

macnv ships four user-facing executables:

| Executable | Location in the prefix | Purpose |
| --- | --- | --- |
| `macnv` | `bin/macnv` | Unified CLI: daemon, diagnostics, power, GPU scheduling, services, runtimes, SDK helpers, opt-in apps |
| `macnv-stat` | `bin/macnv-stat` | Dependency-free telemetry client for `macnvd` |
| `macnv-nvcc` | `bin/macnv-nvcc` | CUDA compiler driver (`.cu` → `.cubin`, or split host+device `.o`) |
| `macnvd` | `libexec/macnv/macnvd` | The userspace driver daemon (normally started through `macnv daemon` or `macnv service`) |

`macnv-probe` (`libexec/macnv/macnv-probe`) is a one-shot bring-up diagnostic, `macnv-fetch-cuda-headers` (`bin/macnv-fetch-cuda-headers`) stages CUDA Toolkit headers into the prefix, and `libexec/macnv/macnv-fetch-firmware` downloads and verifies the pinned GSP firmware for `macnv setup` and `macnv runtime install firmware-all`. Opt-in app recipes are staged under `libexec/macnv/recipes/`.

Run `macnv --help` or `macnv <command> --help` for the full option list of your build.

## `macnv` commands

| Command | Summary |
| --- | --- |
| `setup` | Guided first-run setup: `TinyGPU.app`, DriverKit approval, GPU check, firmware, SDK registration, LaunchAgent |
| `uninstall` | Remove macnv cleanly (`.pkg`, Homebrew guidance, or prefix install) |
| `daemon` | Run `macnvd` in the foreground |
| `status`, `stat` | Live GPU telemetry from `macnvd` |
| `doctor` | Check the host and report problems with remediation |
| `power` | Show the power limit and power draw, or change the limit where the GPU allows it |
| `gpu` | Coordinate Apple GPU and NVIDIA GPU workloads |
| `service` | Manage the `com.macnv.macnvd` LaunchAgent |
| `logs` | Show or follow service logs |
| `runtime` | Install, list, or remove optional runtime components |
| `nvcc` | Compile CUDA device code with `macnv-nvcc` |
| `exec` | Run a command with the CUDA (`cuda`, `nv`) Metal, or Vulkan runtime environment configured |
| `sdk` | Inspect SDK paths and status, and manage `sdk.json` discovery |
| `app` | Manage opt-in applications (`llama`, `sd`) |
| `version` | Print version and build ID (`--json` for machine output) |

### First-run setup

```sh
macnv setup [-y|--yes] [--non-interactive] [--dry-run] [--no-service|--skip-service] [--skip-firmware]
            [--skip-tinygpu] [--no-register] [--no-wait] [--wait-secs N] [--device SEL] [--socket PATH]
```

`macnv setup` verifies the Apple Silicon host, macOS 15 or later, SIP, and the prefix, installs stock Apple-signed `TinyGPU.app` if missing, opens macOS System Settings to Driver Extensions and polls until `org.tinygrad.tinygpu.driver2` is approved, checks Thunderbolt NVIDIA GPU visibility, fetches and SHA-256 verifies the pinned GSP firmware, registers `~/.config/macnv/sdk.json`, and installs and verifies the `com.macnv.macnvd` LaunchAgent. Safe to re-run at any time.

| Option | Meaning |
| --- | --- |
| `-y`, `--yes` | Accept every default prompt |
| `--non-interactive` | Never prompt |
| `--dry-run` | Inspect and print the plan without changing anything |
| `--no-service`, `--skip-service` | Do not install the LaunchAgent |
| `--skip-firmware` | Do not fetch the GSP firmware |
| `--skip-tinygpu` | Do not install or activate `TinyGPU.app` |
| `--no-register` | Do not write `~/.config/macnv/sdk.json` |
| `--no-wait` | Do not wait for DriverKit approval |
| `--wait-secs N` | Approval wait in seconds (default `120`, max `3600`) |
| `--device SEL` | GPU for the LaunchAgent: `auto`, `index:N`, or `pci:10de:XXXX` |
| `--socket PATH` | `macnvd` socket (default `$MACNV_SOCKET`, else `/tmp/macnvd.sock`) |

### Uninstall

```sh
macnv uninstall [--yes] [--purge] [--dry-run]
```

`macnv uninstall` detects how macnv was installed:

- **macOS `.pkg` (`/opt/macnv`):** stops and removes the `com.macnv.*` LaunchAgents, unregisters user and `.pkg` discovery files (`/usr/local/lib/pkgconfig/macnv-*.pc`, `/usr/local/lib/cmake/macnv`, `/Library/Application Support/macnv/sdk.json`), removes `/opt/macnv` and `/etc/paths.d/macnv`, and forgets the `com.macnv.pkg.core` receipt.
- **Prefix install (`install.sh`):** stops and removes the `com.macnv.*` LaunchAgents, removes `~/.config/macnv/sdk.json` when it points at the prefix, removes `~/.local/bin` symlinks pointing into the prefix, and deletes the prefix directory.
- **Homebrew:** prints `macnv service uninstall` and `brew uninstall macnv` without touching the Homebrew Cellar directly.

Pass `--purge` to also delete `~/.config/macnv`, `~/.cache/macnv`, `~/.local/share/macnv` (including fetched firmware), `~/.local/state/macnv` (including `macnv gpu` state), and `~/Library/Logs/macnv`, or `--dry-run` to preview without modifying files. Without a terminal, `--yes` is required. `TinyGPU.app` is never removed automatically.

### Daemon and telemetry

```sh
macnv daemon [macnvd options...]
macnv status [--json] [--watch [SEC]] [--socket PATH]
macnv doctor [--json] [--socket PATH]
macnv logs [macnvd|llama-server|all] [-n N] [-f]
```

`macnv doctor` runs these checks in order and exits `1` when any check fails:

| Check | What it verifies |
| --- | --- |
| `host` | Apple Silicon, macOS 15 or later, SIP enabled |
| `tinygpu_app` | `TinyGPU.app` is installed and signed with `TeamIdentifier=9YG3G8543N` |
| `nvidia_gpu` | PCIe/Thunderbolt topology from `ioreg`: NVIDIA `0x10de` devices (hardware-verified RTX 3090 `10de:2204`, or experimental) and any co-attached non-NVIDIA cards |
| `firmware` | GSP firmware is present and matches its SHA-256 pins |
| `cuda_sysroot` | CUDA Toolkit headers for host compilation (a warning when absent) |
| `prefix` | `macnvd`, `macnv-stat`, `libmacnv_wire`, `libcuda`, `libcudart`, and `libcublas` are present; also reports the Metal fabric, `macnv-nvcc`, and the prebuilt device kernels (a warning when kernels are missing) |
| `macnvd` | The daemon answers on its socket and its running version matches the installed `macnv` version (warns with `macnv service restart` on mismatch) |
| `sdk_discovery` | `sdk.json` points at this prefix |
| `vulkan_icd` | The optional NVK library is readable and the staged ICD points to it |
| `vulkan_discovery` | One user or Homebrew loader registration points to this prefix; warns about missing, stale, broken or duplicate files |

`--json` prints `{"ok": <bool>, "checks": [{"name": ..., "status": "pass"|"warn"|"fail", "detail": ..., "fix": ...}]}`, where `fix` appears only when there is a remediation. See [HARDWARE.md](HARDWARE.md#2-supported-gpus).

When `macnvd` is unreachable, `macnv status` reports the LaunchAgent state, whether an NVIDIA GPU is visible on PCIe, the last informative log line, and next steps (`macnv service status`, `macnv logs`, `macnv doctor`), and still exits `1` for scripts.

### `macnvd` options

| Option | Meaning |
| --- | --- |
| `--socket PATH` | Unix socket path (default `$MACNV_SOCKET`, else `/tmp/macnvd.sock`) |
| `--device SEL` | `auto`, `index:N`, or `pci:10de:XXXX` (default `$MACNV_DEVICE`, else `auto`) |
| `--firmware-dir DIR` | External GSP firmware root (default `$MACNV_FW_DIR`, else the user data directory, else relative to the executable) |
| `--tinygpu-socket PATH` | Attach to an existing `TinyGPU.app` server socket instead of spawning a private server (also `TINYNV_SOCKET`) |
| `--lock-path PATH` | Single-GPU lockfile (default `$MACNV_LOCK_PATH`, else `~/.cache/macnv/macnvd.lock`) |
| `--gaming` | Gaming DART preset (also `MACNV_GAMING=1`): `4` initial and `14` maximum slabs of `130` MiB each, plus `TINYNV_DESC_MB=4` default. Explicit slab flags override the preset in any order |
| `--slabs N` | Pinned-memory slabs mapped at startup (default `2`, max `24`) |
| `--max-slabs N` | Slab growth ceiling (default `8`, max `24`) |
| `--max-slabs-per-client N` | Slabs one client process may hold across all its connections, including retained slabs (default `max(1, max-slabs / 2)`, or `14` with `--gaming` so one client can use the full preset pool) |
| `--slab-mib N` | Slab size in MiB (default `64`, max `512`) |
| `--power-limit WATTS` | Boot-time power limit override, 1–2000 W, not persisted (needs a writable limit) |
| `--allow-over-default` | Permit `--power-limit` above the default limit |
| `--power-config PATH` | `power.json` location (default `$MACNV_POWER_CONFIG`, else `~/.config/macnv/power.json`) |
| `--no-power-control` | Telemetry-only power manager: never change hardware or `power.json` |
| `--version` | Print the version |

The client pool shares Apple Silicon's roughly `2,047` MiB DART IOVA window per TinyGPU session with the daemon's private pool (`2` to `8` × `64` MiB). The `1,820` MiB gaming preset (`14` × `130` MiB, yielding `1,792` MiB of 2 MiB-aligned 16 MiB chunks) leaves room for active private slabs. `macnvd` warns when `--max-slabs` × `--slab-mib` exceeds the recommended `1,856` MiB client budget. That budget caps reported GTT, not actual mappings.

Slab semantics, retention, and the per-process quota are described in [ARCHITECTURE.md](ARCHITECTURE.md#memory-model).

### `macnv-stat`

```sh
macnv-stat [--socket PATH] [--json] [--sm-arch] [--watch [SEC]]
```

`--json` prints one machine-readable object, `--watch` repeats at the given interval, and `--sm-arch` prints only the live SM architecture (for example `sm_86`), which `macnv-nvcc` uses when no `-arch` is given.

### Power

```sh
macnv power [show] [--json] [--socket PATH]       # power draw, enforced limit, bounds, fan, saved config
macnv power set 300                               # limit in watts (or --watts W, or --mw MW)
macnv power set quiet|balanced|full               # 70% / 80% / 100% of the default limit, rounded to 5 W
macnv power set 380 --allow-over-default          # permit a limit above the default
macnv power set --fan-pwm 60                      # fan duty in percent, where the GPU allows it
macnv power set 300 --no-persist                  # apply live without writing power.json (alias: --no-save)
macnv power reset [all|watts|fan] [--no-persist]  # restore the boot default (default: all)
```

One power limit per request: a positional value, `--watts`, `--mw`, and a preset are mutually exclusive. Presets are clamped to the reported `[min, default]` range. `set` and `reset` persist to `~/.config/macnv/power.json` (`$MACNV_POWER_CONFIG`) by default; `--no-persist`, or its alias `--no-save`, applies the change live and leaves `power.json` untouched. `macnvd` reapplies the saved settings at startup with the precedence `--power-limit`, then `power.json`, then the boot default. `--json` prints `ok`, `power_now_mw`, `power_limit` (`current_mw`, `default_mw`, `min_mw`, `max_mw`, `bounds_known`, with bounds `null` when unknown), `fan` (`rpm`, `pwm_pct`), `sources`, `persisted_fields`, `config_path`, and `persist_err`; failures print `{"ok": false, "error": ..., "errno": ...}`.

On GPUs whose firmware reports its limit read-only, including the RTX 3090 with GSP-RM `570.144`, `show` prints the enforced limit with unknown bounds, presets are refused because the bounds are unknown, and `set` explains that the limit is read-only (`EOPNOTSUPP`). See [HARDWARE.md](HARDWARE.md#power-telemetry).

### Services

```sh
macnv service install [options] [-- llama-server args...]  # write and bootstrap ~/Library/LaunchAgents/com.macnv.*.plist
macnv service status
macnv service start
macnv service stop
macnv service restart
macnv service logs [-f]                                   # alias: macnv logs
macnv service uninstall
macnv logs [macnvd|llama-server|all] [-n N] [-f]          # ~/Library/Logs/macnv/
```

After upgrading `macnv` (via Homebrew or the release installer), run `macnv service restart` so the running `macnvd` daemon matches the installed CLI and Vulkan/CUDA client libraries; `macnv doctor`, `macnv service status`, and connecting CUDA/Vulkan clients warn when a version mismatch is detected.

`macnv service install` writes and bootstraps `com.macnv.macnvd` (`RunAtLoad`, `KeepAlive`) pointing at the prefix's `libexec/macnv/macnvd`. It records `--socket`, `--device`, `--slabs`, `--max-slabs`, `--slab-mib`, `--max-slabs-per-client`, `--power-limit`, `--allow-over-default`, and `--no-power-control`.

`--gaming` selects the `1,820` MiB preset (`4` initial and `14` maximum slabs of `130` MiB each) and records only explicit slab overrides alongside it. Slab counts go up to `24`. The effective `--max-slabs` must be at least `--slabs`.

With `--server llama` (implied by `--model PATH`) it also installs a `com.macnv.llama-server` agent that runs `<prefix>/apps/llama/bin/llama-server` from `macnv app install llama` (from a source checkout, the target prefix is `$MACNV_HOME`, else `~/.local/macnv`), configured by `--host` (default `127.0.0.1`), `--port` (default `18080`), or `--listen HOST:PORT` (`:PORT` stays on `127.0.0.1`; pass `0.0.0.0:PORT` to listen on every interface). A relative `--model` path is resolved against the current directory; `--no-server` installs only the daemon. Logs go to `~/Library/Logs/macnv/macnvd.log` and `llama-server.log`. The repository also contains `scripts/macnv-service.sh`, a source-tree helper that renders `packaging/macos/com.macnv.macnvd.plist.in`. Keep model files used by LaunchAgents on internal storage; headless agents cannot answer the macOS permission prompt for `/Volumes/*`.

### GPU scheduling

`macnv gpu` coordinates Apple GPU and NVIDIA GPU workloads across terminals and worktrees with `flock(2)` leases and no extra daemon. State lives in `$MACNV_GPU_STATE_DIR`, else `$XDG_STATE_HOME/macnv/gpu`, else `~/.local/state/macnv/gpu` (every subcommand also accepts `--state-dir DIR`).

```sh
macnv gpu status [--json] [--socket PATH]
macnv gpu run    --device metal|cuda|nv|both|all [--timeout SECS] [--no-wait] [--label NAME] [--no-yield] -- <cmd...>
macnv gpu submit --device metal|cuda|nv|both|all [--label NAME] [--no-yield] [--json] -- <cmd...>   # prints a job ID
macnv gpu wait <job> [--timeout SECS] [--json]
macnv gpu logs <job> [-n LINES] [-f|--follow]
macnv gpu cancel <job> [--force] [--json]
macnv gpu queue [--json]
macnv gpu pause <metal|cuda|nv|both|all> [--reason TEXT] [--stop-services] [--json]
macnv gpu resume <metal|cuda|nv|both|all> [--json]
macnv gpu clean [--keep N] [--json]
```

`cuda` and `nv` are aliases for the NVIDIA GPU; `all` is an alias for `both`. Metal and CUDA jobs run in parallel; `both` jobs reserve whichever GPU frees first in strict FIFO order so single-GPU bursts cannot starve them. Jobs on the NVIDIA GPU yield the managed `com.macnv.llama-server` LaunchAgent before running and restore it when the CUDA queue drains (`--no-yield` opts out; `pause --stop-services` stops it explicitly). Stale leases left by exited processes are reaped automatically.

### Runtimes

```sh
macnv runtime list [--json]
macnv runtime install tinygpu        # pinned Apple-signed TinyGPU.app: SHA-256 + codesign + TeamIdentifier
macnv runtime install firmware-all   # pinned NVIDIA GSP 570.144 set for Ampere, Ada, and Blackwell
macnv runtime install cuda-headers   # stage CUDA Toolkit headers into share/macnv/cuda-sysroot
macnv runtime install cuda-headers --force    # re-stage headers that are already present
macnv runtime install cublas         # restage the prebuilt cuBLAS/cudart device kernels
macnv runtime install cublas --source PATH    # from a macnv checkout or a kernels directory
macnv runtime install nvk [--universal] [--source MESA_CHECKOUT] [--debug] [--reconfigure]
macnv runtime remove nvk
macnv runtime remove cuda-headers
```

`tinygpu` installs to `/Applications/TinyGPU.app` (or `$MACNV_TINYGPU_APP`) and prints the DriverKit approval step if macOS asks for it. It is not removed by `runtime remove` because it is a system extension. `firmware-all` downloads every pinned file from upstream `linux-firmware`, verifies its SHA-256, and installs into `$MACNV_FW_DEST`, else `$MACNV_FW_DIR`, else `$XDG_DATA_HOME/macnv/firmware` (default `~/.local/share/macnv/firmware`), where `macnvd` finds it across package upgrades; `runtime list` and `runtime remove` use the same location (and `$MACNV_CUDA_SYSROOT` for `cuda-headers`). `cuda-headers` runs `macnv-fetch-cuda-headers`, which copies NVIDIA CUDA Toolkit headers from a local directory (`MACNV_CUDA_INCLUDE_SRC`), an SSH host (`MACNV_NVCC_SSH`), or a network-isolated CUDA container; the headers are never redistributed with macnv.

`runtime list` reports Mesa 26.2.4 NVK. To rebuild in a writable prefix, install the [Vulkan build dependencies](../README.md#headless-vulkan-14) and run `macnv runtime install nvk`. Pass `--universal` to build universal `arm64 + x86_64` client libraries for Rosetta 2 (requires `rustup target add x86_64-apple-darwin`; in an installed prefix, `libmacnv_wire.dylib` must already contain an `x86_64` slice). `--source` uses an existing pinned Mesa checkout without modifying it. `--debug` selects a debug build and `--reconfigure` reruns Meson configuration. Installed builds cache sources and tools in `~/.cache/macnv/nvk`; source builds use `build/nvk`. Installation refreshes discovery for a registered prefix. Removal deletes the driver, staged ICD and matching user registration, not other Vulkan drivers.

Homebrew manages NVK as part of `macnv`. Use `brew reinstall macnv` to restore it or `brew uninstall macnv` to remove the whole package. `runtime install nvk` and `runtime remove nvk` refuse to modify a Homebrew installation.

### Compile and run

```sh
macnv nvcc -cubin -arch=sm_86 -o kernel.cubin kernel.cu   # device-only cubin
macnv nvcc -c -o kernel.o kernel.cu                        # split host+device Mach-O object
macnv nvcc --print-arch                                     # resolved SM architecture
macnv exec cuda -- ./your-cuda-app                          # `nv` is an alias for `cuda`
macnv exec metal -- ./your-metal-app
macnv exec vulkan -- vulkaninfo --summary
```

`macnv nvcc` forwards to `macnv-nvcc`. Device code is compiled by a real NVIDIA `nvcc`, reached in this order: an SSH host (`MACNV_NVCC_SSH=user@host`), an explicit container CLI (`MACNV_CONTAINER_BIN`), Apple `container`, then `docker` (image override `MACNV_CUDA_IMAGE`). In split mode (`-c`), the host pass runs locally with Clang (`--cuda-host-only`) against the CUDA header sysroot and embeds the device fat binary. The target ISA is resolved from an explicit `-arch`, then `$MACNV_CUDA_ARCH`, then the live `macnvd` (`macnv-stat --sm-arch`), then the PCI ID from `ioreg`, falling back to `sm_86`. `--dry-run` prints the runner commands without executing them.

`macnv exec cuda` and `macnv exec metal` locate the runtime in the prefix and export `MACNV_HOME` (installed prefixes only), `MACNV_SOCKET`, the library paths (`MACNV_CUDA_LIB`, `MACNV_CUDART_LIB`, `MACNV_CUBLAS_LIB`, `MACNV_WIRE_LIB`, `MACNV_METAL_LIB`), and `DYLD_LIBRARY_PATH` (in installed prefixes) to the child without overwriting variables you already set.

`macnv exec vulkan` sets `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` to the staged ICD for just the child process and passes `MACNV_SOCKET`. When the opt-in gaming recipe's universal Vulkan loader (`<prefix>/apps/gaming/lib/libvulkan.1.dylib`) is installed, `macnv exec vulkan` also sets `SDL_VULKAN_LIBRARY` (when unset) and prepends `<prefix>/apps/gaming/lib` to `DYLD_FALLBACK_LIBRARY_PATH` so `x86_64` and universal apps find the universal loader. It does not require registration.

### SDK helpers and apps

```sh
macnv sdk prefix                         # print the resolved prefix
macnv sdk env [--shell sh|fish]          # exports: MACNV_HOME (installed prefixes), MACNV_SOCKET, PKG_CONFIG_PATH, CMAKE_PREFIX_PATH, library paths
macnv sdk info [--json] [--socket PATH]  # resolved SDK assets, discovery status, and live daemon telemetry
macnv sdk register [--no-vulkan] [--force] [--system]  # write ~/.config/macnv/sdk.json
macnv sdk unregister [--all] [--system]  # remove this prefix's sdk.json

macnv app list [--json]
macnv app install <llama|sd|gaming> [recipe options...]
macnv app run|serve <app> [args...]
macnv app bench <llama|gaming> [args...]
macnv app bottle gaming [args...]
macnv app remove <app>

macnv gaming install [options...]
macnv gaming bottle <list|status|enable|disable> [args...]
macnv gaming run [options...] [--] <program.exe> [args...]
```

`macnv gaming bench prepare` imports an isolated workload. `macnv gaming bench --apis dx12,dx11,vulkan --repeat 3 --json` runs it under the NVIDIA GPU lease. `macnv gaming bench compare --baseline DIR --candidate DIR` compares completed matrices. See [graphics benchmarks](../recipes/gaming/README.md#graphics-benchmarks) for prerequisites and configuration.

`--system` targets `/Library/Application Support/macnv/sdk.json` instead of the user file, `register --force` registers a source checkout, and `unregister --all` removes any macnv `sdk.json`. `sdk info --json` prints the `sdk.json` fields (`schema_version`, `version`, `prefix`, `socket`, `nvcc`, `pkgconfig_dir`, `cmake_dir`, `libs`) plus `layout`, `cuda_sysroot`, `firmware_dir`, `discovery`, and `daemon`.

When NVK is installed, `macnv setup` and `macnv sdk register` publish `libraries.vulkan` (also in `libs`) and `vulkan_icd` in `sdk.json`. `sdk env` exports the paths without restricting Vulkan driver selection. User registration also writes `$XDG_DATA_HOME/vulkan/icd.d/macnv_nouveau_icd.json` (default `~/.local/share/vulkan/icd.d/macnv_nouveau_icd.json`), so applications can find NVK alongside MoltenVK and macrdna.

`--no-vulkan` skips writing the loader file, including on later NVK installs, until you run `macnv sdk register` without that flag. `--system` only writes the system SDK pointer. If Homebrew provides a shared ICD, registration skips the user copy unless you pass `--force`. It warns only if the shared ICD does not point to this driver. `sdk unregister` and prefix or package uninstall remove the matching user ICD. For Homebrew, run `macnv sdk unregister` before `brew uninstall macnv`.

`macnv app run` fails fast with `macnv app install <app>` when the app is not installed. `remove` deletes only `<prefix>/apps/<app>`. From a source checkout, apps install into `$MACNV_HOME`, else `~/.local/macnv`. On Homebrew installations, `<prefix>/apps` symlinks to `$(brew --prefix)/var/macnv/apps` so installed apps survive `brew upgrade macnv`. See [RECIPES.md](RECIPES.md) and [SDK.md](SDK.md).

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MACNV_HOME` | `~/.local/macnv` (or installed prefix) | SDK prefix |
| `MACNV_SOCKET` | `/tmp/macnvd.sock` | `macnvd` Unix socket |
| `MACNV_GAMING` | unset | Only the literal `1` enables the `macnvd --gaming` slab preset |
| `MACNV_VULKAN_LIB` | staged NVK library | Override the Vulkan library reported to SDK consumers |
| `MACNV_VULKAN_ICD` | staged `nouveau_icd.json` | Override the driver manifest for `exec vulkan` and SDK consumers |
| `MACNV_LOCK_PATH` | `~/.cache/macnv/macnvd.lock` | Single-GPU lockfile |
| `MACNV_DEVICE` | `auto` | GPU selector (`auto`, `index:N`, `pci:10de:XXXX`) |
| `MACNV_FW_DIR` | user firmware dir, else prefix firmware dir | GSP firmware root |
| `MACNV_POWER_CONFIG` | `~/.config/macnv/power.json` | Persisted power settings |
| `MACNV_GPU_STATE_DIR` | `$XDG_STATE_HOME/macnv/gpu`, else `~/.local/state/macnv/gpu` | `macnv gpu` lease state |
| `MACNV_TINYGPU_APP` | `/Applications/TinyGPU.app` | `TinyGPU.app` bundle or executable used by `setup`, `doctor`, `macnvd`, and LaunchAgent services |
| `MACNV_FW_CACHE_DIR` | unset | Local directory of already-downloaded GSP firmware files for `runtime install firmware-all` |
| `TINYNV_SOCKET` | unset (auto-spawn) | Attach-only `TinyGPU.app` server socket for `macnvd` and `macnv-probe` |
| `MACNV_CUDA_LIB`, `MACNV_CUDART_LIB`, `MACNV_CUBLAS_LIB`, `MACNV_WIRE_LIB`, `MACNV_METAL_LIB` | `<prefix>/lib/...` | Library overrides for SDK discovery |
| `MACNV_KERNEL_DIR` | `<prefix>/share/macnv/kernels` | Prebuilt `copy2d`/`gemm` device kernels |
| `MACNV_CUDA_ARCH` | live target | Default `macnv-nvcc` SM architecture |
| `MACNV_CUDA_SYSROOT` | `<prefix>/share/macnv/cuda-sysroot` | CUDA Toolkit headers for host compilation |
| `MACNV_NVCC_SSH` | unset | `user@host` with a CUDA Toolkit for device compilation |
| `MACNV_CONTAINER_BIN`, `MACNV_CUDA_IMAGE` | Apple `container` or `docker`; NVIDIA CUDA devel image | Container runner and image for device compilation |
| `MACNV_APP_SRC_DIR` | `~/.cache/macnv/src/<app>` | Recipe source checkouts |

## Exit status

`macnv` commands exit `0` on success, `1` on runtime failures, and `2` on usage errors.
