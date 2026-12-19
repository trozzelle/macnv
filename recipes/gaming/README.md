# Gaming Recipe (DXVK + vkd3d-proton over Mesa NVK)

Opt-in recipe that stages pinned **DXVK** v2.6.1 (Direct3D 8/9/10/11 to Vulkan) and **vkd3d-proton** v2.14.1 (Direct3D 12 to Vulkan) under `<prefix>/apps/gaming/`, builds a universal `arm64 + x86_64` Khronos Vulkan loader, and launches Windows games through Wine or CrossOver (Rosetta 2 `x86_64` bottles and native `arm64` WoW64 builds) on macnv's NVK Vulkan driver.

The recipe uses only an installed macnv prefix. It never reads a source or build tree.

## Prerequisites

1. The NVK driver in the prefix. A Rosetta 2 (`x86_64`) Wine process loads the `x86_64` slices of `libvulkan_nouveau`, `libmacnv_wsi_metal`, `libmacnv_wire` and `libmacnv_metal`, so install them universal:
   ```sh
   macnv runtime install nvk --universal
   ```
   A plain `macnv runtime install nvk` builds `arm64` only, which serves native `arm64` WoW64 Wine but not Rosetta 2 bottles. `macnv doctor` reports the slices of `libvulkan_nouveau.dylib`, and the installer warns when one lacks its `x86_64` slice.
2. `macnvd` running with the NVIDIA GPU attached (`macnv doctor`).
3. Wine (`brew install --cask wine-stable`) or CrossOver.app, `zstd` (`brew install zstd`) for the vkd3d-proton archive, and `cmake` (`brew install cmake`) with the Xcode command line tools for the Vulkan loader (`--no-vulkan-loader` skips that step).

## Install and run

```sh
macnv app install gaming            # or: macnv gaming install
macnv gaming run --bottle ~/Games/prefix -- game.exe
macnv gaming run --crossover --bottle Steam --dxvk-hud -- game.exe
```

`macnv app run gaming` and `macnv gaming run` start `run.sh`, which runs the game through `macnv exec vulkan`:

| Option | Effect |
| --- | --- |
| `--prefix <dir>` | macnv prefix (default: `$MACNV_HOME`, the prefix the script is installed in, else `~/.local/macnv`) |
| `--crossover` | use CrossOver's `wine` (`MACNV_CROSSOVER_WINE`, default the CrossOver.app one) |
| `--bottle <name or path>` | a Wine prefix (`WINEPREFIX`) or CrossOver bottle; with `--crossover` a bare name selects the CrossOver bottle (`CX_BOTTLE`) |
| `--wine <path>` | Wine executable (`MACNV_WINE_BIN`) |
| `--dxvk-hud[=<spec>]` | `DXVK_HUD` (default `fps`) |
| `--dry-run` | print the command and its environment instead of running it |

`run.sh` sets `WINEDLLOVERRIDES` so DXVK and vkd3d-proton win over Wine's built-in Direct3D. When `<prefix>/apps/gaming/lib/libvulkan.1.dylib` exists it also sets `SDL_VULKAN_LIBRARY` (unless already set) and puts `<prefix>/apps/gaming/lib` first in `DYLD_FALLBACK_LIBRARY_PATH`, so native and Rosetta 2 processes load the same universal loader. `macnv exec vulkan` does the same for any command. For CrossOver the same settings travel through `--env` (via `CX_ENV`), because CrossOver's `wine` does not pass its environment on.

Under System Integrity Protection, macOS drops `DYLD_*` variables when it starts a `#!/bin/sh` or `#!/usr/bin/env` script: point `--wine` at the Mach-O `wine` or `wine64` binary rather than a wrapper script.

## CrossOver and Steam without a terminal

CrossOver.app and Steam started from the GUI never see the environment of `run.sh`. `bottle.sh` writes the settings into the bottle once:

```sh
macnv gaming bottle list
macnv gaming bottle enable Steam
macnv gaming bottle enable Steam --hud fps
macnv gaming bottle status Steam
macnv gaming bottle disable Steam       # everything back as it was
```

A bottle is a name looked up in `CX_BOTTLE_PATH` (default: CrossOver's `BottlePath` preference, else `~/Library/Application Support/CrossOver/Bottles`) or a path containing a slash. Quit CrossOver and every program in the bottle first; `--force` overrides the running-`wineserver` check and `--dry-run` prints the plan.

`enable` needs the NVK ICD (`macnv_nouveau_icd.json` or the staged `nouveau_icd.json`), the DXVK and vkd3d-proton files from `macnv app install gaming`, and an `x86_64` Khronos `libvulkan.1.dylib` (the installed one, else `$VULKAN_SDK/lib`, `/usr/local/lib`, `/opt/homebrew/lib`, or `CX_LIBVULKAN`). In the bottle it:

- copies the 64-bit DLLs into `drive_c/windows/system32` and the 32-bit ones into `syswow64`;
- sets the Direct3D 8-12 and `dxgi` overrides to `native,builtin` in `user.reg`;
- sets `CX_GRAPHICS_BACKEND=wined3d` (CrossOver honors `CX_LIBVULKAN` only under that backend), `CX_LIBVULKAN`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES` and `MACNV_SOCKET` (`--socket`, else `$MACNV_SOCKET`, else `/tmp/macnvd.sock`) in `cxbottle.conf`, plus `DXVK_HUD` with `--hud`.

Every other line of both files is kept, including comments, line endings and unrelated keys. `enable` refuses a bottle whose `cxbottle.conf`, `user.reg`, state or backup is a symbolic link, or whose `drive_c`, `windows`, `system32` or `syswow64` resolves outside the bottle, and refuses values CrossOver would misread. The first `enable` saves what it replaces in `<bottle>/.macnv-gaming.state` and `<bottle>/.macnv-gaming.backup` before it changes anything; `disable` restores it exactly, a DLL symbolic link included. Running `enable` again updates the settings and keeps the original backups.

## Graphics benchmarks

Requires CrossOver Preview with ARM64 bottles, macnvd running with `--gaming`, the installed gaming recipe **including its universal Vulkan loader** (`apps/gaming/lib/libvulkan.1.dylib`; a `--no-vulkan-loader` install is rejected before any results directory is created and the runner never falls back to MoltenVK), Python 3.9+ and `brew install mingw-w64`. Use a logged-in Mac desktop with the target display visible. A game window may take focus at startup. Focus is checked on the translated Windows side as well as the macOS host, and the two can disagree. The runner attempts to return it to the previous app and requires background operation during measurement unless you specify `--foreground`. It never sends keyboard or mouse input.

Import an installed Windows Steam copy of Satisfactory and a named save (without `.sav`). Choose a save with a recognizable view of an active factory. The source bottle must contain exactly one save matching that name and an existing `GameUserSettings.ini`.

```sh
macnv gaming bench prepare --source-bottle 'My Steam Bottle' --save Factory
macnv gaming bench --apis dx12,dx11,vulkan --display 2 --resolution 1280x800 \
    --render-scale 100 --warmup 30 --duration 10 --repeat 3 --route factory --json
macnv gaming bench --apis dx12 --variant no-descriptor-buffer --diagnostic
macnv gaming bench --apis dx12 --env NVK_MACNV_MIRROR_STATS=1 --game-arg=-sm5
macnv gaming bench compare --baseline RUN_ID --candidate RUN_ID --json
```

**Controlled experiments.** The runner starts the game with a fixed environment and ignores `NVK_*`, `VKD3D_*`, `DXVK_*` and similar variables from your shell. To change one for an experiment, pass `--env KEY=VALUE` (repeatable; only `NVK_`, `VKD3D_`, `DXVK_` and `MESA_` variables. `VKD3D_DISABLE_EXTENSIONS` stays under `--variant`, and `DXVK_LOG_LEVEL`, `DXVK_LOG_PATH`, `VKD3D_DEBUG` and `VKD3D_LOG_FILE` stay under the runner, which reads those logs to check the renderer and driver. Values may contain spaces, quotes and backslashes). `--game-arg=-flag` appends a game argument; the API, window mode and resolution switches, including GravityMark's `-direct3d11`, `-direct3d12`, `-width` and `-height` and Unreal switches written with a leading `/`, stay under the runner's control and are rejected. Both are recorded under `overrides` in the report and shown by `compare`, which accepts runs with different overrides so a single change can be measured against a baseline. With `--env NVK_MACNV_MIRROR_STATS=1`, each run records NVK's cumulative mirror counters under `nvk_mirror`; NVK keeps them per Vulkan device, so they cover that device's lifetime, loading included, and belong to the last device that printed them. `dumps` counts the counter lines and `destroy_dumps` the devices that were destroyed; a value above 1 means the game created more than one device. Satisfactory runs also record the `upscaler` the game initialised, which can differ by API for the same settings (for example FSR on DX12 only). `upscaler: null` means FSR was not detected; it does not mean that no upscaler ran, because the other upscalers are not detected.

`prepare` creates a private Preview bottle under `~/Library/Application Support/macnv/bench/fixtures/`. It copies the game (APFS clone when possible), Visual C++ runtimes, save and graphics settings, not Steam, cloud data or the source registry. Allow space for a full copy on filesystems without cloning. Fixtures do not auto-update. Use `--scene NAME` on both prepare and run to create another fixture. The runner restores the private save and settings on each launch; shader caches can persist. Compare warmed runs separately from cold starts. Offline player identity may differ from Steam.

**Viewpoints matter.** Satisfactory uses a virtual XInput gamepad local to the offline copy. The default `--route factory` records the starting view, strafes and turns right, then strafes and turns back to the left. `--duration` applies **per view**. Movement FPS (`approach_fps`) is measured separately from the stationary samples, and its WSI window includes the controller polling boundary around the action. Screen Recording permission is required for the view checks. Use `--route still` for the starting view alone, or `--route path.json` with up to 12 steps after the implicit `start`:

```json
[
  {"name": "walk", "ms": 650, "forward": 60},
  {"name": "overlook", "ms": 800, "strafe": -55, "turn": 50, "look": -30}
]
```

Stick axes are integers from -100 to 100. Each action lasts 100–10000 ms. Pick a route clear of obstacles. The runner checks controller polling and samples only the game's window before and after each capture (macOS Screen Recording permission required). `--screenshot` keeps the PNGs. A coarse luminance comparison rejects stationary routes, substantial drift and mismatched views across APIs or repeats. It's a guard against measuring the wrong view, not proof of an identical camera pose. Inspect new routes before relying on them.

The runner requests a window on the specified Windows display, checks the selected renderer and loaded save, waits for stable presentation, measures, requests close and checks daemon release. `--timeout` bounds startup including warmup. The NVIDIA lease is acquired automatically or inherited from `macnv gpu submit --device nv`. Do not run unmanaged graphics clients concurrently: daemon counters are global. `--dry-run` prints the requested matrix without touching the bottle or GPU; it has no effect on `compare`. A stale `xinput1_4.dll` left by an interrupted run is removed only when it is a regular file hard-linked to the fixture's own `macnv-control/pad.dll` and no benchmark game is running; any other DLL aborts the run untouched. Existing version-1 fixtures need no re-preparation. On SIGTERM, SIGINT, SIGHUP or SIGQUIT the runner ignores further stop signals and cleans up once.

Results in `~/Library/Application Support/macnv/bench/results/` include a JSON report, game and controller logs, per-frame WSI timestamps, GPU and CPU samples, and paired daemon diagnostics. `--diagnostic` adds stack sampling. Reported FPS counts WSI presentations, not game simulation ticks. For Satisfactory, the runner overrides the screen percentage in each graphics preset and checks the saved setting after exit. This is not a measurement of internal render resolution. `--json` prints one report to stdout; progress goes to stderr. Failure exits nonzero. Compare accepts run directories or IDs and requires matching scenarios and completed runs. Keep logs private: they may contain game identifiers.

Exit `0` means valid measurements and clean exits. Exit `3` (Satisfactory only) means validated measurements but an abnormal process exit **after** the requested close and logged engine shutdown (`measurements_ok: true`, `ok: false`). This can occur with [Satisfactory's Vulkan shutdown crash](https://questions.satisfactorygame.com/post/6ae908f439d88d4b094a8b05). Inspect `exit_failures`; the matrix continues only after process termination and daemon release. `compare` preserves this status. Other nonzero exits indicate invalid results or command errors; do not score those runs.

For an optional experimental control, use `prepare --workload gravitymark --exe /path/to/GravityMark.exe` with an already licensed Windows x64 installation in a dedicated folder. Run with `--workload gravitymark --apis dx12,vulkan`. The entire executable directory is copied. The runner requests continuous windowed rendering rather than a scored submission. Launch flags and renderer output vary by release, especially DX11; missing renderer evidence fails the run.

## What the installer does

- Downloads DXVK, vkd3d-proton, Vulkan-Headers and Vulkan-Loader and checks each archive against a pinned SHA-256 before extracting it; a cached archive is checked the same way. Use the `MACNV_GAMING_DXVK_URL` / `_SHA256`, `MACNV_GAMING_VKD3D_URL` / `_SHA256`, `MACNV_GAMING_VULKAN_HEADERS_URL` / `_SHA256` and `MACNV_GAMING_VULKAN_LOADER_URL` / `_SHA256` pairs together to install from a mirror or a `file://` URL.
- Builds the pinned Khronos Vulkan-Loader v1.4.363.0 with `-DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"` and `-DCMAKE_OSX_DEPLOYMENT_TARGET` (`MACOS_MIN_VERSION`, default `MACOSX_DEPLOYMENT_TARGET`, else 15.0) into `<prefix>/apps/gaming/lib/libvulkan.1.dylib` (install name `@rpath/libvulkan.1.dylib`, ad-hoc signed, plus a `libvulkan.dylib` link).
- Builds the whole tree in a scratch directory and a sibling of `<prefix>/apps/gaming` and swaps it in with one rename: a bad archive or a failed loader build leaves a fresh prefix untouched and an existing installation intact. `--no-vulkan-loader` skips the loader and removes one staged earlier. `--reconfigure` downloads the archives again; `--dry-run` prints the plan.
- Installs `bin/macnv-wine`, which runs Wine or CrossOver with the DLLs staged into the Wine prefix or bottle (`dxvk/{x64,x32}`, `vkd3d-proton/{x64,x86}`).

Layout: `<prefix>/apps/gaming/{bin/macnv-wine, lib/libvulkan.1.dylib, dxvk/{x64,x32}, vkd3d-proton/{x64,x86}}`. Remove it with `macnv app remove gaming`.
