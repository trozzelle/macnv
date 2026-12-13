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

## What the installer does

- Downloads DXVK, vkd3d-proton, Vulkan-Headers and Vulkan-Loader and checks each archive against a pinned SHA-256 before extracting it; a cached archive is checked the same way. Use the `MACNV_GAMING_DXVK_URL` / `_SHA256`, `MACNV_GAMING_VKD3D_URL` / `_SHA256`, `MACNV_GAMING_VULKAN_HEADERS_URL` / `_SHA256` and `MACNV_GAMING_VULKAN_LOADER_URL` / `_SHA256` pairs together to install from a mirror or a `file://` URL.
- Builds the pinned Khronos Vulkan-Loader v1.4.363.0 with `-DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"` and `-DCMAKE_OSX_DEPLOYMENT_TARGET` (`MACOS_MIN_VERSION`, default `MACOSX_DEPLOYMENT_TARGET`, else 15.0) into `<prefix>/apps/gaming/lib/libvulkan.1.dylib` (install name `@rpath/libvulkan.1.dylib`, ad-hoc signed, plus a `libvulkan.dylib` link).
- Builds the whole tree in a scratch directory and a sibling of `<prefix>/apps/gaming` and swaps it in with one rename: a bad archive or a failed loader build leaves a fresh prefix untouched and an existing installation intact. `--no-vulkan-loader` skips the loader and removes one staged earlier. `--reconfigure` downloads the archives again; `--dry-run` prints the plan.
- Installs `bin/macnv-wine`, which runs Wine or CrossOver with the DLLs staged into the Wine prefix or bottle (`dxvk/{x64,x32}`, `vkd3d-proton/{x64,x86}`).

Layout: `<prefix>/apps/gaming/{bin/macnv-wine, lib/libvulkan.1.dylib, dxvk/{x64,x32}, vkd3d-proton/{x64,x86}}`. Remove it with `macnv app remove gaming`.
