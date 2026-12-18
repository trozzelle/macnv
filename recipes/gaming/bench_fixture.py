"""Private CrossOver Preview bottles. Never import a Steam profile or its registry."""

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import tempfile
import uuid

import bench_satisfactory as sat

BASE = Path.home() / "Library/Application Support/macnv/bench"
BOTTLES = Path.home() / "Library/Application Support/CrossOver/Bottles"
PREVIEW = Path(
    "/Applications/CrossOver Preview.app/Contents/SharedSupport/CrossOver/bin/wine"
)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def inside(root, path):
    if not path.resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f"path escapes benchmark directory: {path}")
    return path


def validate_fixture(root, workload):
    if root.is_symlink() or root.stat().st_uid != os.getuid():
        raise RuntimeError("refusing unowned or linked benchmark fixture")
    manifest = json.loads((root / "fixture.json").read_text())
    if manifest.get("workload") != workload or manifest.get("version") != 1:
        raise RuntimeError("unrecognized benchmark fixture")
    bottle = root / "bottle"
    drive = bottle / "drive_c"
    if (
        bottle.is_symlink()
        or drive.is_symlink()
        or not (bottle / "system.reg").is_file()
        or (bottle / "dosdevices/c:").resolve() != drive.resolve()
    ):
        raise RuntimeError("invalid benchmark bottle or drive mapping")
    for path in [
        "windows/system32",
        "windows/syswow64",
        sat.SAVED / sat.SETTINGS.parent,
        sat.SAVED / "SaveGames/common",
        sat.SAVED / "Logs",
        "macnv-control",
    ]:
        inside(drive, drive / path)
    exe = Path(manifest["exe"])
    if not re.fullmatch(r"macnv-[a-f0-9]{12}", exe.parts[0]) or ".." in exe.parts:
        raise RuntimeError("expected an isolated executable")
    if digest(inside(drive, drive / exe)) != manifest["exe_sha256"]:
        raise RuntimeError("benchmark executable has changed")
    for name, sha in manifest["seeds"].items():
        if digest(inside(root, root / name)) != sha:
            raise RuntimeError(f"benchmark input changed: {name}")
    return manifest


def loader_path(prefix):
    """The installed universal Khronos loader; never fall back to MoltenVK."""
    path = prefix / "apps/gaming/lib/libvulkan.1.dylib"
    try:
        with path.open("rb") as f:
            magic = f.read(4)
    except OSError:
        magic = b""
    if magic not in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        raise RuntimeError(
            f"install the gaming recipe with its universal Vulkan loader (not --no-vulkan-loader): {path}"
        )
    return path


def clear_stale_pad(drive, exe):
    """Remove a leftover benchmark xinput1_4.dll link, and only that link.

    It must be a regular file sharing an inode with the private macnv-control/pad.dll.
    Anything else is a game or unknown DLL and is never touched.
    """
    plugin = drive / Path(exe).parent / "xinput1_4.dll"
    pad = drive / "macnv-control/pad.dll"
    try:
        found = plugin.lstat()
    except FileNotFoundError:
        return
    try:
        mine = pad.lstat()
    except FileNotFoundError:
        mine = None
    if not (
        stat.S_ISREG(found.st_mode)
        and mine
        and stat.S_ISREG(mine.st_mode)
        and os.path.samestat(found, mine)
    ):
        raise RuntimeError(
            f"refusing to replace an unrecognized xinput1_4.dll: {plugin}"
        )
    plugin.unlink()


def prepare(root, args, wine):
    if root.exists():
        raise RuntimeError(f"fixture already exists; choose a new --scene: {root}")
    source = None
    seeds = {}
    if args.workload == "satisfactory":
        if not args.source_bottle or not args.save:
            raise ValueError("prepare requires --source-bottle NAME and --save NAME")
        source = (BOTTLES / Path(args.source_bottle).expanduser()).resolve() / "drive_c"
        game = source / "Program Files (x86)/Steam/steamapps/common/Satisfactory"
        exe = sat.EXE
        saves = source / sat.SAVED / "SaveGames"
        matches = [p for p in saves.glob("*/*.sav") if p.stem == args.save]
        if len(matches) != 1:
            raise ValueError(
                "expected exactly one matching .sav; specify its name without the extension"
            )
        seeds = {"seed.sav": matches[0], "seed.ini": source / sat.SAVED / sat.SETTINGS}
    else:
        if not args.exe:
            raise ValueError("prepare requires the licensed Windows --exe path")
        app = args.exe.expanduser().resolve(strict=True)
        game, exe = app.parent, Path(app.name)
        if app.name.lower() != "gravitymark.exe":
            raise ValueError("expected GravityMark.exe")
    if not (game / exe).is_file() or root.is_relative_to(game.resolve()):
        raise ValueError(f"invalid game source: {game}")
    if any(p.is_symlink() for p in game.rglob("*")):
        raise RuntimeError(
            "game directory contains symbolic links; refusing an unisolated clone"
        )
    root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root.parent) as tmp:
        stage = Path(tmp)
        bottle = stage / "bottle"
        drive = bottle / "drive_c"
        for name, src in seeds.items():
            shutil.copyfile(src, stage / name)
        subprocess.run(
            [
                wine.with_name("cxbottle"),
                "--bottle",
                bottle,
                "--create",
                "--template",
                "win11_64",
                "--winearch",
                "arm64",
                "--param",
                "Bottle:MenuMode=ignore",
                "--param",
                "Bottle:AssocMode=ignore",
            ],
            check=True,
            stdout=2,
            timeout=120,
        )
        if not re.search(
            r'(?m)^"WineArch"\s*=\s*"arm64"', (bottle / "cxbottle.conf").read_text()
        ):
            raise RuntimeError("Preview did not create an ARM64 bottle")
        subdir = "macnv-" + uuid.uuid4().hex[:12]
        subprocess.run(
            ["/bin/cp", "-cR", game, drive / subdir], check=True, timeout=300
        )
        if source:
            # Use the same installed Visual C++ runtime, not the source registry or Steam.
            for pattern in ["msvcp140*.dll", "vcruntime140*.dll"]:
                for dll in (source / "windows/system32").glob(pattern):
                    shutil.copyfile(dll, drive / "windows/system32" / dll.name)
        relative = Path(subdir) / exe
        manifest = {
            "version": 1,
            "workload": args.workload,
            "exe": str(relative),
            "exe_sha256": digest(drive / relative),
            "seeds": {name: digest(stage / name) for name in seeds},
        }
        (stage / "fixture.json").write_text(json.dumps(manifest, indent=2))
        validate_fixture(stage, args.workload)
        stage.rename(root)
    return manifest


def restore(root, args):
    saved = root / "bottle/drive_c" / sat.SAVED
    config = saved / sat.SETTINGS
    game_save = saved / "SaveGames/common" / f"{sat.SAVE}.sav"
    scalability = config.with_name("Scalability.ini")
    for target in [config, game_save, config.with_name("Engine.ini"), scalability]:
        inside(saved, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
    shutil.copyfile(root / "seed.sav", game_save)
    config.write_text(
        sat.settings(
            (root / "seed.ini").read_text(encoding="utf-8-sig"),
            *args.resolution,
            args.render_scale,
        )
    )
    # A saved quality preset can overwrite the requested screen percentage
    # on startup. Override that one key regardless of the selected tier.
    scalability.write_text(
        "".join(
            f"[TSRPreset@{tier}]\nr.ScreenPercentage={args.render_scale}\n"
            for tier in (0, 1, 2, 3, "Cine")
        )
    )
    config.with_name("Engine.ini").write_text(
        "[SystemSettings]\nt.IdleWhenNotForeground=0\nt.MaxFPS=0\nr.VSync=0\n"
        "Slate.RequireFocusForGamepadInput=0\n"
        "[CrashReportClient]\nbAgreeToCrashUpload=False\n"
    )
    log = saved / "Logs/FactoryGame.log"
    log.unlink(missing_ok=True)
    return log


def winpath(relative):
    return str(PureWindowsPath("C:/") / relative)
