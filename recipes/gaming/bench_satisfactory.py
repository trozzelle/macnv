"""Satisfactory's offline, direct-to-save benchmark scenario."""

import re
from pathlib import Path

EXE = Path("Engine/Binaries/Win64/FactoryGameSteam-Win64-Shipping.exe")
SAVED = Path("users/crossover/AppData/Local/FactoryGame/Saved")
SETTINGS = Path("Config/Windows/GameUserSettings.ini")
LEVEL = "/Game/FactoryGame/Map/GameLevel01/Persistent_Level"
SECTION = "[/Script/EngineSettings.GameMapsSettings]"
SAVE = "MacnvBench"
RHI = {"dx11": "D3D11", "dx12": "D3D12", "vulkan": "Vulkan"}


def arguments(api, width, height):
    return [
        "FactoryGame",
        f"-{api}",
        "-windowed",
        f"-ResX={width}",
        f"-ResY={height}",
        "-nosplash",
        "-nosound",
        "-DefaultViewportMouseCaptureMode=NoCapture",
        "-ini:Input:[/Script/Engine.InputSettings]:bCaptureMouseOnLaunch=False",
        "-unattended",
        "-NoMultiplayer",
        "-NoSteamClient",
        "-NO_EOS_OVERLAY",
        "-NoVSync",
        "-DisableSeasonalEvents",
        f"-ini:Engine:{SECTION}:GameDefaultMap={LEVEL}.Persistent_Level,"
        f"{SECTION}:LocalMapOptions=?skipOnboarding?allowPossessAny?loadgame={SAVE}",
    ]


def ready(api, log):
    # A menu also enters InProgress, and an unreadable save can start a new world.
    selected = re.findall(
        r"LogRHI: RHI (\w+) with Feature Level \w+ is supported and will be used", log
    )
    if not selected or selected[-1] != RHI[api]:
        return False
    _, start, travel = log.rpartition("LogLoad: LoadMap: ")
    if not start:
        return False
    url, _, events = travel.partition("\n")
    if not url.startswith(LEVEL + "?") or f"loadgame={SAVE}" not in url.strip().split(
        "?"
    ):
        return False
    _, loaded, rest = events.partition("World Serialization (load):")
    _, completed, level = rest.rpartition("Load map complete ")
    name, _, gameplay = level.partition("\n")
    return bool(
        loaded
        and completed
        and name.strip() == LEVEL
        and "LogConveyorItemSubSystem: Initialized " in gameplay
    )


def upscaler(log):
    # AMD's plugin initialises FSR only on D3D12, so the same settings can run
    # different upscalers per RHI. Report what this run actually used.
    match = re.findall(
        r"Successfully initialized FSR Upscaling provider using version '([^']+)'", log
    )
    return f"fsr-{match[-1]}" if match else None


def saved_scale(path, requested, original_mtime):
    # The game can apply a preset after loading mFloatValues and persists
    # the result only at shutdown. This is not an internal pixel count.
    if path.stat().st_mtime_ns == original_mtime:
        raise RuntimeError("game did not update the restored graphics settings")
    match = re.search(r'\("r\.screenpercentage",\s*([0-9.]+)\)', path.read_text(), re.I)
    actual = float(match[1]) if match else None
    if actual != requested:
        raise RuntimeError(f"game saved render scale {actual}, requested {requested}")
    return actual


def settings(seed, width, height, scale):
    section = "[/Script/FactoryGame.FGGameUserSettings]\n"
    head, found, rest = seed.partition(section)
    if not found:
        raise RuntimeError("source GameUserSettings.ini lacks FactoryGame settings")
    body, sep, tail = rest.partition("\n[")
    values = {
        "ResolutionSizeX": width,
        "ResolutionSizeY": height,
        "LastUserConfirmedResolutionSizeX": width,
        "LastUserConfirmedResolutionSizeY": height,
        "FullscreenMode": 2,
        "LastConfirmedFullscreenMode": 2,
        "PreferredFullscreenMode": 2,
        "bUseVSync": "False",
        "bUseDynamicResolution": "False",
        "FrameRateLimit": "0.000000",
    }
    for key, val in values.items():
        line = f"{key}={val}"
        body, n = re.subn(rf"(?m)^{key}=.*$", line, body)
        if not n:
            body += "\n" + line
    for group, key, val in [
        ("mFloatValues", "r.screenpercentage", f"{scale:.6f}"),
        ("mIntValues", "r.FullScreenMode", "2"),
        ("mIntValues", "FG.InputMode", "1"),
    ]:
        line = re.search(rf"(?m)^{group}=\((.*)\)$", body)
        entry = f'("{key}", {val})'
        if not line:
            body += f"\n{group}=({entry})"
            continue
        entries, n = re.subn(
            r'\("' + re.escape(key) + r'",\s*[^)]*\)', entry, line[1], flags=re.I
        )
        if not n:
            entries += ("," if entries else "") + entry
        body = body[: line.start(1)] + entries + body[line.end(1) :]
    return head + section + body + sep + tail
