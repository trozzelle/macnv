"""Timed private gamepad actions between measurements and viewpoint validation."""

import json
import mmap
from pathlib import Path
import re
import struct
import subprocess
import time

AXES = ("strafe", "forward", "turn", "look")
FACTORY = [
    {"name": "right", "ms": 800, "strafe": 60, "turn": 55},
    {"name": "left", "ms": 1450, "strafe": -60, "turn": -55},
]


def load(name):
    start = [{"name": "start"}]
    if name == "still":
        return start
    steps = FACTORY if name == "factory" else json.loads(Path(name).read_text())
    if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
        raise ValueError("expected between 1 and 12 route steps")
    seen = {"start"}
    for s in steps:
        if not isinstance(s, dict) or set(s) - {"name", "ms", *AXES}:
            raise ValueError("invalid route fields")
        key = s.get("name")
        if (
            not isinstance(key, str)
            or not re.fullmatch("[a-zA-Z0-9_-]{1,40}", key)
            or key.casefold() in seen
        ):
            raise ValueError("invalid or duplicate route step name")
        seen.add(key.casefold())
        if type(s.get("ms")) is not int or not 100 <= s["ms"] <= 10000:
            raise ValueError("route step duration must be 100..10000 ms")
        axes = [s.get(k, 0) for k in AXES]
        if not any(axes) or any(type(v) is not int or abs(v) > 100 for v in axes):
            raise ValueError(
                "expected nonzero motion using integer axes from -100 to 100"
            )
    return start + steps


def move(path, step, monitor):
    with path.open("r+b") as f, mmap.mmap(f.fileno(), 32) as pad:
        if not struct.unpack_from("<I", pad, 16)[0]:
            raise RuntimeError("game is not polling the private XInput gamepad")
        seq = struct.unpack_from("<I", pad)[0] + 1
        axes = [round(step.get(k, 0) * 32767 / 100) for k in AXES]
        struct.pack_into("<I4h", pad, 4, step["ms"], *axes)
        struct.pack_into("<I", pad, 0, seq)
        deadline = time.monotonic() + step["ms"] / 1000 + 3
        while time.monotonic() < deadline:
            monitor()
            _, done, polls, actual = struct.unpack_from("<4I", pad, 16)
            if done == seq:
                if polls < 2 or not step["ms"] <= actual <= step["ms"] + 200:
                    raise RuntimeError(
                        f"unstable gamepad timing: {actual} ms, {polls} polls"
                    )
                return {"elapsed_ms": actual, "active_polls": polls}
            time.sleep(0.05)
        raise RuntimeError("timed out waiting for the game to consume the route step")


def fingerprint(png):
    # Low-resolution luminance rejects a change in composition without
    # requiring pixel equality between renderers. Sample outside timing.
    bmp = png.with_suffix(".bmp")
    try:
        subprocess.run(
            [
                "/usr/bin/sips",
                "-z",
                "18",
                "32",
                "-s",
                "format",
                "bmp",
                png,
                "--out",
                bmp,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=10,
        )
        image = bmp.read_bytes()
    finally:
        bmp.unlink(missing_ok=True)
    offset = struct.unpack_from("<I", image, 10)[0]
    width, height, _, bits = struct.unpack_from("<iiHH", image, 18)
    if (width, abs(height)) != (32, 18) or bits not in (24, 32):
        raise RuntimeError("unexpected thumbnail format")
    pixels = []
    rows = range(18) if height < 0 else reversed(range(18))
    for y in rows:
        for x in range(32):
            b, g, r = struct.unpack_from(
                "BBB", image, offset + (y * 32 + x) * (bits // 8)
            )
            pixels.append((r * 3 + g * 6 + b) // 10)
    if max(pixels) - min(pixels) < 24:
        raise RuntimeError("empty game image")
    return pixels


def distance(a, b):
    if len(a) != 576 or len(b) != 576:
        raise RuntimeError("missing viewpoint evidence")
    shift = (sum(a) - sum(b)) / len(a)
    return round(sum(abs(x - y - shift) for x, y in zip(a, b)) / len(a), 2)


def check_view(expected, actual, name):
    delta = distance(expected, actual)
    if delta > 24:
        raise RuntimeError(f"viewpoint mismatch at {name} (luminance distance {delta})")
    return delta
