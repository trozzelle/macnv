"""Supervise an owned Windows child and correlate it with a native NVK client."""

import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

import bench_capture as telemetry
import bench_fixture as fixture
import bench_gravity
import bench_route as route
import bench_satisfactory as sat

DISABLED = (
    "VK_EXT_calibrated_timestamps,VK_EXT_mesh_shader,VK_EXT_device_generated_commands"
)


def match_pid(processes, exe):
    # Each fixture has its own random Windows installation path. The parent
    # controller's argv also contains that path, but not as the first token.
    matches = re.findall(
        r'^\s*(\d+)\s+"?' + re.escape(exe) + r'"?(?:\s|$)', processes, re.M | re.I
    )
    if len(matches) > 1:
        raise RuntimeError("ambiguous game processes in the benchmark bottle")
    return int(matches[0]) if matches else None


def game_pid(exe):
    ps = subprocess.check_output(
        ["/bin/ps", "-axww", "-o", "pid=,args="], text=True, errors="replace"
    )
    return match_pid(ps, exe)


def server_pid(bottle):
    # Wine keys its server working directory by the prefix device/inode.
    st = bottle.stat()
    target = f"/server-{st.st_dev:x}-{st.st_ino:x}"
    rows = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-c", "wineserver", "-d", "cwd", "-Fn"],
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout
    for line in rows.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        if line.startswith("n") and line.endswith(target):
            return pid
    return None


@lru_cache(maxsize=1)
def desktop():
    return ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )


def front_pid():
    # GetForegroundWindow only knows about the Wine desktop. A game can
    # still be its foreground window while another macOS app is active.
    serial = (ctypes.c_uint32 * 2)()
    pid = ctypes.c_int()
    if (
        desktop().GetFrontProcess(serial)
        or desktop().GetProcessPID(serial, ctypes.byref(pid))
        or pid.value <= 0
    ):
        raise RuntimeError("cannot determine macOS focus")
    return pid.value


def jxa(script):
    return subprocess.check_output(
        [
            "/usr/bin/osascript",
            "-l",
            "JavaScript",
            "-e",
            'ObjC.import("AppKit");var front=$.NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier;'
            + script,
        ],
        text=True,
        timeout=5,
    ).strip()


def screenshot(pid, path):
    # Never capture the desktop or another application's window.
    win = jxa(f"""ObjC.import("CoreGraphics");
        var all=ObjC.deepUnwrap(ObjC.castRefToObject($.CGWindowListCopyWindowInfo(17,0)));
        var own=all.filter(w=>w.kCGWindowOwnerPID==={pid} && w.kCGWindowLayer===0);
        own.sort((a,b)=>b.kCGWindowBounds.Width-a.kCGWindowBounds.Width);
        own.length ? own[0].kCGWindowNumber : 0""")
    if not win.isdecimal() or int(win) == 0:
        raise RuntimeError("game has no visible macOS window")
    subprocess.run(
        ["/usr/sbin/screencapture", "-x", "-o", "-l", win, path], check=True, timeout=5
    )


def compile_controller(drive, pad):
    folder = drive / "macnv-control"
    folder.mkdir(exist_ok=True)
    compiler = shutil.which("x86_64-w64-mingw32-gcc")
    if not compiler:
        raise RuntimeError("install MinGW-w64 (brew install mingw-w64)")
    binary = folder / "window.exe"
    binary.unlink(missing_ok=True)
    subprocess.run(
        [
            compiler,
            "-municode",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            Path(__file__).with_name("bench_window.c"),
            "-o",
            binary,
            "-luser32",
        ],
        check=True,
        timeout=60,
    )
    if pad:
        target = folder / "pad.dll"
        target.unlink(missing_ok=True)
        subprocess.run(
            [
                compiler,
                "-shared",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                Path(__file__).with_name("bench_pad.c"),
                "-o",
                target,
            ],
            check=True,
            timeout=60,
        )
    return binary.relative_to(drive)


# Overrides reach the game only through CX_ENV. They are limited to the
# translation layers and the driver; the bottle, Wine and loader stay fixed.
ENV_PREFIXES = ("NVK_", "VKD3D_", "DXVK_", "MESA_")
# Owned by --variant, so a report's variant always describes the run.
ENV_VARIANT = {"VKD3D_DISABLE_EXTENSIONS"}
# The runner's API and NVK checks read the translators' info-level logs, so
# the level and the destination of those logs stay fixed.
ENV_RUNNER = {"DXVK_LOG_LEVEL", "DXVK_LOG_PATH", "VKD3D_DEBUG", "VKD3D_LOG_FILE"}
# Arguments the benchmark sets itself: the RHI, window and resolution, for
# Unreal (-flag or /flag) and for GravityMark.
GAME_ARG_RESERVED = re.compile(
    r"[-/](dx1[12]|d3d1[12]|direct3d1[12]|vulkan|opengl|windowed|fullscreen"
    r"|resx|resy|width|height)(=|$)",
    re.I,
)


def parse_env(pairs):
    env = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            raise ValueError(f"--env expects KEY=VALUE, got {pair!r}")
        if not key.startswith(ENV_PREFIXES):
            raise ValueError(
                f"--env {key}: only {', '.join(ENV_PREFIXES)} variables can be set"
            )
        if key in ENV_VARIANT:
            raise ValueError(f"--env {key}: use --variant instead")
        if key in ENV_RUNNER:
            raise ValueError(
                f"--env {key}: the runner needs it to check the renderer and driver"
            )
        if key in env:
            raise ValueError(f"--env {key} given twice")
        if any(c in value for c in "\0\n\r"):
            raise ValueError(f"--env {key}: value contains a control character")
        env[key] = value
    return env


def check_game_args(values):
    for value in values:
        if not value or any(c in value for c in "\0\n\r"):
            raise ValueError(f"--game-arg: invalid argument {value!r}")
        if GAME_ARG_RESERVED.match(value):
            raise ValueError(
                f"--game-arg {value}: the benchmark sets the API, window and resolution"
            )
    return list(values)


MIRROR_LINE = re.compile(r"^nvk (mirror_stats|mirror_drain) \((\w+)\): (.*)$", re.M)


def mirror_stats(log):
    """Last cumulative NVK mirror counters (NVK_MACNV_MIRROR_STATS=1), or None.

    NVK keeps them per Vulkan device and prints them every 2000 submits and
    when the device is destroyed, so they cover that device's lifetime,
    loading included, not one viewpoint. The lines do not name the device: the
    result belongs to whichever device printed last. `dumps` counts every
    counter line and `destroy_dumps` the devices that were destroyed, so a
    value above 1 means the process created more than one device.
    """
    found = {}
    dumps = {"mirror_stats": 0, "destroy": 0}
    for kind, tag, body in MIRROR_LINE.findall(log):
        if kind == "mirror_stats":
            dumps["mirror_stats"] += 1
            dumps["destroy"] += tag == "destroy"
        # Nested groups such as cause(dirty=1 ...) flatten to cause_dirty.
        flat = re.sub(
            r"(\w+)\(([^)]*)\)",
            lambda m: " ".join(f"{m[1]}_{kv}" for kv in m[2].split()),
            body,
        )
        values = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", flat)}
        found[kind] = dict(values, tag=tag)
    if "mirror_stats" not in found:
        return None
    stats = found["mirror_stats"]
    stats["dumps"] = dumps["mirror_stats"]
    stats["destroy_dumps"] = dumps["destroy"]
    if stats.get("total_B"):
        stats["desc_only_share"] = round(stats["desc_only_B"] / stats["total_B"], 4)
    if "mirror_drain" in found:
        stats["drain"] = found["mirror_drain"]
    return stats


def cx_quote(text):
    """Quote text as one word for CrossOver's Perl shellwords parser.

    Inside single quotes a backslash is literal in a POSIX shell but not in
    shellwords, so every backslash and single quote goes outside the quotes,
    as cx_env_quote does in install.sh.
    """
    escaped = {"\\": "'\\\\'", "'": "'\\''"}
    return "'" + "".join(escaped.get(c, c) for c in text) + "'"


def environment(wine, args):
    disabled = DISABLED
    if args.variant == "no-descriptor-buffer":
        disabled += ",VK_EXT_descriptor_buffer"
    extra = {
        "WINEMSYNC": "1",
        "NVK_MACNV_MIRROR": "1",
        "VKD3D_DISABLE_EXTENSIONS": disabled,
        "DXVK_LOG_LEVEL": "info",
        "VKD3D_DEBUG": "info",
    }
    extra.update(getattr(args, "env", None) or {})
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "CX_",
                "WINE",
                "VK_",
                "DXVK_",
                "VKD3D_",
                "NVK_",
                "MESA_",
                "MACNV_WINE",
                "MACNV_VULKAN_",
                "SDL_VULKAN_",
            )
        )
    }
    if args.workload == "satisfactory":
        env["WINEDLLOVERRIDES"] = "xinput1_4=n"
    env.update(
        MACNV_CROSSOVER_WINE=str(wine),
        CX_ENV=" ".join(cx_quote(f"{k}={v}") for k, v in extra.items()),
    )
    return env


def exit_status(event, after_close):
    if event.get("event") != "exit" or event["forced"]:
        raise RuntimeError(f"unclean game shutdown: {event}")
    code = event["code"]
    if code:
        # Keep measurements only if a freshly requested close reached engine
        # shutdown. A later process fault still fails the lifecycle check.
        _, closed, tail = after_close.partition(
            "RequestExit(0, UGameEngine::Tick.ViewportClosed)"
        )
        if not closed or "LogExit: Game engine shut down" not in tail:
            raise RuntimeError(f"game crashed before engine shutdown: {code:#x}")
    return {"exit_code": code, "clean_exit": code == 0}


# The controller stops its target when the heartbeat file has not changed for
# 1.5 s, so the beat must be much faster than that.
BEAT_INTERVAL = 0.25
# Interrupted cleanup must finish inside the job's 3 s cancellation grace.
CANCEL_BUDGET = 2.8
# Time for the controller watchdog to notice a stopped heartbeat.
STALE_WAIT = 1.9


def controller_timeout(args):
    # Hard deadline for the whole controller lifetime; it must outlast every
    # bounded wait in a run, including route motion and diagnostic captures.
    total = args.timeout + 60
    for step in args.route:
        total += args.duration + 20 + -(-step.get("ms", 0) // 1000) + 4
        total += 10  # two daemon diagnostic requests
        if args.diagnostic:
            total += args.duration + 30
    return min(total, 86400)


class Heartbeat:
    """File exclusively owned by one run and refreshed by a background thread.

    The controller treats a value that stops changing as a dead host, so this
    keeps working only while the host process is alive, even if it is killed
    with SIGKILL.
    """

    def __init__(self, path):
        self.path = path
        self.fd = None
        self.stopped = threading.Event()
        self.thread = None

    def start(self):
        self.path.unlink(missing_ok=True)
        self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.count = 0
        self.beat()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def beat(self):
        self.count += 1
        os.pwrite(self.fd, b"%016x\n" % self.count, 0)

    def run(self):
        # Any failure ends the beat, which makes the controller fail closed.
        try:
            while not self.stopped.wait(BEAT_INTERVAL):
                self.beat()
        except OSError:
            pass

    def stop(self):
        self.stopped.set()
        if self.thread:
            self.thread.join()
            self.thread = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class Session:
    def __init__(self, root, exe, out, args, wine, controller, daemon):
        self.root = root
        self.bottle = root / "bottle"
        self.drive = self.bottle / "drive_c"
        self.out = out
        self.args = args
        self.exe = fixture.winpath(exe)
        self.wine = wine
        self.controller = fixture.winpath(controller)
        self.daemon = daemon
        self.pid = None
        self.window = None
        self.last_event = 0
        self.status = self.drive / "macnv-control/status.jsonl"
        self.stop = self.status.with_name("stop")
        self.abort = self.status.with_name("abort")
        self.beat = Heartbeat(self.status.with_name("heartbeat"))
        self.proc = None
        self.pad = self.status.with_name("pad.bin")
        self.wine_log = out / "wine.log"
        self.offset = 0
        self.log_size = -1
        self.ready = False
        self.adapter = sat if args.workload == "satisfactory" else bench_gravity

    def events(self):
        if not self.status.is_file():
            return
        with self.status.open("rb") as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                event = json.loads(line)
                if event["event"] == "error":
                    raise RuntimeError(event["message"])
                if event["event"] == "exit":
                    raise RuntimeError(f"game exited early: {event}")
                if event["event"] == "window":
                    self.window = event
                    self.last_event = time.monotonic()

    def tick(self):
        self.events()
        if self.proc.poll() is not None:
            raise RuntimeError(
                f"controller stopped ({self.proc.returncode}); inspect wine.log"
            )
        if not self.window or time.monotonic() - self.last_event > 3:
            return False
        w = self.window
        return (
            not w["minimized"]
            and w["display"] == self.args.display
            and (w["width"], w["height"]) == self.args.resolution
        )

    def scene(self):
        if not self.log.exists():
            return False
        size = self.log.stat().st_size
        if size != self.log_size:
            self.ready = self.adapter.ready(
                self.api, self.log.read_text(errors="replace")
            )
            self.log_size = size
        return self.ready

    def wait_ready(self):
        until = time.monotonic() + self.args.timeout
        stable = None
        previous = None
        while time.monotonic() < until:
            time.sleep(0.5)
            placed = self.tick()
            if not self.pid:
                self.pid = game_pid(self.exe)
            if not self.pid:
                continue
            focused = front_pid() == self.pid
            if not self.args.foreground and placed and focused:
                # Return focus only if our own child took it. Never send input.
                jxa(
                    f"if(front==={self.pid}) $.NSRunningApplication.runningApplicationWithProcessIdentifier({self.prior}).activateWithOptions(2)"
                )
            snap = telemetry.snapshot(self.pid)
            if not (
                placed
                and focused == self.args.foreground
                and self.scene()
                and snap
                and snap["pid"] == self.pid
                and (snap["width"], snap["height"]) == self.args.resolution
                and snap["frames_presented"] > 0
            ):
                stable = None
                continue
            if (
                previous
                and snap["generation"] == previous["generation"]
                and snap["frames_presented"] > previous["frames_presented"]
            ):
                if stable is None:
                    stable = time.monotonic()
                if time.monotonic() - stable >= self.args.warmup:
                    return
            else:
                stable = None
            previous = snap
        raise RuntimeError(
            f"timeout waiting for {self.api}: pid={self.pid}, scene={self.scene()}, window={self.window}"
        )

    def monitor(self):
        if not self.tick() or not self.scene():
            raise RuntimeError(
                "lost game window, display, resolution or benchmark scene"
            )
        if (front_pid() == self.pid) != self.args.foreground:
            raise RuntimeError("focus differs from requested mode")

    def measure(self, server):
        args = self.args
        views = {}
        previous = None
        for step in args.route:
            name = step["name"]
            folder = self.out / name
            folder.mkdir()
            motion = None
            if "ms" in step:
                moving = telemetry.WsiWindow(self.pid, telemetry.snapshot(self.pid))

                def sample_motion():
                    self.monitor()
                    moving.add(telemetry.snapshot(self.pid))

                motion = route.move(self.pad, step, sample_motion)
                motion["wsi"] = moving.result()
                (folder / "motion.json").write_text(
                    json.dumps(dict(motion, timestamps_ns=moving.ts))
                )
                time.sleep(1)
                self.monitor()
            view = None
            if self.adapter is sat or args.screenshot:
                image = folder / "scene.png"
                screenshot(self.pid, image)
                view = route.fingerprint(image)
                if not args.screenshot:
                    image.unlink()
                if previous and route.distance(previous, view) < 4:
                    raise RuntimeError(f"route did not change the view at {name}")
                previous = view
            data = telemetry.capture(
                args.prefix,
                folder / "capture",
                self.pid,
                server,
                self.daemon,
                args.daemon_log,
                args.duration,
                args.diagnostic,
                self.monitor,
            )
            if (data["width"], data["height"]) != args.resolution:
                raise RuntimeError("WSI resolution does not match requested size")
            if self.adapter is sat:
                end = folder / "end.png"
                screenshot(self.pid, end)
                data["view_drift"] = route.check_view(
                    view, route.fingerprint(end), name
                )
                if not args.screenshot:
                    end.unlink()
            data.update(motion=motion, view=view)
            views[name] = data
        if len({v["daemon_build_id"] for v in views.values()}) != 1:
            raise RuntimeError("daemon changed between views")
        return views

    def launch(self, api):
        self.api = api
        self.out.mkdir()
        if game_pid(self.exe):
            raise RuntimeError("benchmark game is already running")
        self.status.unlink(missing_ok=True)
        self.stop.unlink(missing_ok=True)
        self.abort.unlink(missing_ok=True)
        self.pad.unlink(missing_ok=True)
        self.pad.write_bytes(bytes(32))
        self.log = self.wine_log
        args = self.args
        cmd = [
            args.prefix / "bin/macnv",
            "gaming",
            "run",
            "--crossover",
            "--bottle",
            self.bottle,
            "--",
            self.controller,
            fixture.winpath(self.status.relative_to(self.drive)),
            fixture.winpath(self.stop.relative_to(self.drive)),
            fixture.winpath(self.abort.relative_to(self.drive)),
            fixture.winpath(self.beat.path.relative_to(self.drive)),
            str(args.display),
            str(controller_timeout(args)),
            "--",
            self.exe,
            *self.adapter.arguments(api, *args.resolution),
            *(getattr(args, "game_arg", None) or []),
        ]
        try:
            self.beat.start()
            if self.adapter is sat:
                self.log = fixture.restore(self.root, self.args)
                settings = self.drive / sat.SAVED / sat.SETTINGS
                restored_mtime = settings.stat().st_mtime_ns
            self.prior = front_pid()
            try:
                with self.wine_log.open("wb") as output:
                    self.proc = subprocess.Popen(
                        cmd,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        env=environment(self.wine, args),
                        start_new_session=True,
                    )
                self.wait_ready()
                self.monitor()
                server = server_pid(self.bottle)
                if not server:
                    raise RuntimeError("could not identify the private wineserver")
                if self.adapter is sat:
                    wine_log = self.wine_log.read_text(errors="replace")
                    if api == "vulkan":
                        if "driverName: NVK" not in self.log.read_text(
                            errors="replace"
                        ):
                            raise RuntimeError("Vulkan did not report NVK")
                    elif (
                        not bench_gravity.ready(api, wine_log)
                        or "Driver : NVK" not in wine_log
                    ):
                        raise RuntimeError(
                            f"missing translator or NVK evidence for {api}"
                        )
                views = self.measure(server)
                result = dict(
                    views=views,
                    window=self.window,
                    game_pid=self.pid,
                    daemon_build_id=views["start"]["daemon_build_id"],
                    host_foreground=front_pid() == self.pid,
                    wineserver_pid=server,
                )
            except (
                RuntimeError,
                OSError,
                ValueError,
                subprocess.SubprocessError,
                KeyboardInterrupt,
            ) as error:
                if self.proc is not None or isinstance(error, KeyboardInterrupt):
                    self.unwind(error)
                raise
            try:
                result.update(self.shutdown())
                result["nvk_mirror"] = mirror_stats(
                    self.wine_log.read_text(errors="replace")
                )
                if self.adapter is sat:
                    result["saved_render_scale"] = sat.saved_scale(
                        settings, args.render_scale, restored_mtime
                    )
                    # None means FSR was not detected, not that no upscaler ran.
                    result["upscaler"] = sat.upscaler(
                        self.log.read_text(errors="replace")
                    )
            except KeyboardInterrupt:
                self.cancel()
                raise
            return result
        finally:
            self.beat.stop()

    def unwind(self, error):
        try:
            if isinstance(error, KeyboardInterrupt):
                self.cancel()
            else:
                self.shutdown()
        except KeyboardInterrupt:
            # The only signal this process will take landed in cleanup.
            self.cancel()
            raise
        except (RuntimeError, OSError, subprocess.SubprocessError) as cleanup:
            raise RuntimeError(
                f"{str(error) or 'interrupted'}; cleanup: {cleanup}"
            ) from error

    def collect(self):
        if self.status.exists():
            shutil.copyfile(self.status, self.out / "window.jsonl")
        if self.log != self.wine_log and self.log.is_file():
            shutil.copyfile(self.log, self.out / "FactoryGame.log")

    def cancel(self):
        """Stop the controller, game and daemon client within the job grace.

        Uses the abort file, which the controller polls every 100 ms and which
        makes it terminate its own job. If the controller does not obey, the
        heartbeat is stopped so its watchdog kills the game as well. No process
        is selected by name or signalled except the controller wrapper's wait.
        """
        start = time.monotonic()
        deadline = start + CANCEL_BUDGET
        try:
            pid = self.pid or game_pid(self.exe)
        except RuntimeError:
            pid = None
        try:
            self.abort.touch()
        except OSError:
            self.beat.stop()
        proc = self.proc
        try:
            if proc is None:
                # Popen may have been interrupted after it forked.
                self.beat.stop()
                time.sleep(max(0, start + STALE_WAIT - time.monotonic()))
            else:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self.beat.stop()
                    proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise RuntimeError("controller survived cancellation") from None
        finally:
            self.collect()
        while True:
            try:
                alive = game_pid(self.exe)
            except RuntimeError:
                alive = True
            if not alive:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("game process survived cancellation")
            time.sleep(0.1)
        if pid:
            telemetry.check_released(
                self.daemon,
                self.args.daemon_log,
                pid,
                timeout=max(0.5, deadline - time.monotonic()),
            )

    def shutdown(self):
        offset = self.log.stat().st_size if self.log.exists() else 0
        self.stop.touch(exist_ok=True)
        try:
            rc = self.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            self.cancel()
            raise RuntimeError(
                "controller did not close in time and was terminated"
            ) from None
        finally:
            self.collect()
        if self.pid:
            telemetry.check_released(self.daemon, self.args.daemon_log, self.pid)
        if rc or not self.status.exists():
            raise RuntimeError(f"controller failed ({rc}); see {self.out}")
        last = json.loads(self.status.read_bytes().splitlines()[-1])
        if game_pid(self.exe):
            raise RuntimeError("game process survived controller exit")
        tail = ""
        if self.adapter is sat and self.log.is_file():
            with self.log.open("rb") as f:
                f.seek(offset)
                tail = f.read().decode("utf-8", "replace")
        return exit_status(last, tail)
