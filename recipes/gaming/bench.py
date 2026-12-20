"""Run isolated, repeatable Windows graphics workloads under CrossOver Preview."""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import signal
from statistics import median, pstdev
import subprocess
import sys
import time
import uuid

import bench_fixture as fixture
import bench_route as route
import bench_session as session


def options():
    p = argparse.ArgumentParser(prog="macnv gaming bench", description=__doc__)
    p.add_argument(
        "action", choices=["prepare", "run", "compare"], default="run", nargs="?"
    )
    p.add_argument("--prefix", type=Path, required=True, help=argparse.SUPPRESS)
    p.add_argument(
        "--workload", choices=["satisfactory", "gravitymark"], default="satisfactory"
    )
    p.add_argument(
        "--scene", help="private fixture name; default: factory-fixed or gravitymark"
    )
    p.add_argument(
        "--source-bottle",
        help="prepare: source CrossOver bottle name or absolute path (read-only)",
    )
    p.add_argument("--save", help="prepare: exact save name without .sav")
    p.add_argument(
        "--exe", type=Path, help="prepare: installed Windows GravityMark.exe"
    )
    p.add_argument("--apis", default="dx12,dx11,vulkan")
    p.add_argument(
        "--route", help="factory, still, or JSON file with gamepad waypoints"
    )
    p.add_argument(
        "--display", type=int, default=2, help="Windows display number (default: 2)"
    )
    p.add_argument("--resolution", default="1280x800")
    p.add_argument(
        "--render-scale", type=int, default=100, help="Satisfactory screen percentage"
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=30,
        help="stable presentation seconds after world load",
    )
    p.add_argument(
        "--duration", type=int, default=10, help="measurement seconds at each viewpoint"
    )
    p.add_argument(
        "--timeout", type=int, default=180, help="startup deadline including warmup"
    )
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--variant", choices=["default", "no-descriptor-buffer"], default="default"
    )
    p.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set a game environment variable (NVK_, VKD3D_, DXVK_ or MESA_ only); "
        "repeatable and recorded in the report",
    )
    p.add_argument(
        "--game-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="append a game argument, written as --game-arg=-flag; repeatable and "
        "recorded in the report",
    )
    p.add_argument(
        "--diagnostic", action="store_true", help="sample daemon and wineserver stacks"
    )
    p.add_argument(
        "--screenshot",
        action="store_true",
        help="keep game-window screenshots for each viewpoint",
    )
    p.add_argument(
        "--foreground",
        action="store_true",
        help="require foreground instead of background focus",
    )
    p.add_argument(
        "--daemon-log", type=Path, default=Path.home() / "Library/Logs/macnv/macnvd.log"
    )
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the requested matrix without touching the bottle or GPU (no effect on compare)",
    )
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    args.scene = args.scene or (
        "factory-fixed" if args.workload == "satisfactory" else "gravitymark"
    )
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", args.scene):
        p.error("invalid scene name")
    if not re.fullmatch(r"[1-9]\d{1,4}x[1-9]\d{1,4}", args.resolution):
        p.error("expected WIDTHxHEIGHT, for example 1280x800")
    args.resolution = tuple(map(int, args.resolution.split("x")))
    args.apis = args.apis.split(",")
    if set(args.apis) - {"dx11", "dx12", "vulkan"} or len(set(args.apis)) != len(
        args.apis
    ):
        p.error("specify distinct APIs from dx11,dx12,vulkan")
    if not (
        1 <= args.display <= 64
        and 1 <= args.render_scale <= 200
        and 1 <= args.repeat <= 100
        and 1 <= args.duration <= 3600
        and 0 <= args.warmup < args.timeout <= 3600
    ):
        p.error("invalid display, render scale, repeat count or timing settings")
    if args.action != "prepare" and (args.source_bottle or args.save or args.exe):
        p.error("use prepare to import a workload")
    if args.workload == "gravitymark" and args.render_scale != 100:
        p.error("render scale is only supported by Satisfactory")
    if args.action == "compare" and not (args.baseline and args.candidate):
        p.error("compare requires --baseline and --candidate")
    try:
        args.env = session.parse_env(args.env)
        args.game_arg = session.check_game_args(args.game_arg)
    except ValueError as error:
        p.error(str(error))
    try:
        args.route = route.load(
            args.route or ("factory" if args.workload == "satisfactory" else "still")
        )
    except (OSError, ValueError) as error:
        p.error(str(error))
    if args.workload != "satisfactory" and len(args.route) > 1:
        p.error("gamepad routes require Satisfactory")
    return args


def summary(report):
    runs = report["runs"]
    if (
        not report["measurements_ok"]
        or not runs
        or not all(r["measurements_ok"] for r in runs)
        or [r["api"] for r in runs] != report["expected"]
    ):
        raise RuntimeError("incomplete or failed matrix")
    if len({r["daemon_build_id"] for r in runs}) != 1:
        raise RuntimeError("daemon build changed within matrix")
    result = {}
    for api in sorted({r["api"] for r in runs}):
        group = [r for r in runs if r["api"] == api]
        result[api] = {}
        for step in report["scenario"]["route"]:
            name = step["name"]
            views = [r["views"][name] for r in group]
            rates = [v["fps"] for v in views]
            if min(rates) <= 0 or len({v["present_mode"] for v in views}) != 1:
                raise RuntimeError("invalid FPS or inconsistent presentation mode")
            if report["scenario"]["workload"] == "satisfactory":
                for view in views:
                    route.check_view(
                        runs[0]["views"][name]["view"], view["view"], f"{api}/{name}"
                    )
            result[api][name] = {
                "runs": len(group),
                "fps": median(rates),
                "fps_stddev": round(pstdev(rates), 3),
                "p95_ms": median(v["frametime_ms"]["p95"] for v in views),
            }
            if "ms" in step:
                result[api][name]["approach_fps"] = median(
                    v["motion"]["wsi"]["fps"] for v in views
                )
    return result


def load_report(path):
    return json.loads((path / "report.json").read_text())


def compare(a, b):
    if a["scenario"] != b["scenario"]:
        raise RuntimeError("incompatible scenes, inputs or measurement settings")
    before, after = summary(a), summary(b)
    if before.keys() != after.keys():
        raise RuntimeError("API sets differ")
    results = {}
    for api, group in before.items():
        results[api] = {}
        first, second = (next(r for r in m["runs"] if r["api"] == api) for m in (a, b))
        for name, old in group.items():
            v1, v2 = first["views"][name], second["views"][name]
            if v1["present_mode"] != v2["present_mode"]:
                raise RuntimeError("presentation modes differ")
            if a["scenario"]["workload"] == "satisfactory":
                route.check_view(v1["view"], v2["view"], f"{api}/{name}")
            new = after[api][name]
            results[api][name] = {
                "baseline": old,
                "candidate": new,
                "fps_change_pct": round(100 * (new["fps"] / old["fps"] - 1), 2),
            }
    return results


def daemon_pid(args):
    status = json.loads(
        subprocess.check_output([args.prefix / "bin/macnv-stat", "--json"], timeout=10)
    )
    if status["pci_vendor_id"] != "0x10de":
        raise RuntimeError("expected an NVIDIA daemon")
    pids = subprocess.check_output(
        ["/usr/bin/pgrep", "-x", "macnvd"], text=True
    ).split()
    if len(pids) != 1:
        raise RuntimeError("expected one running macnvd")
    pid = int(pids[0])
    files = subprocess.check_output(
        ["/usr/sbin/lsof", "-nP", "-a", "-p", str(pid), "-U", "-Fn"], text=True
    )
    sock = Path(os.environ.get("MACNV_SOCKET", "/tmp/macnvd.sock")).resolve()
    if not any(
        Path(p[1:]).resolve() == sock for p in files.splitlines() if p.startswith("n/")
    ):
        raise RuntimeError("macnvd does not own the target socket")
    args.daemon_log.stat()
    return pid, status["pci_device_id"]


def run_matrix(root, args, wine):
    loader = fixture.loader_path(args.prefix)
    manifest = fixture.validate_fixture(root, args.workload)
    daemon, gpu = daemon_pid(args)
    drive = root / "bottle/drive_c"
    pad = args.workload == "satisfactory"
    if session.game_pid(fixture.winpath(manifest["exe"])):
        raise RuntimeError("benchmark game is already running")
    # A private wineserver lingers briefly after a clean exit; wait for it.
    for _ in range(20):
        if not session.server_pid(root / "bottle"):
            break
        time.sleep(0.5)
    else:
        raise RuntimeError("benchmark bottle still has a running wineserver")
    plugin = drive / Path(manifest["exe"]).parent / "xinput1_4.dll"
    if pad:
        fixture.clear_stale_pad(drive, manifest["exe"])
    controller = session.compile_controller(drive, pad)
    started = datetime.datetime.now(datetime.timezone.utc)
    result = (
        fixture.BASE
        / "results"
        / (started.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    )
    result.mkdir(parents=True)
    scenario = {
        k: getattr(args, k)
        for k in (
            "scene",
            "workload",
            "resolution",
            "render_scale",
            "warmup",
            "duration",
            "display",
            "foreground",
            "diagnostic",
            "route",
        )
    }
    scenario.update(gpu=gpu, seeds=manifest["seeds"], exe_sha256=manifest["exe_sha256"])
    if pad:
        scenario["scale_control"] = "scalability-and-saved-setting"
    binaries = [
        "lib/libvulkan_nouveau.dylib",
        "lib/libmacnv_wsi_metal.dylib",
        "apps/gaming/dxvk/x64/d3d11.dll",
        "apps/gaming/dxvk/x64/dxgi.dll",
        "apps/gaming/vkd3d-proton/x64/d3d12core.dll",
    ]
    report = {
        "ok": False,
        "measurements_ok": False,
        "expected": args.apis * args.repeat,
        "exit_failures": [],
        "started": started.isoformat(),
        "directory": str(result),
        "scenario": scenario,
        "variant": args.variant,
        "overrides": {"env": args.env, "game_args": args.game_arg},
        "runs": [],
        "job": os.getenv("MACNV_GPU_JOB_ID"),
        "runtime_sha256": {
            path: fixture.digest(args.prefix / path) for path in binaries
        }
        | {"apps/gaming/lib/libvulkan.1.dylib": fixture.digest(loader)},
        "preview": str(wine),
        "environment": session.environment(wine, args)["CX_ENV"],
    }
    print(f"Benchmark: {result}", file=sys.stderr, flush=True)
    linked = False
    try:
        if pad:
            # Exclusive create: never replace a game's own XInput implementation.
            os.link(drive / "macnv-control/pad.dll", plugin)
            linked = True
        for i in range(args.repeat):
            for api in args.apis:
                label = f"{i + 1:02d}-{api}"
                print(f"{label}: launching", file=sys.stderr, flush=True)
                row = {"api": api, "measurements_ok": False, "artifacts": label}
                report["runs"].append(row)
                game = session.Session(
                    root,
                    manifest["exe"],
                    result / label,
                    args,
                    wine,
                    controller,
                    daemon,
                )
                row.update(game.launch(api))
                row["measurements_ok"] = True
                if not row["clean_exit"]:
                    error = f"{label}: process failed after engine shutdown ({row['exit_code']:#x}); GPU released"
                    report["exit_failures"].append(error)
                    print(error, file=sys.stderr, flush=True)
                rates = ", ".join(
                    f"{n} {v['fps']} FPS" for n, v in row["views"].items()
                )
                print(f"{label}: {rates}; released", file=sys.stderr, flush=True)
        report["summary"] = summary(dict(report, measurements_ok=True))
        report["measurements_ok"] = True
        report["ok"] = not report["exit_failures"]
    except (
        RuntimeError,
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyboardInterrupt,
    ) as err:
        report["error"] = str(err) or "interrupted"
        print(f"benchmark failed: {report['error']}", file=sys.stderr)
    finally:
        if linked:
            plugin.unlink(missing_ok=True)
        partial = result / "report.partial"
        partial.write_text(json.dumps(report, indent=2) + "\n")
        partial.rename(result / "report.json")
    return report


def main(args):
    if args.action == "compare":
        base, candidate = (
            p if p.is_dir() else fixture.BASE / "results" / p
            for p in (args.baseline, args.candidate)
        )
        reports = load_report(base), load_report(candidate)
        comparison = compare(*reports)
        failures = dict(
            zip(("baseline", "candidate"), (r["exit_failures"] for r in reports))
        )
        return {
            "ok": not any(failures.values()),
            "measurements_ok": True,
            "exit_failures": failures,
            "configurations": {
                name: {
                    "variant": r.get("variant", "default"),
                    "overrides": r.get("overrides", {"env": {}, "game_args": []}),
                }
                for name, r in zip(("baseline", "candidate"), reports)
            },
            "comparison": comparison,
        }
    root = fixture.BASE / "fixtures" / args.scene
    wine = Path(os.environ.get("MACNV_CROSSOVER_WINE", fixture.PREVIEW))
    if args.dry_run:
        return {
            "ok": True,
            "action": args.action,
            "fixture": str(root),
            "wine": str(wine),
            "runs": args.apis * args.repeat,
            "route": args.route,
            "resolution": args.resolution,
            "display": args.display,
            "variant": args.variant,
            "overrides": {"env": args.env, "game_args": args.game_arg},
            "environment": session.environment(wine, args)["CX_ENV"],
        }
    os.umask(0o077)
    if not wine.is_file():
        raise RuntimeError("CrossOver Preview is required; set MACNV_CROSSOVER_WINE")
    if args.action == "prepare":
        return {
            "ok": True,
            "directory": str(root),
            "fixture": fixture.prepare(root, args, wine),
        }
    if not root.is_dir():
        raise RuntimeError(f"run macnv gaming bench prepare first; no fixture: {root}")
    if not os.getenv("MACNV_GPU_JOB_ID"):
        cli = args.prefix / "bin/macnv"
        os.execv(
            cli,
            [
                str(cli),
                "gpu",
                "run",
                "--device",
                "nv",
                "--label",
                "gaming-bench",
                "--",
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ],
        )
    if "cuda" not in os.getenv("MACNV_GPU_DEVICES", "").split(","):
        raise RuntimeError("the enclosing job did not reserve the NVIDIA GPU")
    with (fixture.BASE / "bench.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_matrix(root, args, wine)


STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT)


def interrupted(signum, frame):
    # Cleanup must finish inside the job's cancellation grace: ignore repeats.
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    raise KeyboardInterrupt


if __name__ == "__main__":
    for sig in STOP_SIGNALS:
        signal.signal(sig, interrupted)
    args = options()
    try:
        report = main(args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        report = {"ok": False, "error": str(exc) or "interrupted"}
    print(json.dumps(report, indent=None if args.json else 2))
    sys.exit(0 if report["ok"] else 3 if report.get("measurements_ok") else 1)
