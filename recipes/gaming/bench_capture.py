#!/usr/bin/env python3
"""Autonomous graphics profiling capture for the gaming recipe.

Reads the native WSI Metal shared-memory frame counters of one game process,
samples macnv-stat and ps once per second, and pairs two SIGUSR1 daemon
diagnostics dumps around the window. Everything is validated before the
artifact directory is published; failures raise RuntimeError or OSError.
"""

import ctypes
import json
import mmap
import os
import re
import signal
import struct
import subprocess
import time
from pathlib import Path

SHM_MAGIC = 0x4D575349
SHM_VERSION = 1
SHM_RING = 1024
HDR_FMT = "<8I12Q"
HDR_SIZE = struct.calcsize(HDR_FMT)
TOTAL_SIZE = HDR_SIZE + SHM_RING * 8
MODE_NAMES = {0: "FIFO", 1: "MAILBOX", 2: "IMMEDIATE"}

DIAG_MARK = "[macnvd-vk] diagnostics:"
MIRROR_KEYS = ("diff", "whole", "drain", "other_busy", "overflow", "copied_mib")
MIRROR_RE = re.compile(
    r"mirror\(diff=(\d+) whole=(\d+) drain=(\d+) other_busy=(\d+) overflow=(\d+) "
    r"copied=(\d+) MiB\)"
)
SCAN_RE = re.compile(r"scan\(scanned_mib=.*?fblk=\d+\)\)|scan\(scanned_mib=[^)]*\)")
CLIENT_RE = re.compile(r"client owner=\d+ pid=(-?\d+)( \[retiring\])?: vms=(\d+)")
SLAB_RE = re.compile(r"slab #\d+ \(\w+ owner=\d+ pid=(-?\d+) retain_pid=(-?\d+)\)")
BUILD_RE = re.compile(r"\bbuild=(\S+)")

_libc = None


def _shm_open(name):
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        _libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
        _libc.shm_open.restype = ctypes.c_int
    return _libc.shm_open(name, os.O_RDONLY, 0)


def snapshot(pid):
    """Return a consistent WSI shm snapshot for pid, or None if unavailable."""
    try:
        fd = _shm_open(f"/macnv_wsi_{int(pid)}".encode("ascii"))
    except (OSError, AttributeError):
        return None
    if fd < 0:
        return None
    try:
        mm = mmap.mmap(fd, TOTAL_SIZE, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        os.close(fd)
        return None
    try:
        for _ in range(16):
            now_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            raw = mm[:TOTAL_SIZE]
            hdr = struct.unpack_from(HDR_FMT, raw, 0)
            magic, ver, spid, gen1, w, h, pmode, rsize = hdr[:8]
            fp1, fdrop, fto, dmiss, last_ns = hdr[8:13]
            if magic != SHM_MAGIC or ver != SHM_VERSION or (gen1 & 1):
                time.sleep(0.0005)
                continue
            hdr2 = struct.unpack_from(HDR_FMT, mm[:HDR_SIZE], 0)
            if gen1 == hdr2[3] and fp1 == hdr2[8]:
                return {
                    "mono_ns": now_ns,
                    "pid": spid,
                    "generation": gen1,
                    "width": w,
                    "height": h,
                    "present_mode": MODE_NAMES.get(pmode, f"UNKNOWN({pmode})"),
                    "ring_size": rsize,
                    "frames_presented": fp1,
                    "frames_dropped": fdrop,
                    "fence_timeouts": fto,
                    "drawable_misses": dmiss,
                    "last_present_ns": last_ns,
                    "ring": list(struct.unpack_from(f"<{SHM_RING}Q", raw, HDR_SIZE)),
                }
            time.sleep(0.0005)
        return None
    finally:
        mm.close()
        os.close(fd)


def _pct(sorted_vals, p):
    idx = min(
        len(sorted_vals) - 1, max(0, int(round(p / 100.0 * (len(sorted_vals) - 1))))
    )
    return round(sorted_vals[idx], 2)


class WsiWindow:
    """Accumulate ring timestamps across periodic snapshots of one process."""

    def __init__(self, pid, first):
        self.pid = pid
        self.first = self.prev = None
        self.ts = []
        self.add(first)

    def add(self, s):
        if s is None:
            raise RuntimeError("WSI shared memory unavailable during the window")
        if s["pid"] != self.pid:
            raise RuntimeError(
                f"WSI snapshot belongs to pid {s['pid']}, expected {self.pid}"
            )
        if s["ring_size"] != SHM_RING:
            raise RuntimeError(f"WSI ring size {s['ring_size']} unsupported")
        prev = self.prev
        if prev is None:
            self.first = self.prev = s
            if s["frames_presented"] > 0:
                t = s["ring"][(s["frames_presented"] - 1) % SHM_RING]
                if t <= 0:
                    raise RuntimeError("WSI ring has missing timestamps")
                self.ts.append(t)
            return
        first = self.first
        if s["generation"] != first["generation"]:
            raise RuntimeError(
                f"swapchain recreated during capture "
                f"(generation {first['generation']} -> {s['generation']})"
            )
        if (s["width"], s["height"]) != (first["width"], first["height"]):
            raise RuntimeError("swapchain size changed during capture")
        if s["present_mode"] != first["present_mode"]:
            raise RuntimeError("present mode changed during capture")
        for k in (
            "frames_presented",
            "frames_dropped",
            "fence_timeouts",
            "drawable_misses",
        ):
            if s[k] < prev[k]:
                raise RuntimeError(
                    f"WSI counter {k} went backwards (process restarted?)"
                )
        if s["mono_ns"] <= prev["mono_ns"]:
            raise RuntimeError("non-positive WSI interval")
        if s["frames_presented"] - prev["frames_presented"] > SHM_RING:
            raise RuntimeError("WSI timestamp ring lost frames between snapshots")
        for seq in range(prev["frames_presented"], s["frames_presented"]):
            t = s["ring"][seq % SHM_RING]
            if t <= 0:
                raise RuntimeError("WSI ring has missing timestamps")
            if self.ts and t < self.ts[-1]:
                raise RuntimeError("WSI ring timestamps are not monotonic (ring loss)")
            self.ts.append(t)
        self.prev = s

    def result(self):
        first, last, ts = self.first, self.prev, self.ts
        elapsed_s = (last["mono_ns"] - first["mono_ns"]) / 1e9
        if elapsed_s <= 0:
            raise RuntimeError("non-positive WSI window")
        df = last["frames_presented"] - first["frames_presented"]
        if df < 2 or len(ts) < 2:
            raise RuntimeError(f"too few frames presented in window ({df})")
        ordered = sorted((b - a) / 1e6 for a, b in zip(ts, ts[1:]))
        span = (ts[-1] - ts[0]) / 1e9
        return {
            "pid": last["pid"],
            "width": last["width"],
            "height": last["height"],
            "present_mode": last["present_mode"],
            "generation": last["generation"],
            "elapsed_s": round(elapsed_s, 3),
            "frames_presented": df,
            "frames_dropped": last["frames_dropped"] - first["frames_dropped"],
            "fence_timeouts": last["fence_timeouts"] - first["fence_timeouts"],
            "drawable_misses": last["drawable_misses"] - first["drawable_misses"],
            "fps": round(df / elapsed_s, 2),
            "fps_ts_span": round((len(ts) - 1) / span, 2) if span > 0 else None,
            "frametime_ms": {
                "samples": len(ordered),
                "min": round(ordered[0], 2),
                "p50": _pct(ordered, 50),
                "p95": _pct(ordered, 95),
                "p99": _pct(ordered, 99),
                "max": round(ordered[-1], 2),
            },
        }


def parse_diag(text):
    """Parse the last daemon diagnostics block in text."""
    if text.count(DIAG_MARK) > 1:
        raise RuntimeError(
            "multiple daemon diagnostics blocks; refusing ambiguous capture"
        )
    idx = text.rfind(DIAG_MARK)
    if idx < 0:
        raise RuntimeError("daemon diagnostics block missing from log")
    block = text[idx:]
    head = block.split("\n", 1)[0]
    m = MIRROR_RE.search(head)
    build = BUILD_RE.search(head)
    if not m or not build:
        raise RuntimeError("daemon diagnostics line is incomplete")
    scan = None
    sm = SCAN_RE.search(head)
    if sm:
        scan = {}
        for k, v in re.findall(r"(\w+)=(\d+)", sm.group(0)):
            scan[k] = int(v)
    return {
        "mirror": dict(zip(MIRROR_KEYS, (int(x) for x in m.groups()))),
        "scan": scan,
        "build": build.group(1),
        "clients": [(int(p), bool(r), int(v)) for p, r, v in CLIENT_RE.findall(block)],
        "slab_pids": [(int(p), int(r)) for p, r in SLAB_RE.findall(text)],
    }


def _diff(before, after, what, skip=()):
    out = {}
    for k, b in before.items():
        if k in skip:
            continue
        d = after[k] - b
        if d < 0:
            raise RuntimeError(f"{what} counter {k} went backwards (daemon restarted?)")
        out[k] = d
    return out


def _check_daemon(daemon_pid):
    r = subprocess.run(
        ["/bin/ps", "-ww", "-p", str(int(daemon_pid)), "-o", "comm="],
        capture_output=True,
        text=True,
        check=False,
    )
    if os.path.basename(r.stdout.strip()) != "macnvd":
        raise RuntimeError(f"pid {daemon_pid} is not a macnvd process")


def _request_diag(daemon_pid, log, tick=None, timeout=5.0):
    """Signal the validated daemon and return the diagnostics text appended to log."""
    _check_daemon(daemon_pid)
    offset = Path(log).stat().st_size
    os.kill(int(daemon_pid), signal.SIGUSR1)
    deadline = time.monotonic() + timeout
    last = -1
    while time.monotonic() < deadline:
        if tick:
            tick()
        time.sleep(0.1)
        with open(log, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size < offset:
                raise RuntimeError("daemon log was truncated")
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
        # complete once the line carrying build= is present and the dump stopped growing
        idx = text.rfind(DIAG_MARK)
        if idx >= 0 and BUILD_RE.search(text[idx:].split("\n", 1)[0]) and size == last:
            return text
        last = size
    raise RuntimeError("timed out waiting for daemon diagnostics")


def check_released(daemon_pid, log, pid, timeout=10.0):
    """Return None once the daemon reports no active/retiring/retained client for pid."""
    deadline = time.monotonic() + timeout
    why = "no diagnostics"
    while True:
        try:
            diag = parse_diag(_request_diag(daemon_pid, log, timeout=3.0))
            held = [c for c in diag["clients"] if c[0] == pid]
            held_slab = [s for s in diag["slab_pids"] if pid in s]
            if not held and not held_slab:
                return None
            why = f"{len(held)} client(s), {len(held_slab)} slab(s)"
        except RuntimeError as e:
            if "not a macnvd" in str(e):
                raise
            why = str(e)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"pid {pid} still held by daemon after wait: {why}")
        time.sleep(0.5)


def _active_client(diag, pid, tag):
    if not any(p == pid and not ret and vms >= 1 for p, ret, vms in diag["clients"]):
        raise RuntimeError(
            f"daemon has no active client for pid {pid} {tag} the window"
        )


def _ps_rows(pids):
    r = subprocess.run(
        [
            "/bin/ps",
            "-ww",
            "-p",
            ",".join(str(p) for p in pids),
            "-o",
            "pid=,pcpu=,rss=",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    rows = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3:
            rows[int(parts[0])] = (float(parts[1]), int(parts[2]))
    return rows, r.stdout


def _stat_tick(prefix):
    r = subprocess.run(
        [str(Path(prefix) / "bin" / "macnv-stat"), "--json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"macnv-stat failed ({r.returncode}): {r.stderr.strip()[:200]}"
        )
    try:
        doc = json.loads(r.stdout)
    except ValueError as e:
        raise RuntimeError(f"macnv-stat emitted invalid JSON: {e}")
    vendor = doc.get("pci_vendor_id")
    if not isinstance(vendor, str) or vendor.lower() != "0x10de":
        raise RuntimeError(f"macnv-stat reports non-NVIDIA vendor id {vendor!r}")
    busy = doc.get("gpu_busy_pct")
    if isinstance(busy, bool) or not isinstance(busy, (int, float)):
        raise RuntimeError("macnv-stat reports no GPU utilization")
    return doc


def _summ(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    return {"min": min(vals), "max": max(vals), "avg": round(sum(vals) / len(vals), 2)}


def _start_sample(pid, duration, path):
    return subprocess.Popen(
        ["/usr/bin/sample", str(pid), str(duration), "1", "-file", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def capture(prefix, out, pid, server_pid, daemon_pid, log, duration, diagnostic, tick):
    pid, daemon_pid = int(pid), int(daemon_pid)
    duration = int(duration)
    out = Path(out)
    if duration < 1:
        raise RuntimeError("duration must be at least 1 second")
    if out.exists():
        raise RuntimeError(f"capture output already exists: {out}")
    work = out.with_name(out.name + ".partial")
    if work.exists():
        raise RuntimeError(f"capture work directory already exists: {work}")
    work.mkdir(parents=True)
    procs = []
    try:
        result = _run_capture(
            Path(prefix),
            work,
            pid,
            server_pid,
            daemon_pid,
            log,
            duration,
            diagnostic,
            tick,
            procs,
        )
        os.rename(work, out)
        return result
    except BaseException:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        raise


def _run_capture(
    prefix, work, pid, server_pid, daemon_pid, log, duration, diagnostic, tick, procs
):
    tick()
    text_before = _request_diag(daemon_pid, log, tick)
    diag_b = parse_diag(text_before)
    _active_client(diag_b, pid, "before")
    window = WsiWindow(pid, snapshot(pid))

    samples = []
    if diagnostic:
        samples.append((daemon_pid, work / "sample_daemon.txt"))
        if server_pid:
            samples.append((int(server_pid), work / "sample_server.txt"))
        for spid, path in samples:
            procs.append(_start_sample(spid, duration, path))

    watch = [pid, daemon_pid] + ([int(server_pid)] if server_pid else [])
    stats, cpu = [], {p: [] for p in watch}
    t0 = time.monotonic()
    with open(work / "macnv_stat.jsonl", "w") as sf, open(work / "ps.txt", "w") as pf:
        for i in range(duration):
            tick()
            doc = _stat_tick(prefix)
            rows, raw = _ps_rows(watch)
            for p in (pid, daemon_pid):
                if p not in rows:
                    raise RuntimeError(f"pid {p} exited during capture")
            if server_pid and int(server_pid) not in rows:
                raise RuntimeError(f"server pid {server_pid} exited during capture")
            for p, (c, _rss) in rows.items():
                cpu[p].append(c)
            sf.write(json.dumps(doc, sort_keys=True) + "\n")
            pf.write(f"=== t={i + 1}s ===\n{raw}")
            stats.append(doc)
            deadline = t0 + i + 1
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                time.sleep(min(left, 0.5))
                tick()
                window.add(snapshot(pid))

    window.add(snapshot(pid))
    wsi, ts = window.result(), window.ts
    text_after = _request_diag(daemon_pid, log, tick)
    diag_a = parse_diag(text_after)
    _active_client(diag_a, pid, "after")
    if diag_b["build"] != diag_a["build"]:
        raise RuntimeError(
            f"daemon build changed during capture: {diag_b['build']} -> {diag_a['build']}"
        )
    versions = {d.get("daemon_version") for d in stats}
    if len(versions) != 1:
        raise RuntimeError(
            f"macnv-stat daemon version changed during capture: {sorted(map(str, versions))}"
        )

    mirror = _diff(diag_b["mirror"], diag_a["mirror"], "mirror")
    scan = None
    if diag_b["scan"] is not None and diag_a["scan"] is not None:
        scan = _diff(diag_b["scan"], diag_a["scan"], "scan", skip=("max_us", "avg_us"))
        scan["max_us_alltime"] = diag_a["scan"].get("max_us")
    elif (diag_b["scan"] is None) != (diag_a["scan"] is None):
        raise RuntimeError("scan counters present in only one diagnostics dump")

    for spid, path in samples:
        proc = procs[[s[0] for s in samples].index(spid)]
        try:
            rc = proc.wait(timeout=duration + 30)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"sample of pid {spid} did not finish")
        if rc != 0 or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"sample of pid {spid} failed (rc={rc})")

    (work / "macnvd_diag.txt").write_text(text_before + text_after)
    with open(work / "wsi_intervals.json", "w") as f:
        json.dump(
            {
                "timestamps_ns": ts,
                "intervals_ms": [round((b - a) / 1e6, 4) for a, b in zip(ts, ts[1:])],
            },
            f,
        )

    def strip(s):
        return {k: v for k, v in s.items() if k != "ring"}

    (work / "wsi_stats.json").write_text(
        json.dumps(
            {"delta": wsi, "before": strip(window.first), "after": strip(window.prev)},
            indent=2,
        )
        + "\n"
    )

    result = dict(wsi)
    result.update(
        {
            "daemon_build_id": diag_a["build"],
            "daemon_pid": daemon_pid,
            "game_pid": pid,
            "duration_s": duration,
            "ps_cpu_avg": {
                str(p): round(sum(v) / len(v), 1) for p, v in cpu.items() if v
            },
            "macnv_stat": {
                "gpu_busy_pct": _summ([d.get("gpu_busy_pct") for d in stats]),
                "mem_busy_pct": _summ([d.get("mem_busy_pct") for d in stats]),
                "gpu_power_w": _summ([d.get("gpu_power_w") for d in stats]),
                "graphics_mhz": _summ([d.get("graphics_mhz") for d in stats]),
            },
            "mirror_delta": mirror,
            "scan_delta": scan,
            "sampled": [s[0] for s in samples],
        }
    )
    (work / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
