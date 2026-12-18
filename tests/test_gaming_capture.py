import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "bench_capture", HERE.parent / "recipes" / "gaming" / "bench_capture.py"
)
bc = importlib.util.module_from_spec(spec)
sys.modules["bench_capture"] = bc
spec.loader.exec_module(bc)

PID = 4242


def snap(frames=100, gen=2, t0=10_000_000_000, step=16_000_000, mono=0, **kw):
    ring = [0] * bc.SHM_RING
    for seq in range(frames):
        ring[seq % bc.SHM_RING] = t0 + seq * step
    s = {
        "mono_ns": mono,
        "pid": PID,
        "generation": gen,
        "width": 1920,
        "height": 1080,
        "present_mode": "FIFO",
        "ring_size": bc.SHM_RING,
        "frames_presented": frames,
        "frames_dropped": 0,
        "fence_timeouts": 0,
        "drawable_misses": 0,
        "last_present_ns": 0,
        "ring": ring,
    }
    s.update(kw)
    return s


def diag(
    diff=10,
    whole=1,
    scanned=100,
    build="abc1234",
    client=f"pid={PID}",
    retiring="",
    extra="",
):
    return (
        f"[macnvd-vk] diagnostics: connected=1 retiring=0 exports=0 "
        f"mirror(diff={diff} whole={whole} drain=0 other_busy=0 overflow=0 copied=5 MiB) "
        f"scan(scanned_mib={scanned} dirty_mib=3 zero_dirty=0 ranged=1 full_vm=0 range_ovf=0 "
        f"scan_ms=7 avg_us=5 max_us=40 drain_ranged=0 drain_whole=0 dblk(self=0 sib=0 wait=0) "
        f"wr(execs=2 ep_skip=0 fblk=0)) pool(n=1) build={build}\n"
        f"[macnvd-vk]   client owner=1 {client}{retiring}: vms=1 chans=2 gart=0\n{extra}"
    )


class ParseTests(unittest.TestCase):
    def test_parse_fields(self):
        d = bc.parse_diag(
            "noise\n"
            + diag(
                extra="[macnv]   slab #1 (bound owner=1 pid=4242 retain_pid=-1): used=0\n"
            )
        )
        self.assertEqual(d["build"], "abc1234")
        self.assertEqual(d["mirror"]["copied_mib"], 5)
        self.assertEqual(d["scan"]["scanned_mib"], 100)
        self.assertEqual(
            d["scan"]["wr_execs" if "wr_execs" in d["scan"] else "execs"], 2
        )
        self.assertEqual(d["clients"], [(PID, False, 1)])
        self.assertEqual(d["slab_pids"], [(PID, -1)])

    def test_retiring_client_flagged(self):
        d = bc.parse_diag(diag(retiring=" [retiring]"))
        self.assertEqual(d["clients"], [(PID, True, 1)])

    def test_missing_or_incomplete(self):
        with self.assertRaises(RuntimeError):
            bc.parse_diag("nothing here\n")
        with self.assertRaises(RuntimeError):
            bc.parse_diag("[macnvd-vk] diagnostics: connected=1\n")

    def test_multiple_blocks_refused(self):
        with self.assertRaises(RuntimeError):
            bc.parse_diag(diag() + diag())

    def test_avg_us_gauge_not_diffed(self):
        d1, d2 = bc.parse_diag(diag()), bc.parse_diag(diag())
        d2["scan"]["avg_us"] = 1
        out = bc._diff(d1["scan"], d2["scan"], "scan", skip=("max_us", "avg_us"))
        self.assertNotIn("avg_us", out)

    def test_negative_delta_rejected(self):
        with self.assertRaises(RuntimeError):
            bc._diff({"diff": 5}, {"diff": 4}, "mirror")


def window(*snaps):
    w = bc.WsiWindow(PID, snaps[0])
    for s in snaps[1:]:
        w.add(s)
    return w


class WsiTests(unittest.TestCase):
    def test_normal(self):
        w = window(snap(100, mono=0), snap(160, mono=10**9))
        r = w.result()
        self.assertEqual(r["frames_presented"], 60)
        self.assertEqual(r["fps"], 60.0)
        self.assertEqual(len(w.ts), 61)  # prior timestamp included
        self.assertEqual(r["frametime_ms"]["p50"], 16.0)
        self.assertEqual(r["frametime_ms"]["samples"], 60)

    def test_more_than_two_ring_wraps(self):
        total = 2 * bc.SHM_RING + 700
        step = 500
        snaps = [snap(0, mono=0)]
        for n in range(step, total + 1, step):
            snaps.append(snap(n, mono=n * 1_000_000))
        snaps.append(snap(total, mono=(total + 1) * 1_000_000))
        w = window(*snaps)
        r = w.result()
        self.assertEqual(r["frames_presented"], total)
        self.assertEqual(r["frametime_ms"]["samples"], total - 1)
        self.assertEqual(r["frametime_ms"]["max"], 16.0)
        self.assertEqual(len(w.ts), total)

    def test_gap_larger_than_ring_fails(self):
        with self.assertRaises(RuntimeError):
            window(snap(0, mono=0), snap(bc.SHM_RING + 1, mono=10**9))

    def test_gap_exactly_ring_ok(self):
        w = window(snap(0, mono=0), snap(bc.SHM_RING, mono=10**9))
        self.assertEqual(len(w.ts), bc.SHM_RING)

    def test_rejections(self):
        b = snap(100, mono=0)
        cases = {
            "gen": snap(160, gen=4, mono=10**9),
            "size": snap(160, width=1280, mono=10**9),
            "mode": snap(160, present_mode="IMMEDIATE", mono=10**9),
            "pid": snap(160, pid=7, mono=10**9),
            "backwards": snap(160, frames_dropped=-1, mono=10**9),
            "time": snap(160, mono=0),
            "missing": None,
        }
        for name, a in cases.items():
            with self.subTest(name), self.assertRaises(RuntimeError):
                window(b, a)
        with self.assertRaises(RuntimeError):
            bc.WsiWindow(PID, None)

    def test_too_few_frames(self):
        with self.assertRaises(RuntimeError):
            window(snap(100, mono=0), snap(101, mono=10**9)).result()

    def test_nonmonotonic_ring(self):
        a = snap(160, mono=10**9)
        a["ring"][120] = 1
        with self.assertRaises(RuntimeError):
            window(snap(100), a)

    def test_snapshot_unavailable(self):
        with mock.patch.object(bc, "_shm_open", return_value=-1):
            self.assertIsNone(bc.snapshot(PID))


class DaemonTests(unittest.TestCase):
    def test_signal_requires_macnvd(self):
        fake = subprocess.CompletedProcess([], 0, stdout="/bin/bash\n")
        with (
            mock.patch.object(bc.subprocess, "run", return_value=fake),
            mock.patch.object(bc.os, "kill") as kill,
        ):
            with self.assertRaises(RuntimeError):
                bc._request_diag(99, "/nonexistent")
            kill.assert_not_called()

    def test_release_waits_then_succeeds(self):
        texts = [diag(), diag(), diag(client="pid=1")]
        with (
            mock.patch.object(bc, "_request_diag", side_effect=texts),
            mock.patch.object(bc.time, "sleep"),
        ):
            self.assertIsNone(bc.check_released(1, "log", PID, timeout=60))

    def test_release_slab_retention_blocks(self):
        held = diag(
            client="pid=1",
            extra="[macnv]   slab #1 (retained owner=2 pid=-1 retain_pid=4242): x\n",
        )
        with (
            mock.patch.object(bc, "_request_diag", return_value=held),
            mock.patch.object(bc.time, "sleep"),
            mock.patch.object(bc.time, "monotonic", side_effect=[0, 0, 100]),
        ):
            with self.assertRaises(RuntimeError):
                bc.check_released(1, "log", PID, timeout=5)

    def test_release_bad_identity_not_retried(self):
        with mock.patch.object(
            bc,
            "_request_diag",
            side_effect=RuntimeError("pid 1 is not a macnvd process"),
        ):
            with self.assertRaises(RuntimeError):
                bc.check_released(1, "log", PID, timeout=60)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "cap"
        self.dumps = [diag(diff=10), diag(diff=40, scanned=250)]
        self.first = snap(100, mono=0)
        self.later = snap(160, mono=10**9)
        self.ticks = 0
        self.stat = {
            "daemon_version": "1",
            "pci_vendor_id": "0x10de",
            "gpu_busy_pct": 50,
        }

    def run_capture(self, **over):
        def tick():
            self.ticks += 1

        calls = [0]
        first = over.get("first", self.first)
        later = over.get("later", self.later)

        def fake_snapshot(_pid):
            calls[0] += 1
            if calls[0] == 1:
                return first
            if later is None:
                return None
            return dict(later, mono_ns=later["mono_ns"] + calls[0])

        rows = ({PID: (10.0, 1), 7: (2.0, 1)}, "raw\n")
        with (
            mock.patch.object(
                bc, "_request_diag", side_effect=over.get("dumps", self.dumps)
            ),
            mock.patch.object(bc, "snapshot", side_effect=fake_snapshot),
            mock.patch.object(
                bc.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps(over.get("stat", self.stat)), stderr=""
                ),
            ),
            mock.patch.object(bc, "_ps_rows", return_value=over.get("rows", rows)),
        ):
            return bc.capture(
                self.tmp.name, self.out, PID, None, 7, "log", 1, False, tick
            )

    def test_publishes_complete_artifacts(self):
        r = self.run_capture()
        self.assertEqual(r["daemon_build_id"], "abc1234")
        self.assertEqual(r["frametime_ms"]["p95"], 16.0)
        self.assertEqual(r["mirror_delta"]["diff"], 30)
        self.assertNotIn("avg_us", r["scan_delta"])
        self.assertEqual(r["scan_delta"]["scanned_mib"], 150)
        self.assertGreaterEqual(self.ticks, 2)
        names = {p.name for p in self.out.iterdir()}
        for n in (
            "wsi_intervals.json",
            "wsi_stats.json",
            "macnv_stat.jsonl",
            "ps.txt",
            "macnvd_diag.txt",
            "capture.json",
        ):
            self.assertIn(n, names)
        iv = json.loads((self.out / "wsi_intervals.json").read_text())["intervals_ms"]
        self.assertEqual(len(iv), 60)
        self.assertFalse(self.out.with_name("cap.partial").exists())

    def assert_unpublished(self, **over):
        with self.assertRaises(RuntimeError):
            self.run_capture(**over)
        self.assertFalse(self.out.exists())

    def test_build_change(self):
        self.assert_unpublished(dumps=[diag(), diag(build="def5678")])

    def test_counter_regression(self):
        self.assert_unpublished(dumps=[diag(diff=10), diag(diff=9)])

    def test_client_missing_at_end(self):
        self.assert_unpublished(dumps=[diag(), diag(client="pid=1")])

    def test_client_retiring_at_start(self):
        self.assert_unpublished(dumps=[diag(retiring=" [retiring]"), diag()])

    def test_swapchain_change(self):
        self.assert_unpublished(later=snap(160, gen=4, mono=10**9))

    def test_snapshot_missing_mid_window(self):
        self.assert_unpublished(later=None)

    def test_non_nvidia_vendor(self):
        self.assert_unpublished(stat=dict(self.stat, pci_vendor_id="0x1002"))

    def test_missing_gpu_util(self):
        self.assert_unpublished(stat=dict(self.stat, gpu_busy_pct=None))

    def test_game_exited(self):
        self.assert_unpublished(rows=({7: (1.0, 1)}, ""))

    def test_failed_run_keeps_partial_evidence(self):
        with self.assertRaises(RuntimeError):
            self.run_capture(dumps=[diag(), diag(build="def5678")])
        self.assertTrue(self.out.with_name("cap.partial").is_dir())

    def test_existing_out_never_touched(self):
        self.out.mkdir()
        (self.out / "x").write_text("keep")
        with self.assertRaises(RuntimeError):
            self.run_capture()
        self.assertEqual((self.out / "x").read_text(), "keep")

    def test_existing_partial_never_touched(self):
        part = self.out.with_name("cap.partial")
        part.mkdir()
        (part / "x").write_text("keep")
        with self.assertRaises(RuntimeError):
            self.run_capture()
        self.assertEqual((part / "x").read_text(), "keep")
        self.assertFalse(self.out.exists())

    def test_tick_failure_aborts(self):
        def tick():
            raise RuntimeError("bottle invalid")

        with mock.patch.object(bc, "_request_diag", side_effect=self.dumps):
            with self.assertRaises(RuntimeError):
                bc.capture(self.tmp.name, self.out, PID, None, 7, "log", 1, False, tick)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
