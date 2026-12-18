import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipes/gaming"))
import bench_session as session


def make(root, proc=None, pid=None):
    game = object.__new__(session.Session)
    game.status = root / "status.jsonl"
    game.out = root
    game.abort = root / "abort"
    game.stop = root / "stop"
    game.beat = session.Heartbeat(root / "heartbeat")
    game.proc = proc
    game.pid = pid
    game.exe = "C:\\game\\game.exe"
    game.daemon = 42
    game.wine_log = root / "wine.log"
    game.log = game.wine_log
    game.args = SimpleNamespace(daemon_log=root / "daemon.log")
    return game


class RunningProcess:
    """Controller stand-in: exits when the abort file appears, or never."""

    def __init__(self, abort, obey):
        self.abort = abort
        self.obey = obey

    def wait(self, timeout=None):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.obey and self.abort.exists():
                return 3
            time.sleep(0.01)
        raise subprocess.TimeoutExpired("controller", timeout)


class CancelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_deadline_counts_route_motion_and_diagnostic_waits(self):
        base = SimpleNamespace(
            timeout=300,
            duration=10,
            diagnostic=False,
            route=[{"name": "a"}, {"name": "b", "ms": 10000}],
        )
        short = session.controller_timeout(base)
        # Neither a long step nor diagnostics may shorten the allowance.
        self.assertGreaterEqual(short, 300 + 60 + 2 * (10 + 20) + 10)
        base.diagnostic = True
        self.assertGreaterEqual(session.controller_timeout(base), short + 2 * (10 + 30))
        base.timeout = 10**9
        self.assertEqual(session.controller_timeout(base), 86400)

    def test_heartbeat_changes_until_stopped_and_is_exclusive(self):
        path = self.root / "heartbeat"
        path.write_bytes(b"stale from an earlier run")
        beat = session.Heartbeat(path)
        beat.start()
        first = path.read_bytes()
        self.assertNotIn(b"stale", first)
        deadline = time.monotonic() + 2
        while path.read_bytes() == first and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertNotEqual(path.read_bytes(), first)
        with self.assertRaises(FileExistsError):
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        beat.stop()
        frozen = path.read_bytes()
        time.sleep(session.BEAT_INTERVAL * 3)
        self.assertEqual(path.read_bytes(), frozen)
        beat.stop()  # idempotent

    def test_cancel_aborts_controller_and_waits_for_game_and_daemon(self):
        game = make(self.root, pid=7)
        game.proc = RunningProcess(game.abort, obey=True)
        game.beat.start()
        self.addCleanup(game.beat.stop)
        gone = iter([1234, None])
        with (
            mock.patch.object(session, "game_pid", lambda exe: next(gone)),
            mock.patch.object(session.telemetry, "check_released") as released,
        ):
            started = time.monotonic()
            game.cancel()
        self.assertTrue(game.abort.exists())
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(released.call_args.args[2], 7)
        # An obedient controller keeps its heartbeat until it is gone.
        self.assertIsNotNone(game.beat.thread)

    def test_cancel_cuts_heartbeat_when_controller_ignores_abort(self):
        game = make(self.root)
        game.proc = RunningProcess(game.abort, obey=False)
        game.beat.start()
        self.addCleanup(game.beat.stop)
        with (
            mock.patch.object(session, "CANCEL_BUDGET", 1.5),
            mock.patch.object(session, "game_pid", lambda exe: None),
            self.assertRaisesRegex(RuntimeError, "survived"),
        ):
            game.cancel()
        self.assertTrue(game.abort.exists())
        self.assertIsNone(game.beat.thread)

    def test_cancel_before_controller_exists_still_aborts_and_cuts_heartbeat(self):
        game = make(self.root, proc=None)
        game.beat.start()
        self.addCleanup(game.beat.stop)
        with (
            mock.patch.object(session, "STALE_WAIT", 0.05),
            mock.patch.object(session, "game_pid", lambda exe: None),
        ):
            game.cancel()
        self.assertTrue(game.abort.exists())
        self.assertIsNone(game.beat.thread)

    def test_interrupt_during_spawn_disarms_a_late_controller(self):
        args = SimpleNamespace(
            prefix=self.root,
            workload="gravitymark",
            display=2,
            resolution=(1280, 800),
            timeout=60,
            duration=5,
            diagnostic=False,
            route=[{"name": "start"}],
            variant="default",
        )
        game = session.Session(
            self.root, "game.exe", self.root / "run", args, "wine", "window.exe", 42
        )
        game.status.parent.mkdir(parents=True)
        with (
            mock.patch.object(session, "game_pid", return_value=None),
            mock.patch.object(session, "front_pid", return_value=1),
            mock.patch.object(session, "STALE_WAIT", 0.01),
            mock.patch.object(
                session.subprocess, "Popen", side_effect=KeyboardInterrupt
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            game.launch("dx12")
        self.assertTrue(game.abort.exists())
        self.assertIsNone(game.beat.thread)

    def test_signal_during_graceful_cleanup_falls_back_to_cancel(self):
        game = make(self.root)
        calls = []
        game.shutdown = mock.Mock(side_effect=KeyboardInterrupt)
        game.cancel = lambda: calls.append("cancel")
        with self.assertRaises(KeyboardInterrupt):
            game.unwind(RuntimeError("lost window"))
        self.assertEqual(calls, ["cancel"])

    def test_interrupt_skips_graceful_shutdown(self):
        game = make(self.root)
        game.shutdown = mock.Mock()
        game.cancel = mock.Mock()
        game.unwind(KeyboardInterrupt())
        game.cancel.assert_called_once_with()
        game.shutdown.assert_not_called()

    def test_cancel_failure_is_reported_not_swallowed(self):
        game = make(self.root)
        game.cancel = mock.Mock(side_effect=RuntimeError("game survived"))
        with self.assertRaisesRegex(
            RuntimeError, "interrupted; cleanup: game survived"
        ):
            game.unwind(KeyboardInterrupt())

    def test_shutdown_timeout_terminates_through_cancel(self):
        game = make(self.root)
        game.proc = mock.Mock()
        game.proc.wait.side_effect = subprocess.TimeoutExpired("controller", 25)
        game.cancel = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "terminated"):
            game.shutdown()
        game.cancel.assert_called_once_with()
        self.assertTrue(game.stop.exists())


if __name__ == "__main__":
    unittest.main()
