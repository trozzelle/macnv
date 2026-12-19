import json
import os
from pathlib import Path
import shlex
import signal
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipes/gaming"))
import bench
import bench_fixture as fixture
import bench_session as session
import bench_satisfactory as sat


class GameTests(unittest.TestCase):
    rhi = "LogRHI: RHI D3D12 with Feature Level SM6 is supported and will be used.\n"
    travel = "LogLoad: LoadMap: /Game/FactoryGame/Map/GameLevel01/Persistent_Level?loadgame=MacnvBench?skipOnboarding\n"
    deserialize = "LogGame: World Serialization (load): 0.950 seconds\n"
    map_loaded = "LogGlobalStatus: UEngine::LoadMap Load map complete /Game/FactoryGame/Map/GameLevel01/Persistent_Level\n"
    world = map_loaded + "LogConveyorItemSubSystem: Initialized 218 conveyor items\n"
    menu = "LogGlobalStatus: UEngine::LoadMap Load map complete /Game/FactoryGame/Map/MenuScenes/Map_Menu_1_02\n"

    def test_match_started_is_not_proof_of_save_or_map(self):
        self.assertFalse(
            sat.ready(
                "dx12",
                self.rhi
                + self.menu
                + "Match State Changed from WaitingToStart to InProgress",
            )
        )
        self.assertFalse(sat.ready("dx12", self.rhi + self.travel + self.world))
        self.assertFalse(
            sat.ready(
                "dx12", self.rhi + self.travel + self.deserialize + self.map_loaded
            )
        )
        self.assertFalse(
            sat.ready(
                "dx12",
                self.rhi
                + self.travel.replace("MacnvBench", "MacnvBenchOther")
                + self.deserialize
                + self.world,
            )
        )
        self.assertFalse(
            sat.ready("dx12", self.rhi + self.deserialize + self.travel + self.world)
        )

    def test_no_stale_world_or_renderer_fallback(self):
        good = self.rhi + self.travel + self.deserialize + self.world
        self.assertTrue(sat.ready("dx12", good))
        self.assertFalse(sat.ready("vulkan", good))
        self.assertFalse(sat.ready("dx12", good + self.menu))
        self.assertFalse(sat.ready("dx12", good + self.travel))
        self.assertTrue(sat.ready("dx11", good.replace("D3D12", "D3D11")))
        self.assertTrue(sat.ready("vulkan", good.replace("D3D12", "Vulkan")))

    def test_resolution_and_render_scale_are_independent(self):
        seed = (
            "[/Script/FactoryGame.FGGameUserSettings]\nResolutionSizeX=1024\nResolutionSizeY=768\n"
            'mFloatValues=(("other", 3.0),("r.screenpercentage", 100.000000))\n'
            'mIntValues=(("r.FullScreenMode", 0),("sg.ShadowQuality", 2))\nbUseVSync=True\nFullscreenMode=0\n[Other]\nA=1\n'
        )
        text = sat.settings(seed, 1280, 800, 50)
        for value in [
            "ResolutionSizeX=1280",
            "ResolutionSizeY=800",
            '"r.screenpercentage", 50.',
            '"other", 3.0',
            '"r.FullScreenMode", 2',
            "bUseVSync=False",
            "FullscreenMode=2",
            "[Other]\nA=1",
        ]:
            self.assertIn(value, text)
        self.assertNotIn("ResolutionSizeX=1024", text)

    def test_restore_overrides_scalability_and_detects_game_reset(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seed.sav").write_bytes(b"save")
            (root / "seed.ini").write_text(
                '[/Script/FactoryGame.FGGameUserSettings]\nmIntValues=(("sg.TSRPreset", 1))\n'
            )
            for scale in [50, 100]:
                args = SimpleNamespace(resolution=(1280, 800), render_scale=scale)
                fixture.restore(root, args)
                config = root / "bottle/drive_c" / sat.SAVED / sat.SETTINGS
                presets = config.with_name("Scalability.ini").read_text()
                self.assertIn(f"[TSRPreset@1]\nr.ScreenPercentage={scale}\n", presets)
                self.assertEqual(sat.saved_scale(config, scale, 0), scale)
                with self.assertRaisesRegex(RuntimeError, "did not update"):
                    sat.saved_scale(config, scale, config.stat().st_mtime_ns)
                config.write_text('mFloatValues=(("r.screenpercentage", 75.000000))\n')
                with self.assertRaisesRegex(RuntimeError, "75"):
                    sat.saved_scale(config, scale, 0)

    def test_reject_unmanaged_or_linked_bottle_before_any_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / "fixture"
            root.mkdir()
            (root / "bottle").symlink_to(parent)
            with self.assertRaises((OSError, RuntimeError)):
                fixture.validate_fixture(root, "satisfactory")
            with self.assertRaises(RuntimeError):
                fixture.inside(root, root / "bottle" / "drive_c")

    def test_host_pid_must_be_game_not_controller_or_unrelated_bottle(self):
        exe = r"C:\macnv-0123456789ab\Game.exe"
        processes = (
            " 40 C:\\bench_window.exe a b 2 60 -- " + exe + " -dx11\n"
            " 41 C:\\elsewhere\\Game.exe -dx11\n 42 " + exe + " -dx11\n"
        )
        self.assertEqual(session.match_pid(processes, exe), 42)
        with self.assertRaises(RuntimeError):
            session.match_pid(processes + "43 " + exe + "\n", exe)

    def test_reject_crash_before_close_even_when_frames_were_collected(self):
        exit_event = {"event": "exit", "code": 3221225477, "forced": False}
        quit_log = "RequestExit(0, UGameEngine::Tick.ViewportClosed)\nLogExit: Game engine shut down"
        self.assertFalse(session.exit_status(exit_event, quit_log)["clean_exit"])
        for log in [
            "",
            "LogExit: Game engine shut down",
            "RequestExit(0, UGameEngine::Tick.ViewportClosed)",
        ]:
            with self.assertRaises(RuntimeError):
                session.exit_status(exit_event, log)
        with self.assertRaises(RuntimeError):
            session.exit_status(dict(exit_event, forced=True), quit_log)

    def test_reject_cross_scene_or_incomplete_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a", root / "b"
            a.mkdir()
            b.mkdir()
            data = {
                "ok": True,
                "measurements_ok": True,
                "expected": ["dx11"],
                "scenario": {
                    "save_sha256": "save1",
                    "route": [{"name": "start"}],
                    "workload": "satisfactory",
                },
                "runs": [
                    {
                        "api": "dx11",
                        "measurements_ok": True,
                        "views": {
                            "start": {
                                "fps": 20,
                                "frametime_ms": {"p95": 55},
                                "present_mode": "IMMEDIATE",
                                "view": [50, 100] * 288,
                            }
                        },
                        "daemon_build_id": "a",
                    }
                ],
            }
            (a / "report.json").write_text(json.dumps(data))
            data = json.loads((a / "report.json").read_text())
            first = json.loads(json.dumps(data))
            data["runs"][0]["views"]["start"]["fps"] = 25
            data["runs"][0]["daemon_build_id"] = "b"
            (b / "report.json").write_text(json.dumps(data))
            second = bench.load_report(b)
            self.assertEqual(
                bench.compare(first, second)["dx11"]["start"]["fps_change_pct"], 25
            )
            second["scenario"]["save_sha256"] = "save2"
            with self.assertRaises(RuntimeError):
                bench.compare(first, second)
            second["scenario"]["save_sha256"] = "save1"
            second["runs"][0]["measurements_ok"] = False
            with self.assertRaises(RuntimeError):
                bench.compare(first, second)

    def pad_fixture(self, tmp):
        drive = Path(tmp) / "drive_c"
        (drive / "macnv-control").mkdir(parents=True)
        (drive / "macnv-abc/Game").mkdir(parents=True)
        pad = drive / "macnv-control/pad.dll"
        pad.write_bytes(b"pad")
        return drive, pad, drive / "macnv-abc/Game/xinput1_4.dll"

    def test_stale_benchmark_pad_link_is_cleared(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive, pad, plugin = self.pad_fixture(tmp)
            fixture.clear_stale_pad(drive, "macnv-abc/Game/Game.exe")
            os.link(pad, plugin)
            fixture.clear_stale_pad(drive, "macnv-abc/Game/Game.exe")
            self.assertFalse(plugin.exists())
            self.assertTrue(pad.exists())

    def test_unrelated_or_linked_xinput_is_never_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive, pad, plugin = self.pad_fixture(tmp)
            exe = "macnv-abc/Game/Game.exe"
            plugin.write_bytes(b"pad")  # same content, different inode
            with self.assertRaises(RuntimeError):
                fixture.clear_stale_pad(drive, exe)
            self.assertTrue(plugin.exists())
            plugin.unlink()
            plugin.symlink_to(pad)
            with self.assertRaises(RuntimeError):
                fixture.clear_stale_pad(drive, exe)
            self.assertTrue(plugin.is_symlink())
            plugin.unlink()
            plugin.write_bytes(b"game")
            pad.unlink()
            with self.assertRaises(RuntimeError):
                fixture.clear_stale_pad(drive, exe)
            self.assertEqual(plugin.read_bytes(), b"game")

    def test_missing_loader_fails_before_results_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            with self.assertRaises(RuntimeError):
                fixture.loader_path(prefix)
            lib = prefix / "apps/gaming/lib"
            lib.mkdir(parents=True)
            (lib / "libvulkan.1.dylib").write_bytes(b"\xcf\xfa\xed\xfe thin")
            with self.assertRaises(RuntimeError):
                fixture.loader_path(prefix)
            (lib / "libvulkan.1.dylib").write_bytes(b"\xca\xfe\xba\xbe....")
            self.assertEqual(fixture.loader_path(prefix), lib / "libvulkan.1.dylib")

    def test_env_overrides_are_limited_and_recorded_in_cx_env(self):
        from types import SimpleNamespace

        env = session.parse_env(
            ["NVK_MACNV_MIRROR_STATS=1", "DXVK_CONFIG=dxgi.hideNvkGpu = False"]
        )
        self.assertEqual(env["DXVK_CONFIG"], "dxgi.hideNvkGpu = False")
        for bad in (
            ["NVK_X"],
            ["WINEDEBUG=+all"],
            ["CX_ENV=A=1"],
            ["lower_case=1"],
            ["VKD3D_DISABLE_EXTENSIONS=VK_EXT_mesh_shader"],
            ["NVK_A=1", "NVK_A=2"],
            ["NVK_A=1\nWINEDEBUG=+all"],
        ):
            with self.assertRaises(ValueError, msg=bad):
                session.parse_env(bad)
        args = SimpleNamespace(
            variant="default",
            workload="satisfactory",
            env={"NVK_MACNV_MIRROR": "0", "VKD3D_CONFIG": "force_host_cached"},
        )
        cx = dict(
            p.split("=", 1)
            for p in shlex.split(session.environment(Path("/wine"), args)["CX_ENV"])
        )
        self.assertEqual(cx["NVK_MACNV_MIRROR"], "0")
        self.assertEqual(cx["VKD3D_CONFIG"], "force_host_cached")
        self.assertIn("VK_EXT_mesh_shader", cx["VKD3D_DISABLE_EXTENSIONS"])
        args.env = {}
        cx = session.environment(Path("/wine"), args)["CX_ENV"]
        self.assertIn("NVK_MACNV_MIRROR=1", cx)

    def test_game_args_cannot_change_api_window_or_resolution(self):
        self.assertEqual(
            session.check_game_args(["-sm5", "-dx12foo"]), ["-sm5", "-dx12foo"]
        )
        for bad in (
            "-dx11",
            "-D3D12",
            "-vulkan",
            "-ResX=640",
            "-windowed",
            "",
            "-a\n-b",
        ):
            with self.assertRaises(ValueError, msg=bad):
                session.check_game_args([bad])

    def test_mirror_stats_take_the_last_cumulative_dump(self):
        log = (
            "nvk mirror_stats (periodic): submits=2000 cmd_only=10 global_desc=1990"
            " full_scan=0 overflow=0 cmd_B=100 desc_only_B=900 total_B=1000"
            " edb_marks=5 uab_marks=0\n"
            "noise\n"
            "nvk mirror_stats (destroy): submits=4100 cmd_only=100 global_desc=4000"
            " full_scan=0 overflow=0 cmd_B=300 desc_only_B=2700 total_B=3000"
            " edb_marks=9 uab_marks=1\n"
            "nvk mirror_drain (destroy): ranged=3 full_vm=0 skipped_empty=1"
            " disjoint_skips=2 ranged_writes=4 cause(dirty=0 non_comm=0 overlap=3)"
            " bumps(gpu_flag=0 cmd_write=0 texel_global=0 multi_q=0 no_flag=0"
            " non_comm=0) cmd_reasons(copy_buf=4 img2buf=0 fill_upd=0 query=0"
            " texel=0 other=0)\n"
        )
        stats = session.mirror_stats(log)
        self.assertEqual(stats["tag"], "destroy")
        self.assertEqual(stats["submits"], 4100)
        self.assertEqual(stats["desc_only_share"], 0.9)
        self.assertEqual(stats["drain"]["cause_overlap"], 3)
        self.assertEqual(stats["drain"]["cmd_reasons_copy_buf"], 4)
        self.assertIsNone(session.mirror_stats("no counters here\n"))

    def test_upscaler_reports_fsr_only_when_initialised(self):
        log = "LogFSR: Successfully initialized FSR Upscaling provider using version '3.1.5'\n"
        self.assertEqual(sat.upscaler(log), "fsr-3.1.5")
        self.assertIsNone(sat.upscaler("LogRHI: Vulkan\n"))

    def test_first_stop_signal_ignores_the_rest(self):
        old = {s: signal.getsignal(s) for s in bench.STOP_SIGNALS}
        try:
            with self.assertRaises(KeyboardInterrupt):
                bench.interrupted(signal.SIGTERM, None)
            for sig in bench.STOP_SIGNALS:
                self.assertEqual(signal.getsignal(sig), signal.SIG_IGN)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    unittest.main()
