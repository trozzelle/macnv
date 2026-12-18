import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipes/gaming"))
import bench_route as route


class RouteTests(unittest.TestCase):
    def test_unsafe_or_unbounded_waypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "route.json"
            step = dict(name="corner", ms=800, forward=55, turn=-23)
            p.write_text(json.dumps([step]))
            self.assertEqual(route.load(str(p))[1]["turn"], -23)
            for invalid in [
                [step, step],
                [],
                [dict(step, name="../start")],
                [dict(step, ms=100000)],
                [dict(step, turn=101)],
                [dict(step, up=1)],
                [dict(step, ms=True)],
            ]:
                p.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    route.load(str(p))

    def test_reject_wrong_view_but_allow_brightness_shift(self):
        scene = [45] * 288 + [190] * 288
        self.assertLess(route.distance(scene, [x + 12 for x in scene]), 4)
        self.assertGreater(route.distance(scene, scene[::-1]), 50)
        with self.assertRaises(RuntimeError):
            route.check_view(scene, scene[::-1], "factory")
        with self.assertRaises(RuntimeError):
            route.check_view(scene, [], "missing")

    def test_no_motion_when_game_does_not_consume_controller(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pad.bin"
            p.write_bytes(bytes(32))
            with self.assertRaisesRegex(RuntimeError, "not polling"):
                route.move(
                    p, {"name": "forward", "ms": 400, "forward": 50}, lambda: None
                )


if __name__ == "__main__":
    unittest.main()
