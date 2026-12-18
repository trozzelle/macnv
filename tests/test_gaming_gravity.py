import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipes/gaming"))
import bench_gravity as bg


class GravityMarkTests(unittest.TestCase):
    def test_no_submission_or_fullscreen(self):
        for api, flag in [
            ("dx11", "-direct3d11"),
            ("dx12", "-direct3d12"),
            ("vulkan", "-vulkan"),
        ]:
            args = bg.arguments(api, 1280, 800)
            self.assertIn(flag, args)
            self.assertEqual(args[args.index("-fullscreen") + 1], "0")
            self.assertNotIn("-benchmark", args)
            self.assertNotIn("-close", args)

    def test_loader_does_not_prove_api(self):
        dxgi = "info: DXVK: v2.6.1\nVulkan device: NVK\n"
        for api in ["dx11", "dx12", "vulkan"]:
            self.assertFalse(bg.ready(api, dxgi))
        self.assertTrue(bg.ready("vulkan", "Graphics API: Vulkan 1.3"))
        self.assertTrue(
            bg.ready(
                "dx11", dxgi + "D3D11InternalCreateDevice: Using feature level 11_0"
            )
        )
        dx12 = dxgi + "vkd3d-proton - applicationVersion: 2.14.1."
        self.assertTrue(bg.ready("dx12", dx12))
        self.assertFalse(bg.ready("dx11", dx12))
        self.assertFalse(bg.ready("vulkan", dx12))


if __name__ == "__main__":
    unittest.main()
