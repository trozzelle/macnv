"""Optional Windows GravityMark control. Verify renderer selection, not just launch flags."""

import re

# The Phoronix gravitymark profile documents -direct3d12 and -vulkan.
# DX11 support is version dependent; reject launches without D3D11 evidence.
SWITCHES = {"dx11": "-direct3d11", "dx12": "-direct3d12", "vulkan": "-vulkan"}


def arguments(api, width, height):
    return [
        SWITCHES[api],
        "-width",
        str(width),
        "-height",
        str(height),
        "-fullscreen",
        "0",
        "-vsync",
        "0",
        "-fps",
        "1",
    ]


def ready(api, output):
    # DXGI and Vulkan loader messages can occur on all three paths.
    if api == "dx12":
        return "vkd3d-proton - applicationVersion:" in output
    if api == "dx11":
        return (
            "DXVK: v" in output
            and "D3D11InternalCreateDevice: Using feature level" in output
            and "vkd3d-proton -" not in output
        )
    return (
        "vkd3d-proton -" not in output
        and "D3D11InternalCreateDevice: Using feature level" not in output
        and bool(
            re.search(
                r"(?im)^\s*(?:graphics api|renderer|backend)\s*[:=]\s*vulkan\b", output
            )
        )
    )
