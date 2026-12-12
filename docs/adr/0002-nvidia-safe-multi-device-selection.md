# ADR 0002: NVIDIA-Safe Multi-Device Selection Before Reset

Status: accepted

## Context

`macnvd` talks to attached Thunderbolt PCIe GPUs through the stock, unmodified Apple-signed `TinyGPU.app` DriverKit host (`org.tinygrad.tinygpu.driver2`). A host Mac may have several Thunderbolt PCIe devices attached at once, including non-NVIDIA GPUs (for example an AMD card driven by another userspace driver) and non-display functions of the same card (such as its HDMI audio function, PCI class `0x0403`).

Issuing `CMD_RESET`, `CMD_MAP_BAR`, or any `CMD_CFG_WRITE` before identifying the target device would reset or reprogram an unrelated GPU or audio function on the bus. At the same time, single-device `TinyGPU.app` servers either report a device count of `0` or `1` or reject `CMD_PROBE` without a device list, and serve only `dev_id = 0`.

## Decision

1. **Read-only discovery first (`src/tinygpu_select.{h,c}`):** Before any reset, BAR mapping, or config write, `macnv_tinygpu_select_fd()` probes the `TinyGPU` server using only read-only operations (`CMD_PROBE` and `CMD_CFG_READ`).
2. **NVIDIA display/compute filter:** Only devices with PCI vendor `0x10de` (`MACNV_PCI_VENDOR_NVIDIA`) and PCI base class `0x03` (display/compute controller) are eligible. Non-NVIDIA devices and non-`0x03` functions are never selected, reset, or mapped.
3. **Explicit selector grammar (`--device` / `$MACNV_DEVICE`):**
   - `auto` (default, also an empty value): the first eligible NVIDIA display/compute GPU.
   - `index:<N>`: inspects `dev_id = N` (`0 <= N < 16`) and rejects it with `-ENODEV` unless it is an eligible NVIDIA display/compute GPU.
   - `pci:10de:<XXXX>`: the first eligible NVIDIA display/compute GPU with device ID `0xXXXX`; any other vendor is rejected at parse time with `-EINVAL`.
4. **Single-device compatibility:** When `CMD_PROBE` reports fewer than two devices or fails without a device list, the selector inspects `dev_id = 0` with `CMD_CFG_READ` and still enforces the vendor and class check before any reset.
5. **Addressed requests:** After selection, the PCI backend (`src/macnv_pci.c`) addresses every request to the selected `dev_id`, so multi-device servers are driven correctly.

## Consequences

- `macnvd` and `macnv-probe` never reset or map non-NVIDIA GPUs or auxiliary PCI functions, so macnv can coexist with another GPU driver that owns a different card on the same Mac.
- `src/tinygpu_select.{h,c}` has no dependency on `src/tinynv/` and is verified offline over an `AF_UNIX` `socketpair()` in `tests/test_tinygpu_select.c`, including mixed-vendor and single-device servers.
- When no NVIDIA GPU matches, the selector logs every probed device (vendor, device ID, revision, class) and `macnvd` exits without issuing `CMD_RESET`. `macnv doctor` inspects attached `IOPCIDevice` entries via read-only `ioreg` without opening or resetting `TinyGPU`.
