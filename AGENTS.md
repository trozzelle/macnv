# AGENTS.md — `macnv` Contributor & Engineering Guide

`macnv` is a userspace NVIDIA GPU driver daemon and relocatable CUDA SDK for Apple Silicon Macs (`arm64`, `16 KiB` pages, macOS `15.0+`) over Thunderbolt with **System Integrity Protection (SIP) enabled**, built on top of unmodified stock Apple-signed `TinyGPU.app`.

## Platform & Safety Invariants

1. **SIP & DriverKit:** Never modify `TinyGPU.app` or kill its `.dext` process directly (`IOPCIFamily` panic risk). Restarting `macnvd` is safe because `macnvd` unloads GSP cleanly on `SIGINT`/`SIGTERM`.
2. **Vendor safety:** `macnvd` only opens NVIDIA (`0x10de`) display/compute devices selected via read-only PCI config reads (`--device auto|index:N|pci:10de:XXXX`). Never touch or reset AMD (`0x1002`) devices.
3. **Relocatable Mach-O:** Every `.dylib` and binary must link with `-Wl,-headerpad_max_install_names` and `@rpath`/`@loader_path` install names.
4. **Verification honesty:** Always report each target explicitly as `verified` or `unrun` (e.g., `CPU/ASan: verified | RTX 3090 (sm_86): verified | Ada/Blackwell: unrun`).
5. **Licensing & firmware:** Never commit NVIDIA GSP firmware blobs, NVIDIA open-gpu headers, or CUDA Toolkit headers. All `macnv` code and vendored `src/tinynv/` are MIT-licensed.
