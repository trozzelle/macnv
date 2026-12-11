# macnv

**A userspace NVIDIA GPU driver daemon and relocatable CUDA SDK for Apple Silicon Macs over Thunderbolt, with System Integrity Protection enabled.**

`macnv` runs a persistent multi-client userspace daemon (`macnvd`) over stock Apple-signed `TinyGPU.app`, exposing a relocatable SDK (`libmacnv_wire.dylib`, standard CUDA Driver API `libcuda.dylib`, `macnv-stat`, `macnv-probe`, `macnv-nvcc`, `pkg-config`, CMake, and 4-tier `sdk.json` discovery).

## Hardware Support

| GPU | PCI ID / target | Status |
| --- | --- | --- |
| NVIDIA GeForce RTX 3090 (`GA102`) over Thunderbolt | `10de:2204` / `sm_86` | Target hardware (verification pending Phase 1 Task 11) |
| Other Ampere (`GA10x`), Ada (`AD10x`), Blackwell (`GB20x`) | `10de:XXXX` | Experimental / community-tested |

`macnv` only ever opens NVIDIA (`0x10de`) devices and safely coexists side-by-side with `macrdna` on the same Mac.

## Build & Test

```sh
make all
make test-asan
bash scripts/fetch-firmware.sh
make install-prefix PREFIX="$HOME/.local/macnv"
```

## License

MIT License ([LICENSE](LICENSE)). See [LICENSES/THIRD_PARTY_LICENSES.md](LICENSES/THIRD_PARTY_LICENSES.md) for `Davinchy/macuda`, `tinygrad`, and external NVIDIA firmware notices.
