# ADR 0001: Uniform Slab Bundle Prefix, Process-Lifetime Slab Retention, and Telemetry Contract in Wire v3

Status: accepted

## Context

`macnvd` serves several independent clients over one local `AF_UNIX` `SOCK_STREAM` socket (`/tmp/macnvd.sock`): `libcuda` (and through it `libcudart`, `libcublas`, and `libmacnv_metal`), `macnv-stat`, and the `macnv` CLI. Pinned host memory (`cuMemHostAlloc`, `cudaHostAlloc`) is backed by shared-memory DART slabs that `macnvd` maps into the GPU's address space and hands to clients as file descriptors over `SCM_RIGHTS`.

Two problems shaped the protocol:

1. **Descriptor framing.** Embedding slab descriptors at opcode-specific offsets inside each reply couples `SCM_RIGHTS` reception to individual opcodes and risks silently dropped or misattributed descriptors when new slab-returning operations are added.
2. **Slab reuse after disconnect.** A slab is mapped in the client process. Releasing it when the connection closes is unsafe: the process may still be running with the slab mapped, and the next client to receive the same slab would share live memory with it. The earlier Wire v2 contract released slabs on disconnect.

Clients also need the live GPU ISA (`sm_86`, `sm_89`, `sm_120`) to compile and load device code without hardcoding device tables.

## Decision

1. **Header-attached `SCM_RIGHTS` framing:** Every message begins with one `sendmsg()`/`recvmsg()` of exactly `sizeof(struct macnv_msg_hdr)` (24) bytes (`MACNV_WIRE_MAGIC = 0x4D434E56`, `"MCNV"`; `MACNV_WIRE_VERSION = 3`). Slab descriptors are attached only to that header frame, received with `MSG_CTRUNC` checks and `FD_CLOEXEC`, and bounded (`MACNV_MAX_WIRE_SLABS = 24`, `MACNV_MAX_PAYLOAD_BYTES = 20 MiB`, `MACNV_SLAB_MAX_ALLOC_BYTES = 256 MiB`). Any failure closes every received descriptor, and the connection must be closed because the stream may be desynchronized.
2. **Uniform Slab Bundle prefix:** Whenever `hdr.flags & MACNV_FLAG_HAS_SLAB_FDS` is set, the payload starts with `struct macnv_slab_bundle_hdr` followed by `nslab_fds` entries of `struct macnv_slab_desc` (1:1 with the attached descriptors, unique slab IDs, non-zero sizes), followed by the opcode-specific payload. Without the flag there are no descriptors. A client receives each backing slab's descriptor once and caches it by `slab_id`; later sub-allocations from the same slab carry only `(slab_offset, alloc_size, devptr)`.
3. **Canonical Linux errno table:** Wire status values are `0` or negated `MACNV_LX_*` Linux `asm-generic` errno magnitudes so macOS clients translate daemon errors deterministically without host-errno drift.
4. **Process-lifetime retention (the Wire v3 change):** A slab serves exactly one client process. Once its descriptor has been offered on a reply, even one that later failed to send, the slab stays retained for that client's process (identified by `LOCAL_PEERPID`) until the process exits, regardless of the connection. `macnvd` watches the process with `kqueue` `NOTE_EXIT`, falls back to polling if the watch cannot be armed for any reason other than `ESRCH`, and zeroes the slab before it can be handed to anyone else. A per-process quota (`--max-slabs-per-client`) counts both bound and retained slabs.
5. **Client-side revocation:** `libcuda` maps slabs `VM_INHERIT_NONE` and, on losing its daemon connection, replaces every slab mapping with a `PROT_NONE` reservation and drops slab-backed allocations.
6. **344-byte telemetry layout:** `struct macnv_telemetry_resp` is fixed at 344 bytes (`MACNV_STATIC_ASSERT`) and carries the live compute capability and `sm_arch` string, so `macnv-stat --sm-arch` and `macnv-nvcc` discover the ISA from the running GPU.

## Consequences

- `SCM_RIGHTS` delivery and client-side descriptor caching stay opcode-agnostic inside `libmacnv_wire`, which has no dependency on `src/tinynv/`.
- All current and future slab-returning opcodes share one framing and validation path, exercised by `tests/test_macnv_wire.c` and the `fuzz_wire` and `fuzz_slab_pool` fuzzers.
- No two processes ever share a pinned slab through `macnvd`, and stale client pointers fault instead of aliasing another client's memory. The cost is that a long-lived process that disconnects without exiting keeps its slabs out of the pool until it exits.
- One residual limit is accepted: a same-user process that forwards a received descriptor to a third process out of band lets that process keep the slab mapped after the original client exits; `macnvd` only tracks the process it delivered the descriptor to.
- Changing retention semantics bumped the wire version to `3`; clients and daemon must match.
- Raising the slab limit to `24` leaves Wire v3 framing unchanged. Older v3 clients remain compatible when the daemon is configured for at most `16` client slabs. Upgrade clients before configuring more: older clients reject slab IDs of `16` or higher.
